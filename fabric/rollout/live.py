"""The live rollout runner: real episodes against a model server, with versions, retries and resume.

It drives LegalEnv episodes concurrently with asyncio. Each turn asks a `PolicyClient` for the next action,
runs the tool (the calc tool in a sandboxed subprocess), and checkpoints the episode's transcript before going
on. If a model call fails it is retried with backoff under the same idempotency key; if the worker dies, the
episode is resumed from its checkpoint by replaying the recorded actions through the deterministic
environment, so nothing already generated is generated again. Every turn records the policy version the server
reported, which is what the trainer needs for importance weighting and the staleness bound.

`OpenAICompatClient` talks to any OpenAI-compatible server (vLLM, SGLang). `ScriptedClient` plays the simulated
policy and is what the tests and the demo use.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import re
from dataclasses import dataclass
from typing import Callable, Protocol

from ..envs.env import LegalEnv, env_version
from ..envs.sandbox import run_sandboxed
from ..envs.tasks import Task
from ..policy.sim import Ctx, agent_for
from .buffer import GroupBuffer, Sample

_JSON = re.compile(r"\{.*\}", re.S)


@dataclass
class Completion:
    text: str
    tokens: int
    version: int


class PolicyClient(Protocol):
    async def complete(self, episode: str, turn: int, messages: list[dict]) -> Completion: ...


class TransientError(Exception):
    """A failure worth retrying: a timeout, a 5xx, a dropped connection."""


class OpenAICompatClient:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout: float = 120.0) -> None:
        import httpx
        self.http = httpx.AsyncClient(base_url=base_url, timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})
        self.model = model

    async def complete(self, episode: str, turn: int, messages: list[dict]) -> Completion:
        import httpx
        try:
            r = await self.http.post("/v1/chat/completions", json={"model": self.model, "messages": messages, "max_tokens": 1024},
                                     headers={"Idempotency-Key": f"{episode}:{turn}"})
        except httpx.TransportError as e:
            raise TransientError(str(e)) from e
        if r.status_code >= 500 or r.status_code == 429:
            raise TransientError(f"server answered {r.status_code}")
        r.raise_for_status()
        body = r.json()
        version = int(r.headers.get("x-policy-version", body.get("policy_version", 0)))
        return Completion(body["choices"][0]["message"]["content"], body["usage"]["completion_tokens"], version)


class ScriptedClient:
    """The simulated policy behind the client interface. `fail_at` makes chosen (episode, turn) calls fail once."""

    def __init__(self, tasks: dict[str, Task], seed: int, skill: Callable[[], float], version: Callable[[], int],
                 fail_at: set[tuple[str, int]] | None = None, crash_at: set[tuple[str, int]] | None = None) -> None:
        self.tasks, self.seed, self.skill, self.version = tasks, seed, skill, version
        self.fail_at = set(fail_at or ())
        self.crash_at = set(crash_at or ())
        self.calls = 0

    async def complete(self, episode: str, turn: int, messages: list[dict]) -> Completion:
        self.calls += 1
        if (episode, turn) in self.fail_at:
            self.fail_at.discard((episode, turn))
            raise TransientError("injected timeout")
        if (episode, turn) in self.crash_at:
            self.crash_at.discard((episode, turn))
            raise WorkerCrash(episode, turn)
        task_id, sample = episode.rsplit("/", 1)
        # stateless: rebuild the scripted agent and feed it the observations so far, as a model reads its context
        task = self.tasks[task_id]
        ctx = Ctx(self.seed, int(task_id[1:]), int(sample), task, lambda t: self.skill())
        agent = agent_for(task, ctx)
        action = next(agent)
        for obs in [m["content"] for m in messages if m["role"] == "tool"]:
            ctx.turn += 1
            action = agent.send(obs)
        return Completion(json.dumps(action), ctx.out_tokens(action), self.version())


class WorkerCrash(Exception):
    def __init__(self, episode: str, turn: int) -> None:
        super().__init__(f"worker crashed in {episode} at turn {turn}")
        self.episode, self.turn = episode, turn


class EpisodeCheckpoints:
    """One JSON file per episode: the actions, versions and token counts of every completed turn."""

    def __init__(self, root: str | pathlib.Path) -> None:
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, episode: str) -> pathlib.Path:
        return self.root / (episode.replace("/", "__") + ".json")

    def load(self, episode: str) -> dict | None:
        p = self._path(episode)
        return json.loads(p.read_text()) if p.exists() else None

    def save(self, episode: str, state: dict) -> None:
        p = self._path(episode)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(p)


@dataclass
class EpisodeResult:
    episode: str
    reward: float
    versions: list[int]
    tokens: int
    turns: int
    resumed: int
    trajectory: str


class LiveRollout:
    def __init__(self, client: PolicyClient, checkpoints: EpisodeCheckpoints, concurrency: int = 16, retries: int = 4,
                 backoff_s: float = 0.01, sandboxed_calc: bool = True) -> None:
        self.client, self.ckpt = client, checkpoints
        self.sem = asyncio.Semaphore(concurrency)
        self.retries, self.backoff = retries, backoff_s
        self.calc = run_sandboxed if sandboxed_calc else None
        self.env_version = env_version()

    def _env(self, task: Task) -> LegalEnv:
        return LegalEnv(task, calc=self.calc) if self.calc else LegalEnv(task)

    async def episode(self, task: Task, sample: int) -> EpisodeResult:
        name = f"{task.id}/{sample}"
        resumed = 0
        while True:
            try:
                async with self.sem:
                    return await self._run(task, name, resumed)
            except WorkerCrash:
                resumed += 1      # a new worker picks the episode up from its checkpoint

    async def _run(self, task: Task, name: str, resumed: int) -> EpisodeResult:
        env = self._env(task)
        state = self.ckpt.load(name) or {"env": self.env_version, "actions": [], "versions": [], "tokens": 0}
        if state["env"] != self.env_version:
            raise RuntimeError(f"{name} was recorded with environment {state['env']}, this is {self.env_version}")
        messages = [{"role": "user", "content": env.prompt()}]
        for action in state["actions"]:            # replay: the environment is deterministic, so no model calls
            obs = env.step(action)
            messages += [{"role": "assistant", "content": json.dumps(action)}, {"role": "tool", "content": obs}]
        while not env.done:
            turn = len(state["actions"])
            comp = await self._call(name, turn, messages)
            m = _JSON.search(comp.text)
            action = json.loads(m.group(0)) if m else {"tool": "submit", "answer": None}
            obs = await asyncio.to_thread(env.step, action)
            messages += [{"role": "assistant", "content": comp.text}, {"role": "tool", "content": obs}]
            state["actions"].append(action)
            state["versions"].append(comp.version)
            state["tokens"] += comp.tokens
            self.ckpt.save(name, state)
        return EpisodeResult(name, env.reward, state["versions"], state["tokens"], env.turns, resumed, env.trajectory_hash())

    async def _call(self, name: str, turn: int, messages: list[dict]) -> Completion:
        for attempt in range(self.retries + 1):
            try:
                return await self.client.complete(name, turn, messages)
            except TransientError:
                if attempt == self.retries:
                    raise
                await asyncio.sleep(self.backoff * (2 ** attempt))
        raise AssertionError("unreachable")

    async def groups(self, tasks: list[Task], samples: int, buffer: GroupBuffer) -> list[EpisodeResult]:
        results = await asyncio.gather(*(self.episode(t, j) for t in tasks for j in range(samples)))
        for r in results:
            buffer.add(r.episode.rsplit("/", 1)[0], Sample(r.reward, r.versions, r.tokens, r.tokens), 0.0)
        return list(results)
