"""LegalEnv: one episode of an agent working a task over a data room through tools.

Tools: list_documents, search, open, calc (sandboxed) and submit. Every observation is real text, so token
counts come from what the agent actually read. An episode is reproducible from (env version, task id) alone:
the environment holds no randomness of its own.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from dataclasses import dataclass, field

from .corpus import DataRoom
from .sandbox import SandboxError, evaluate
from .tasks import Task, get_room, grade

PAGE = 5
MAX_TURNS = 120
_WORD = re.compile(r"[a-z0-9]+")


def env_version() -> str:
    """Content hash of the environment's code: a trajectory records it, so a changed grader is never mixed in."""
    h = hashlib.sha256()
    for name in ("corpus.py", "tasks.py", "env.py", "sandbox.py"):
        h.update((pathlib.Path(__file__).parent / name).read_bytes())
    return h.hexdigest()[:12]


def _index(room: DataRoom) -> list:
    idx = getattr(room, "_search_index", None)
    if idx is None:
        idx = [(d.id, p.n, p.heading, p.text, frozenset(_WORD.findall(p.text.lower()))) for d in room.docs for p in d.paras]
        room._search_index = idx
    return idx


def tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class Step:
    action: dict
    observation: str
    obs_tokens: int


@dataclass
class LegalEnv:
    task: Task
    calc: object = evaluate           # the live runner passes run_sandboxed
    room: DataRoom = field(init=False)
    turns: int = 0
    done: bool = False
    reward: float = 0.0
    answer: object = None
    history: list[Step] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.room = get_room(self.task.room_seed, self.task.room_docs)
        self._index = _index(self.room)

    def prompt(self) -> str:
        return (f"You are reviewing the {self.room.customer} data room as of {self.room.as_of.isoformat()}.\n"
                f"Task: {self.task.prompt}\nTools: list_documents(), search(query, page), open(doc, para), calc(expr), submit(answer).")

    def prefix_key(self) -> str:
        """What episodes can share in a KV cache: the system prompt and the data room."""
        return f"room:{self.task.room_seed}:{self.task.room_docs}"

    def step(self, action: dict) -> str:
        if self.done:
            raise RuntimeError("episode is over")
        self.turns += 1
        tool = action.get("tool")
        try:
            obs = getattr(self, f"_t_{tool}")(action) if tool in {"list_documents", "search", "open", "calc", "submit"} else f"error: unknown tool {tool}"
        except (KeyError, TypeError, ValueError) as e:
            obs = f"error: bad arguments ({e})"
        if not self.done and self.turns >= MAX_TURNS:
            self.done, self.reward, obs = True, 0.0, obs + "\nerror: turn limit reached"
        self.history.append(Step(action, obs, tokens(obs)))
        return obs

    def _t_list_documents(self, a: dict) -> str:
        return "\n".join(f"{d.id}: {d.title}" for d in self.room.docs)

    def _t_search(self, a: dict) -> str:
        q = set(_WORD.findall(str(a["query"]).lower()))
        page = int(a.get("page", 0))
        hits = sorted(((len(q & words), doc, n, text) for doc, n, _, text, words in self._index if q & words),
                      key=lambda h: (-h[0], h[1], h[2]))
        # only paragraphs matching every query word count as hits; partial matches are noise to a lawyer
        hits = [h for h in hits if h[0] == len(q)]
        chunk = hits[page * PAGE:(page + 1) * PAGE]
        if not chunk:
            return "no more results"
        return "\n".join(f"{doc} §{n}: {text[:90]}" for _, doc, n, text in chunk)

    def _t_open(self, a: dict) -> str:
        d = self.room.doc(str(a["doc"]))
        if d is None:
            return f"error: no document {a['doc']}"
        p = next((p for p in d.paras if p.n == int(a["para"])), None)
        if p is None:
            return f"error: {d.id} has no §{a['para']}"
        return f"{d.id} §{p.n} {p.heading}: {p.text}"

    def _t_calc(self, a: dict) -> str:
        try:
            return str(self.calc(str(a["expr"])))
        except SandboxError as e:
            return f"error: {e}"

    def _t_submit(self, a: dict) -> str:
        self.answer = a.get("answer")
        self.reward = grade(self.task, self.answer)
        self.done = True
        return "submitted"

    def transcript(self) -> list[dict]:
        return [{"action": s.action, "observation": s.observation} for s in self.history]

    def trajectory_hash(self) -> str:
        return hashlib.sha256(json.dumps([self.task.id, self.transcript(), self.reward], sort_keys=True, default=str).encode()).hexdigest()[:16]
