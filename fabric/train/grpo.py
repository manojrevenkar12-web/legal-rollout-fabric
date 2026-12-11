"""A real GRPO trainer, small enough to run on a CPU in CI.

The policy is deliberately tiny (a linear model over hashed clause features that decides, per clause it read,
whether the clause makes consent necessary on a change of control), but the training loop is the one a
post-training stack runs: group sampling with behaviour log-probabilities and policy-version tags, group-
normalised advantages with zero-variance groups filtered, a clipped importance-ratio objective over several
epochs (so the ratio actually moves), token-level averaging, and checkpoints that make a resumed run continue
bit for bit. Rewards come from the environment's own grader.

Needs PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
"""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from functools import lru_cache

import torch

from ..envs.env import LegalEnv
from ..envs.tasks import Task, grade, make_task
from .ckpt import CheckpointManager

DIM = 1024
_W = re.compile(r"[a-z]+")
QUERIES = ("change of control", "voting shares", "operation of law")


@lru_cache(maxsize=20000)
def _feature_ids(text: str) -> tuple[int, ...]:
    words = _W.findall(text.lower())
    grams = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return tuple(sorted({int(hashlib.md5(g.encode()).hexdigest()[:8], 16) % DIM for g in grams}))


def features(texts: list[str]) -> torch.Tensor:
    x = torch.zeros(len(texts), DIM)
    for i, t in enumerate(texts):
        x[i, list(_feature_ids(t))] = 1.0
    return x


@lru_cache(maxsize=2000)
def read_clauses(task: Task) -> tuple[tuple[str, int, str], ...]:
    """Search with every phrasing and open every hit: what the agent has read before it decides."""
    env = LegalEnv(task)
    hits: dict[tuple[str, int], None] = {}
    for q in QUERIES:
        page = 0
        while True:
            obs = env.step({"tool": "search", "query": q, "page": page})
            found = re.findall(r"^(AGR-\d+-\d+) §(\d+):", obs, re.M)
            if not found:
                break
            hits.update({(d, int(n)): None for d, n in found})
            page += 1
    out = []
    for d, n in hits:
        out.append((d, n, env.step({"tool": "open", "doc": d, "para": n})))
    return tuple(out)


@dataclass
class Sample:
    task: Task
    feats: torch.Tensor
    actions: torch.Tensor
    old_logp: torch.Tensor
    reward: float
    version: int


class Policy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(DIM, 1)
        torch.nn.init.zeros_(self.lin.weight)
        torch.nn.init.zeros_(self.lin.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x).squeeze(-1)


def logp(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    return actions * torch.nn.functional.logsigmoid(logits) + (1 - actions) * torch.nn.functional.logsigmoid(-logits)


class GRPOTrainer:
    def __init__(self, seed: int = 0, lr: float = 0.2, group: int = 8, prompts: int = 8, epochs: int = 2, clip: float = 0.2,
                 ckpt_dir: str | None = None, ckpt_every: int = 3) -> None:
        torch.manual_seed(seed)
        self.seed, self.group, self.prompts, self.epochs, self.clip = seed, group, prompts, epochs, clip
        self.policy = Policy()
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.version = 0
        self.ckpt = CheckpointManager(ckpt_dir) if ckpt_dir else None
        self.ckpt_every = ckpt_every
        self.log: list[dict] = []

    # -------------------------------------------------------------- data
    def task(self, i: int) -> Task:
        return make_task(self.seed * 1_000_003 + i, {"coc_consent": 1.0}, (6, 24, 2.0), pool=self.seed)

    @torch.no_grad()
    def rollout(self, step: int) -> list[list[Sample]]:
        g = torch.Generator().manual_seed(self.seed * 100_003 + step)
        groups = []
        for p in range(self.prompts):
            task = self.task(step * self.prompts + p)
            clauses = read_clauses(task)
            x = features([c[2] for c in clauses])
            probs = torch.sigmoid(self.policy(x)) if len(clauses) else torch.zeros(0)
            group = []
            for _ in range(self.group):
                a = torch.bernoulli(probs, generator=g) if len(clauses) else torch.zeros(0)
                answer = [[c[0], c[1]] for c, ai in zip(clauses, a.tolist()) if ai > 0.5]
                group.append(Sample(task, x, a, logp(self.policy(x), a) if len(clauses) else torch.zeros(0), grade(task, answer), self.version))
            groups.append(group)
        return groups

    # -------------------------------------------------------------- update
    def loss(self, groups: list[list[Sample]]) -> torch.Tensor | None:
        terms = []
        for group in groups:
            r = torch.tensor([s.reward for s in group])
            if r.std(unbiased=False) < 1e-6:
                continue                                   # no advantage: dynamic sampling filters the group
            adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
            for s, a in zip(group, adv):
                if s.actions.numel() == 0:
                    continue
                ratio = torch.exp(logp(self.policy(s.feats), s.actions) - s.old_logp)
                surr = torch.minimum(ratio * a, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a)
                terms.append(surr)
        if not terms:
            return None
        return -torch.cat(terms).mean()                    # token-level mean over the whole batch

    def step(self, step: int) -> dict:
        groups = self.rollout(step)
        mean_r = sum(s.reward for g in groups for s in g) / sum(len(g) for g in groups)
        used = 0.0
        for _ in range(self.epochs):
            loss = self.loss(groups)
            if loss is None:
                break
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            used = loss.item()
        self.version += 1
        rec = {"step": step, "version": self.version, "reward": round(mean_r, 4), "loss": round(used, 5)}
        self.log.append(rec)
        if self.ckpt and self.version % self.ckpt_every == 0:
            self.save()
        return rec

    # -------------------------------------------------------------- checkpoints
    def save(self) -> None:
        buf = io.BytesIO()
        torch.save({"policy": self.policy.state_dict(), "opt": self.opt.state_dict(), "version": self.version, "log": self.log}, buf)
        self.ckpt.save(self.version, buf.getvalue(), {"version": self.version})

    def resume(self) -> bool:
        got = self.ckpt.latest() if self.ckpt else None
        if not got:
            return False
        state = torch.load(io.BytesIO(got[1]), weights_only=False)
        self.policy.load_state_dict(state["policy"])
        self.opt.load_state_dict(state["opt"])
        self.version, self.log = state["version"], state["log"]
        return True

    def train(self, steps: int) -> list[dict]:
        while self.version < steps:
            self.step(self.version)
        return self.log

    @torch.no_grad()
    def evaluate(self, n: int = 24) -> float:
        passed = 0
        for k in range(n):
            task = make_task(self.seed * 1_000_003 + 900_000 + k, {"coc_consent": 1.0}, (6, 24, 2.0), pool=self.seed + 500)
            clauses = read_clauses(task)
            if clauses:
                keep = (torch.sigmoid(self.policy(features([c[2] for c in clauses]))) > 0.5).tolist()
                answer = [[c[0], c[1]] for c, k2 in zip(clauses, keep) if k2]
            else:
                answer = []
            passed += grade(task, answer) >= 1.0
        return passed / n
