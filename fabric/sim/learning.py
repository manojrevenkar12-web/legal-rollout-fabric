"""The simulated learner: how a training step on a batch of groups changes the policy's skill.

This is a stated model, not a measurement. A step moves skill by lr x signal x freshness x headroom, where
signal is the reward spread within each group (GRPO learns nothing from a group whose samples all score the
same), freshness falls with the lag between the policy that generated a turn and the policy being trained
(what importance weighting cannot fully repair), and headroom shrinks as skill approaches its ceiling. When a
batch is very stale on average, a step can make the policy worse. The rollout systems never see this model:
they only see the episodes it produces.
"""
from __future__ import annotations

from functools import lru_cache

from ..envs.env import LegalEnv
from ..envs.tasks import make_task
from ..keyed import u
from ..policy.sim import Ctx, play


class Learner:
    def __init__(self, cfg: dict, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed
        self.skill = cfg["skill_start"]
        self.by_version = {0: self.skill}
        self.bad_steps = 0

    def step(self, groups: list, version: int, new_version: int) -> dict:
        c = self.cfg
        if not groups:
            self.by_version[new_version] = self.skill
            return {"gain": 0.0, "lag": 0.0}
        lags, terms = [], []
        for g in groups:
            fresh = sum(max(0.0, 1 - c["stale_penalty"] * s.lag(version)) for s in g.samples) / len(g.samples)
            lags += [s.lag(version) for s in g.samples]
            terms.append(min(1.0, g.signal / c["signal_norm"]) * fresh)
        lag = sum(lags) / len(lags)
        head = max(0.0, (c["skill_max"] - self.skill) / (c["skill_max"] - c["skill_start"]))
        gain = c["lr"] * (sum(terms) / len(terms)) * head
        p_bad = min(0.5, max(0.0, (lag - c["unstable_lag"]) * c["unstable_slope"]))
        if u(self.seed, "unstable", new_version) < p_bad:
            gain -= c["unstable_drop"]
            self.bad_steps += 1
        self.skill += gain
        self.by_version[new_version] = self.skill
        return {"gain": gain, "lag": lag}

    def revert(self, version: int) -> None:
        self.skill = self.by_version[version]


@lru_cache(maxsize=4096)
def eval_pass(skill_q: int, seed: int, n: int, mix_key: tuple, docs: tuple) -> float:
    """Pass rate of a policy with skill skill_q / 100 on n fixed held-out tasks (the same draws for every design)."""
    mix = dict(mix_key)
    passed = 0
    for k in range(n):
        task = make_task(seed * 1_000_003 + 900_000 + k, mix, docs, pool=seed + 500)
        env = LegalEnv(task)
        play(task, Ctx(seed, -1 - k, 0, task, lambda turn: skill_q / 100), env)
        passed += env.reward >= 1.0
    return passed / n
