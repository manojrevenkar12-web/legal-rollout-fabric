"""Experience buffer for GRPO groups, with version tags and a staleness bound.

Every generated turn carries the policy version that produced it. A group is ready when all its samples are
done. The trainer takes ready groups oldest first; a group whose rewards are all equal carries no advantage and
is filtered (dynamic sampling); a group whose oldest turn lags the trainer by more than the hard bound is dropped.
`admit` is the generation-side half of the bound: it stops new episodes while what is already in flight and
waiting could not be trained within the bound.
"""
from __future__ import annotations

import statistics
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class Sample:
    reward: float
    versions: list[int]       # policy version per generated turn
    tokens: int               # prompt + generated + observed tokens used in training
    gen_tokens: int = 0       # tokens the policy generated

    def lag(self, v: int) -> float:
        return sum(max(0, v - x) for x in self.versions) / max(len(self.versions), 1)

    def oldest_lag(self, v: int) -> int:
        return max(0, v - min(self.versions)) if self.versions else 0


@dataclass
class Group:
    key: object
    size: int
    samples: list[Sample] = field(default_factory=list)
    ready_at: float = 0.0

    @property
    def ready(self) -> bool:
        return len(self.samples) == self.size

    @property
    def useful(self) -> bool:
        return statistics.pstdev([s.reward for s in self.samples]) > 1e-9

    @property
    def signal(self) -> float:
        return statistics.pstdev([s.reward for s in self.samples])

    @property
    def tokens(self) -> int:
        return sum(s.tokens for s in self.samples)


class GroupBuffer:
    def __init__(self, group_size: int, hard_bound: int | None) -> None:
        self.size = group_size
        self.hard_bound = hard_bound
        self.open: dict[object, Group] = {}
        self.ready: OrderedDict[object, Group] = OrderedDict()
        self.filtered = 0          # groups with no advantage
        self.dropped = 0           # groups too stale to train on
        self.dropped_tokens = 0
        self.filtered_tokens = 0

    def add(self, key: object, sample: Sample, now: float) -> Group | None:
        g = self.open.setdefault(key, Group(key, self.size))
        g.samples.append(sample)
        if not g.ready:
            return None
        del self.open[key]
        g.ready_at = now
        if not g.useful:
            self.filtered += 1
            self.filtered_tokens += g.tokens
            return g
        self.ready[key] = g
        return g

    def waiting_samples(self) -> int:
        return sum(len(g.samples) for g in self.ready.values())

    def useful_ready(self, version: int) -> int:
        self._drop_stale(version)
        return len(self.ready)

    def take(self, n: int, version: int) -> list[Group]:
        self._drop_stale(version)
        keys = list(self.ready)[:n]
        return [self.ready.pop(k) for k in keys]

    def _drop_stale(self, version: int) -> None:
        if self.hard_bound is None:
            return
        for k in [k for k, g in self.ready.items() if max(s.oldest_lag(version) for s in g.samples) > self.hard_bound + 2]:
            g = self.ready.pop(k)
            self.dropped += 1
            self.dropped_tokens += g.tokens


def admit(bound: int | None, in_flight: int, waiting: int, batch_samples: int) -> bool:
    """Generation-side staleness control: start a new episode only if it can be trained within the bound."""
    return bound is None or in_flight + waiting < (bound + 1) * batch_samples
