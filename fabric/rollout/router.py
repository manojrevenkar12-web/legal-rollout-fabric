"""Routing an episode to an inference replica.

Prefix-affinity routing sends episodes that share a prompt prefix (the same data room, and the samples of a GRPO
group) to the same replica so its KV prefix cache is reused, but never at the price of balance. A replica is
eligible only if its load is within `slack` episodes of the least-loaded replica; among the eligible ones the
key goes to its first choice in rendezvous (highest-random-weight) order. A relative bound in the style of
consistent hashing with bounded loads (cap = (1 + eps) x average) was tried first and left hot replicas queueing
while cold ones idled: with long episodes, a 25% overload persists for minutes (docs/adr/0003).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from ..keyed import u


@dataclass(frozen=True)
class ReplicaView:
    id: int
    load: int          # episodes assigned
    available: bool    # up, not draining


class Router(Protocol):
    def choose(self, key: str, replicas: Sequence[ReplicaView]) -> int | None: ...


class LeastLoaded:
    def choose(self, key: str, replicas: Sequence[ReplicaView]) -> int | None:
        ok = [r for r in replicas if r.available]
        return min(ok, key=lambda r: (r.load, r.id)).id if ok else None


class PrefixAffinity:
    def __init__(self, slack: int = 2) -> None:
        self.slack = slack

    def choose(self, key: str, replicas: Sequence[ReplicaView]) -> int | None:
        ok = [r for r in replicas if r.available]
        if not ok:
            return None
        floor = min(r.load for r in ok)
        eligible = [r for r in ok if r.load <= floor + self.slack]
        return max(eligible, key=lambda r: u("route", key, r.id)).id


def make_router(name: str) -> Router:
    return PrefixAffinity() if name == "prefix" else LeastLoaded()
