"""Keyed randomness: the same keys give the same number in every design and every run.

A draw is a pure function of its keys (seed, prompt, sample, turn, purpose, ...), never of call order, so
two designs that meet the same decision point see the same luck and differ only by what they do with it.
"""
from __future__ import annotations

import math

from hashlib import blake2b

_SCALE = 1.0 / float(1 << 64)


def u(*keys: object) -> float:
    """A uniform number in [0, 1) determined by the keys (ints, floats, strings and tuples of them)."""
    return int.from_bytes(blake2b(repr(keys).encode(), digest_size=8).digest(), "little") * _SCALE


def randint(lo: int, hi: int, *keys: object) -> int:
    """An integer in [lo, hi], inclusive."""
    return lo + int(u(*keys) * (hi - lo + 1))


def pick(items, *keys: object):
    return items[int(u(*keys) * len(items))]


def normal(*keys: object) -> float:
    a = max(u(*keys, "n1"), 1e-12)
    b = u(*keys, "n2")
    return math.sqrt(-2.0 * math.log(a)) * math.cos(2 * math.pi * b)


def lognormal(mean: float, sigma: float, *keys: object) -> float:
    """A lognormal draw with the given mean (not median) and log-space sigma."""
    mu = math.log(mean) - sigma * sigma / 2
    return math.exp(mu + sigma * normal(*keys))


def exponential(mean: float, *keys: object) -> float:
    return -mean * math.log(max(1.0 - u(*keys), 1e-12))
