"""How unevenly a foreign key's parents share its rows, as one number.

A key of skew `s` gives the parent of rank `k` rows in proportion to
`1 / k**s`: 0 shares them evenly, and at 1 the most popular parent has twice
the rows of the second and ten times the tenth's.

Counts alone mislead: rows shared out evenly still leave some parents with
more, and sorting them reads as a skew. What does not is how often two rows,
picked at random, have the same parent. Over a sample, pairs that share one
come at exactly the rate `sum(p**2)` of the shares themselves, whatever the
noise, and that rate rises with the skew. So a skew is read off it
(`estimated`), and a declared one is held to it (`moved`).

Internal: not part of the public API.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

import polars as pl

from polspec.compare.stats import chi_square_tail

__all__ = ["Pairs", "estimated", "moved"]

# The steepest skew measured: past it, all but one parent have next to nothing.
_STEEPEST = 8.0

# Ranks summed one at a time; the rest are summed as an integral, or in blocks.
_HEAD = 256
_BLOCK = 1.05


@dataclass(frozen=True, slots=True)
class Pairs:
    """What a skew is read from: `rows` with a parent, `held` parents that
    have one, and `shared`, the share of pairs of rows with one parent."""

    rows: int
    held: int
    shared: float

    @classmethod
    def of(cls, counts: pl.Series) -> Self | None:
        """From how many rows each parent has, or None for too few to tell."""
        counts = counts.filter(counts > 0).cast(pl.Float64)
        rows = float(counts.sum())
        if rows < 2:
            return None
        pairs = float((counts * (counts - 1)).sum())
        return cls(int(rows), counts.len(), pairs / (rows * (rows - 1)))


def _power_sum(parents: float, s: float) -> float:
    """`sum(k**-s)` over the ranks: the tail as the integral it is close to."""
    head = min(int(parents), _HEAD)
    total = sum(k**-s for k in range(1, head + 1))
    if parents <= head:
        return total
    low, high = head + 0.5, parents + 0.5
    if abs(s - 1.0) < 1e-9:
        return total + math.log(high / low)
    return total + (high ** (1 - s) - low ** (1 - s)) / (1 - s)


def _shared(parents: float, s: float) -> float:
    """The share of pairs of rows with one parent, at skew `s`."""
    return _power_sum(parents, 2 * s) / _power_sum(parents, s) ** 2


def _held(parents: float, s: float, rows: int) -> float:
    """How many of `parents` are expected to have one of `rows` rows."""
    each = rows / _power_sum(parents, s)
    head = min(int(parents), _HEAD)
    total = sum(-math.expm1(-each * k**-s) for k in range(1, head + 1))
    low = head + 0.5
    while low < parents:
        high = min(low * _BLOCK, parents + 0.5)
        total -= (high - low) * math.expm1(-each * math.sqrt(low * high) ** -s)
        low = high
    return total


def _solved(f: Callable[[float], float], want: float, low: float, high: float) -> float:
    """Where `f`, which only rises, reaches `want`, or the nearer end."""
    for _ in range(40):
        middle = (low + high) / 2
        if f(middle) < want:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _estimate(pairs: Pairs, parents: float) -> float:
    if pairs.shared <= 1 / parents:
        return 0.0
    return _solved(lambda s: _shared(parents, s), pairs.shared, 0.0, _STEEPEST)


def _p_value(pairs: Pairs, parents: float, s: float) -> float:
    """How likely a rate of shared pairs as far from skew `s`'s is by chance:
    by the normal its sum tends to."""
    whole = _power_sum(parents, s)
    second = _power_sum(parents, 2 * s) / whole**2
    third = _power_sum(parents, 3 * s) / whole**3
    n = pairs.rows
    variance = 4 * max(0.0, third - second**2) / n + 2 * second / n**2
    return math.erfc(abs(pairs.shared - second) / math.sqrt(2 * variance))


def estimated(counts: pl.Series, parents: int, significance: float) -> float:
    """The skew behind how many rows each of `parents` parents has (`counts`,
    those with none left out or not), or 0 where an even share would do."""
    pairs = Pairs.of(counts)
    if pairs is None or parents < 2:
        return 0.0
    # Pearson's statistic against an even share, from the pairs alone.
    n = pairs.rows
    statistic = parents * (pairs.shared * (n - 1) + 1) - n
    if chi_square_tail(statistic, parents) >= significance:
        return 0.0
    return _estimate(pairs, parents)


def moved(
    counts: pl.Series, declared: float, *, every_parent: bool
) -> tuple[float, float] | None:
    """The skew `counts` have and how likely they are at the one `declared`,
    or None where they are too few to tell.

    How many parents there are is not known here -- the table is not given --
    so it is what leaves as many with rows as have them, at the declared skew.
    A key that gives every parent a row holds them all, and is judged on the
    rows past the first, which are what its skew shares out.
    """
    held = counts.len()
    pairs = Pairs.of(counts - 1 if every_parent else counts)
    if pairs is None or held < 2:
        return None
    parents = float(held)
    if not every_parent:
        # In powers of two, up to a thousand times the parents seen.
        parents = held * 2 ** _solved(
            lambda x: _held(held * 2**x, declared, pairs.rows), held, 0.0, 10.0
        )
    return _estimate(pairs, parents), _p_value(pairs, parents, declared)
