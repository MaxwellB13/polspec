"""What profiling asks about a column's distinct values, each answered with
no more counting than it needs.

Internal: not part of the public API.
"""

from __future__ import annotations

import functools

import polars as pl

from polspec import frames

# Values read, from the start of a column or across it, before all of them
# are: most columns that are not keys repeat a value there, and most columns
# of many values show many there.
DISTINCT_PROBE_ROWS = 4_096


class Distinct:
    """The distinct values of a column with no nulls.

    Profiling never needs to know how many there are, only whether they are
    few and whether each occurs once. Counting a million distinct strings
    takes longer than everything else profiling does with them, so each
    question is answered from a probe where a probe settles it, and `counts`
    -- every distinct value and how often it occurs -- is made only when the
    values themselves are wanted. Every answer is exact.
    """

    def __init__(self, values: pl.Series) -> None:
        self.values = values

    @functools.cached_property
    def counts(self) -> pl.DataFrame:
        """Each distinct value, and how many times it occurs."""
        return frames.value_counts(self.values)

    @functools.cached_property
    def _seen(self) -> int:
        """How many distinct values a probe across the column holds: the
        column holds at least as many."""
        step = max(1, len(self.values) // DISTINCT_PROBE_ROWS)
        return self.values.gather_every(step).n_unique()

    def at_most(self, limit: int) -> bool:
        """Whether there are no more than `limit` distinct values."""
        return self._seen <= limit and self.counts.height <= limit

    @functools.cached_property
    def all(self) -> bool:
        """Whether no value occurs twice."""
        values = self.values
        head = values.head(DISTINCT_PROBE_ROWS)
        if head.n_unique() != len(head):
            return False
        if len(head) == len(values):
            return True
        if values.dtype != pl.String:
            return values.n_unique() == len(values)
        # Distinct hashes are distinct values, and sorting integers is many
        # times faster than counting text. A hash that repeats is a value
        # that does, all but certainly: the values with one say so. Should
        # they be different values after all, every value is counted.
        hashes = values.hash()
        ordered = hashes.sort()
        repeated = ordered.filter(ordered == ordered.shift()).head(1)
        if repeated.is_empty():
            return True
        sharing = values.filter(hashes == repeated.item())
        if sharing.n_unique() < len(sharing):
            return False
        return values.n_unique() == len(values)
