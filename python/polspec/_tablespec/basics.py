"""A table's plain fields, normalised.

Internal: not part of the public API.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from polspec.bound import Bound, coerce_bound
from polspec.errors import SpecError


def parse_rows(rows: Any) -> Bound[int] | None:
    """`TableSpec.rows` as a `Bound`: whole, non-negative ends, at least one
    of them saying something."""
    if rows is None:
        return None
    if not isinstance(rows, (Bound, tuple, list)) or (
        not isinstance(rows, Bound) and len(rows) != 2
    ):
        raise SpecError(f"TableSpec.rows must be a (min, max) pair, got {rows!r}")
    bound = coerce_bound(rows)
    assert bound is not None  # noqa: S101 - None returned above
    for end in (bound.min, bound.max):
        if end is None:
            continue
        if not isinstance(end, int) or isinstance(end, bool) or end < 0:
            raise SpecError(
                f"TableSpec.rows ends must be non-negative integers, got {rows!r}"
            )
    if bound.is_open_both:
        raise SpecError(
            "TableSpec.rows needs at least one end; leave it out for any number of rows"
        )
    return bound


def deduped[T](items: Sequence[T], kind: type[T], label: str) -> tuple[T, ...]:
    out: list[T] = []
    for item in items:
        if not isinstance(item, kind):
            raise SpecError(
                f"Items in {label} must be {kind.__name__} instances, got "
                f"{type(item).__name__}"
            )
        if item not in out:
            out.append(item)
    return tuple(out)
