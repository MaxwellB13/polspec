"""Asking a frame every claim at once, and turning the answers to findings.

Internal: not part of the public API.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl

from polspec import frames
from polspec.validation.constraints import Constraint
from polspec.validation.report import Finding

_ROWS = "__polspec_rows"


def aggregated_findings(
    frame: frames.Frame,
    constraints: Sequence[Constraint],
    collect_kwargs: dict[str, Any],
) -> tuple[list[Finding], int | None]:
    """The constraints' findings, and the frame's row count.

    One aggregation counts and samples every constraint's rows. For a frame
    in memory, which most often passes, it is asked only of the constraints
    a cheaper look leaves in doubt (`_in_doubt`), so what a finding holds is
    measured in one place either way. A lazy frame may be a file, which
    looking twice would read twice.
    """
    if not constraints:
        return [], None
    if isinstance(frame, pl.DataFrame):
        constraints = _in_doubt(frame, constraints, collect_kwargs)
        if not constraints:
            return [], frame.height
    aggregations = [expr for c in constraints for expr in c.aggregations()]
    aggregations.append(pl.len().alias(_ROWS))
    stats = (
        frames.to_lazy(frame)
        .select(aggregations)
        .collect(**collect_kwargs)
        .to_dict(as_series=False)
    )
    found = [f for f in (c.failure(stats) for c in constraints) if f is not None]
    return found, int(stats[_ROWS][0])


def _in_doubt(
    frame: pl.DataFrame,
    constraints: Sequence[Constraint],
    collect_kwargs: dict[str, Any],
) -> list[Constraint]:
    """The constraints some row of `frame` may break, in order.

    Polars runs one expression over one column on one thread, so a claim
    that judges each row alone is asked of slices of the frame, which run
    at once; the rest are asked of all of it, beside them.
    """
    questions = [c.suspected().alias(str(i)) for i, c in enumerate(constraints)]
    rowwise = [q for q, c in zip(questions, constraints, strict=True) if c.rowwise]
    whole = [q for q, c in zip(questions, constraints, strict=True) if not c.rowwise]
    queries = []
    if rowwise:
        queries.extend(
            frame.slice(offset, length).lazy().select(rowwise)
            for offset, length in frames.pieces(frame.height)
        )
    if whole:
        queries.append(frame.lazy().select(whole))
    doubted = {
        name
        for answers in pl.collect_all(queries, **collect_kwargs)
        for name, answer in answers.row(0, named=True).items()
        if answer
    }
    return [c for i, c in enumerate(constraints) if str(i) in doubted]
