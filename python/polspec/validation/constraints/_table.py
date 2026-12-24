"""What the frame as a whole asserts: composite uniqueness, `__checks__`,
the order its rows come in, and how many there are."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:
    from polspec.bound import Bound
    from polspec.checks import Check

from polspec import frames
from polspec.checks import failure_mask
from polspec.validation.constraints._base import Constraint, repeated, struct_of
from polspec.validation.report import Finding, FindingCode


@dataclass(kw_only=True)
class _CompositeUnique(Constraint):
    columns: tuple[str, ...] = ()
    code: FindingCode = "unique_together"

    def involved(self) -> tuple[str, ...]:
        return self.columns

    def message(self, count: int, samples: list, stats: dict[str, list]) -> str:
        return (
            f"Composite unique key {list(self.columns)} violated: found {count} "
            f"duplicate row(s). Duplicate samples: {samples}"
        )


@dataclass(kw_only=True)
class _Order(Constraint):
    columns: tuple[str, ...] = ()
    descending: tuple[bool, ...] = ()
    code: FindingCode = "order"

    def involved(self) -> tuple[str, ...]:
        return self.columns

    def details(self, stats: dict[str, list]) -> dict[str, Any]:
        return {"order_by": list(self.columns), "descending": list(self.descending)}

    def message(self, count: int, samples: list, stats: dict[str, list]) -> str:
        return (
            f"Rows out of order by {_described(self.columns, self.descending)}: "
            f"{count} row(s) belong before the row above them. Samples: {samples}"
        )


def _described(columns: Sequence[str], descending: Sequence[bool]) -> str:
    return ", ".join(
        f"{name} (descending)" if desc else name
        for name, desc in zip(columns, descending, strict=True)
    )


@dataclass(kw_only=True)
class _FrameCheck(Constraint):
    check: Check
    code: FindingCode = "check"

    def involved(self) -> tuple[str, ...]:
        return _named_once(self.check.expr)

    def details(self, stats: dict[str, list]) -> dict[str, Any]:
        return {"check": self.check.name, "condition": str(self.check.expr)}

    def message(self, count: int, samples: list, stats: dict[str, list]) -> str:
        described = f" ({self.check.description})" if self.check.description else ""
        return (
            f"Check '{self.check.name}' failed: found {count} row(s) violating "
            f"condition {self.check.expr}{described}"
        )


@dataclass(kw_only=True)
class _RowCount(Constraint):
    """The frame's height against `rows`: a verdict on the whole frame, with
    no rows of its own to name, so it counts rather than masks."""

    rows: Bound[int]
    mask: pl.Expr = field(default_factory=lambda: pl.lit(False))
    code: FindingCode = "row_count"

    def suspected(self) -> pl.Expr:
        return pl.lit(True)  # the count says, and costs nothing

    def aggregations(self) -> list[pl.Expr]:
        return [pl.len().alias(self._alias("cnt"))]

    def failure(self, stats: dict[str, list]) -> Finding | None:
        height = int(stats[self._alias("cnt")][0])
        low, high = self.rows.min, self.rows.max
        if (low is None or height >= low) and (high is None or height <= high):
            return None
        return Finding(
            code=self.code,
            key=self.key,
            message=f"The frame holds {height} row(s), expected {self.rows}",
            details={"rows": height, "min": low, "max": high},
        )


def _named_once(expr: pl.Expr) -> tuple[str, ...]:
    """The columns `expr` reads, each once, in the order it first reads them.

    `meta.root_names()` lists a column once per mention, so a range check --
    `(col("a") > 0) & (col("a") < 10)` -- names `a` twice, and a struct of
    its samples built from that list had two fields called `a`: Polars
    refused it, and validation raised `DuplicateError`.
    """
    return tuple(dict.fromkeys(expr.meta.root_names()))


def frame_constraints(
    unique_together: Sequence[Sequence[str]] | None,
    checks: Sequence[Check] | None,
    df_col_names: Sequence[str],
    *,
    order: tuple[Sequence[str], Sequence[bool]] | None = None,
    rows: Bound[int] | None = None,
) -> list[Constraint]:
    """Constraints spanning several columns rather than belonging to one."""
    constraints: list[Constraint] = []

    if rows is not None:
        constraints.append(_RowCount(key="row_count", rows=rows))

    if order is not None and order[0] and all(c in df_col_names for c in order[0]):
        columns, descending = tuple(order[0]), tuple(order[1])
        constraints.append(
            _Order(
                key="order",
                mask=frames.out_of_order(columns, descending),
                sample_expr=struct_of(columns),
                columns=columns,
                descending=descending,
            )
        )

    for index, group in enumerate(unique_together or ()):
        columns = tuple(group)
        if not all(c in df_col_names for c in columns):
            continue
        key_struct = pl.struct(frames.columns(columns))
        all_present = pl.all_horizontal(
            [frames.column(c).is_not_null() for c in columns]
        )
        constraints.append(
            _CompositeUnique(
                key=f"composite_{index}",
                mask=all_present & key_struct.is_duplicated(),
                suspect=repeated(frames.columns(columns)),
                sample_expr=key_struct,
                columns=columns,
            )
        )

    for check in checks or ():
        named = _named_once(check.expr)
        if not all(c in df_col_names for c in named):
            # Its mask cannot be evaluated -- Polars would raise, and inspect()
            # never does for a frame that fails. The missing columns are a
            # `missing_columns` finding already, or were allowed to be absent.
            continue
        involved = [c for c in named if c in df_col_names]
        constraints.append(
            _FrameCheck(
                key=f"check:{check.name}",
                mask=failure_mask(check),
                sample_expr=struct_of(involved),
                check=check,
                rowwise=check.pred is not None,
            )
        )
    return constraints
