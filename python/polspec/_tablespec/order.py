"""A table's `order_by`: its loose forms made one, what it can name, and when it
can be drawn in order; and the order its passes run in.

Internal: not part of the public API.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from polspec.dtypes import map_parts
from polspec.errors import SpecError
from polspec.pass_order import ordered_passes, passes_of
from polspec.spec import ColSpec, column_kind

if TYPE_CHECKING:
    from polspec.tablespec import TableSpec


def parse_order(
    order_by: Any, descending: Any
) -> tuple[tuple[str, ...], tuple[bool, ...]]:
    """`order_by` as a tuple of column names, and `descending` as one flag
    per name: what `DataFrame.sort(by, descending=...)` takes, normalised.

    A single name may be given bare, and `descending` as one bool for every
    column. With no order, `descending` must not ask for one.
    """
    if order_by is None:
        order_by = ()
    if isinstance(order_by, str):
        order_by = (order_by,)
    if not isinstance(order_by, Sequence) or not all(
        isinstance(name, str) for name in order_by
    ):
        raise SpecError(
            f"order_by must be a column name or a sequence of them, got {order_by!r}"
        )
    names = tuple(order_by)
    if (
        isinstance(descending, Sequence)
        and not isinstance(descending, str)
        and not descending
    ):
        descending = False  # none given: ascending, every column
    if isinstance(descending, bool):
        flags = (descending,) * len(names)
        if not names and descending:
            raise SpecError("descending=True asks for an order, but order_by is empty")
    elif isinstance(descending, Sequence) and all(
        isinstance(flag, bool) for flag in descending
    ):
        flags = tuple(descending)
        if len(flags) != len(names):
            raise SpecError(
                f"descending gives {len(flags)} flag(s) for the {len(names)} "
                f"column(s) of order_by {list(names)}: give one per column, or "
                "one bool for all of them"
            )
    else:
        raise SpecError(
            f"descending must be a bool or a sequence of bools, got {descending!r}"
        )
    return names, flags


def order_by(spec: TableSpec) -> None:
    _order_columns(spec)
    if spec.order not in ("sorted", "drawn"):
        raise SpecError(f"order must be 'sorted' or 'drawn', got {spec.order!r}")
    if spec.order == "drawn":
        _drawn_order(spec)


def _order_columns(spec: TableSpec) -> None:
    seen: set[str] = set()
    for col_name in spec.order_by:
        if col_name not in spec.columns:
            raise SpecError(
                f"order_by {list(spec.order_by)} references unknown column {col_name!r}"
            )
        if col_name in seen:
            raise SpecError(f"order_by {list(spec.order_by)} names {col_name!r} twice")
        seen.add(col_name)
        dtype = spec.columns[col_name].dtype
        # Polars sorts nested values too, but by rules a spec should not
        # promise and a reader would have to look up.
        if dtype.is_nested() or map_parts(dtype) is not None:
            raise SpecError(
                f"order_by names {col_name!r}, a {dtype} column: order by "
                "a column of single values"
            )


def _drawn_order(spec: TableSpec) -> None:
    if not spec.order_by:
        raise SpecError(
            "order='drawn' draws the first order_by column in order, and "
            "order_by is empty"
        )
    reason = why_order_not_drawn(spec)
    if reason is not None:
        raise SpecError(
            f"order='drawn' cannot draw {spec.order_by[0]!r} in order: "
            f"{reason}. Declare order='sorted', the default, to sort the "
            "rows instead."
        )


_FINITE_KINDS = ("bool", "enum", "categorical")
_DRAWN_KINDS = ("int", "float", "temporal", "decimal")


def why_not_drawn(spec: ColSpec) -> str | None:
    """Why `order="drawn"` cannot draw `spec`'s column in order, or None if
    it can: a column of numbers, dates or times, or of a finite set of
    values -- a boolean, `choices`, an `Enum` or a `Categorical`."""
    kind = column_kind(spec.dtype)
    if kind in ("list", "struct", "map", "null"):
        return f"a {spec.dtype} column has no order of its own to draw"
    if spec.nan_probability:
        return "it declares nan_probability, and NaNs sort apart from the values"
    finite = spec.choices is not None or kind in _FINITE_KINDS
    if spec.unique and (finite or kind not in _DRAWN_KINDS):
        return (
            "a unique column is drawn in order only as a number, a date or a "
            "time, from its own slot of the range"
        )
    if not finite and kind in ("string", "binary"):
        return "a free-text value's order is not its draw's: declare choices"
    return None


def why_order_not_drawn(spec: TableSpec) -> str | None:
    """Why `order="drawn"` cannot give `spec`'s rows its `order_by`, or None
    if it can -- whichever order `spec` itself declares."""
    first = spec.order_by[0]
    column = spec.columns[first]
    reason = why_not_drawn(column)
    if reason is not None:
        return reason
    if len(spec.order_by) > 1 and (not column.unique or column.nullable):
        return (
            f"rows that tie on it would have to be in order by "
            f"{list(spec.order_by[1:])} too, and a drawn order holds only its "
            "first column; declare it unique with no nulls, so no two rows "
            "tie, or order by it alone"
        )
    writers = {c: p.label for p in passes_of(spec) for c in p.writes}
    if first in writers:
        return f"{writers[first]} writes it after the columns are drawn"
    if any(first in group for group in spec.unique_together):
        return "it is part of a composite unique key, whose members are drawn together"
    return None


def pass_order(spec: TableSpec) -> None:
    """Rejects rules and keys whose passes cannot be run in any order.

    Generation applies each pass to the frame the ones before it
    produced, so a pass reading a column another rewrites has to run
    after it. Two that each read what the other writes have no such
    order, and whichever ran second would leave the first one's rows
    failing their own validation.
    """
    ordered_passes(spec)
