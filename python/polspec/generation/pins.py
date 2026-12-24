"""`fixed=`: columns pinned to the values a caller gives.

Internal: not part of the public API.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from polspec.dtypes import map_parts, unholdable
from polspec.errors import GenerationError
from polspec.frames import Method
from polspec.generation.order import drawn_column
from polspec.pass_order import passes_of
from polspec.spec import claims_refused
from polspec.tablespec import TableSpec

__all__ = ["Pins", "checked_pins"]


@dataclass(frozen=True)
class Pins:
    """`fixed=` checked: a scalar pin as its one value, a sequence as all `n`
    of them, each the column's dtype. `window` hands any stretch of rows its
    pins, so a batch costs a scalar pin nothing however large `n` is, and a
    sequence pin's batches are the rows `generate` would give it."""

    values: Mapping[str, pl.Series] = field(default_factory=dict)
    scalars: frozenset[str] = frozenset()

    def window(self, offset: int, length: int) -> dict[str, pl.Series]:
        return {
            name: (
                values.new_from_index(0, length)
                if name in self.scalars
                else values.slice(offset, length)
            )
            for name, values in self.values.items()
        }

    @property
    def has_sequences(self) -> bool:
        """Whether a pin gives a column all `n` values, not one."""
        return bool(set(self.values) - self.scalars)

    def restricted(self, columns: Iterable[str]) -> Pins:
        """The pins of `columns` only: the rest are not drawn."""
        keep = set(columns)
        return Pins(
            {k: v for k, v in self.values.items() if k in keep},
            self.scalars & keep,
        )


def checked_pins(
    spec: TableSpec, fixed: Mapping[str, Any], n: int, method: Method
) -> Pins:
    """`fixed` as one Series per column, each the column's dtype -- one value
    for a scalar, `n` for a sequence -- or a `GenerationError` naming the
    column that cannot be pinned.

    A pin is held to the promise `generate` makes, that its output
    validates: values the column refuses are refused here, and a column a
    pass rewrites would either overwrite the pin or break the claim the
    pass exists to keep.
    """
    if not isinstance(fixed, Mapping):
        raise GenerationError(
            f"fixed= must map column names to values, got {type(fixed).__name__}"
        )
    if method == "cartesian":
        raise GenerationError(
            "fixed= does not combine with method='cartesian': its row count is "
            "the coverage it needs, not n, so a pin's length cannot be known."
        )
    writers = {column: p.label for p in passes_of(spec) for column in sorted(p.writes)}
    pins: dict[str, pl.Series] = {}
    scalars: set[str] = set()
    for name, given in fixed.items():
        if name not in spec.columns:
            close = difflib.get_close_matches(str(name), list(spec.columns), n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise GenerationError(
                f"fixed= names {name!r}, which {spec.name} does not declare.{hint}"
            )
        if name in writers:
            raise GenerationError(
                f"fixed= cannot pin {name!r}: {writers[name]} writes it after "
                "the columns are drawn, and would overwrite the pin or break "
                "for it. Pin a column it reads instead."
            )
        if name == drawn_column(spec):
            raise GenerationError(
                f"fixed= cannot pin {name!r}: {spec.name} draws it in order "
                "(order='drawn'), and a pin would break the order. Pin another "
                "column, or declare order='sorted'."
            )
        declared = spec.columns[name]
        dtype = declared.dtype
        if (
            isinstance(dtype, (pl.List, pl.Array, pl.Struct))
            or map_parts(dtype) is not None
        ):
            raise GenerationError(
                f"fixed= cannot pin {name!r}: a {dtype!r} column cannot be "
                "pinned yet. Pin a scalar column."
            )
        values, scalar = _pin_values(name, given, n, dtype)
        broken = claims_refused(declared, values)
        if broken:
            raise GenerationError(
                f"fixed= pins {name!r} to values it does not accept: they break "
                f"its {', '.join(broken)}. generate() makes a frame its spec "
                "accepts, so a pin has to be one too."
            )
        pins[name] = values
        if scalar:
            scalars.add(name)
    return Pins(pins, frozenset(scalars))


def _pin_values(
    name: str, given: Any, n: int, dtype: pl.DataType
) -> tuple[pl.Series, bool]:
    """One pin as values of `dtype` -- its one value, for a scalar, and
    whether it is one -- cast strictly: a value the dtype holds only as
    another -- `1.5` on an `Int64` -- is refused."""
    scalar = isinstance(given, (str, bytes)) or not isinstance(
        given, (Sequence, pl.Series)
    )
    values = [given] if scalar else list(given)
    if not scalar and len(values) != n:
        raise GenerationError(
            f"fixed= gives {name!r} {len(values)} value(s) for {n} row(s): give "
            "one value for every row, or a sequence of exactly n."
        )
    try:
        series = pl.Series(name, values, dtype=dtype, strict=True)
    except (TypeError, ValueError, pl.exceptions.PolarsError) as exc:
        raise GenerationError(
            f"fixed= gives {name!r} values {dtype!r} cannot hold: "
            f"{str(exc).splitlines()[0]}"
        ) from exc
    offending = unholdable([v for v in values if v is not None], dtype)
    if offending:
        raise GenerationError(
            f"fixed= gives {name!r} {offending[:5]}, which {dtype!r} would hold "
            "only as different values."
        )
    return series, scalar
