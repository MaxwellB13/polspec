"""`PolymorphicKey` as a pass: each row's key drawn from the table its `on`
column names (2.3).

A key whose column is not unique draws each branch's rows with replacement,
by the row's position and a seed of the branch's own, after the engine drew
`on` -- so adding a branch moves no other. A key drawing each branch's rows
distinct -- a unique column, or `(on, column)` declared unique together --
needs each row's rank among its branch's rows, which a window cannot count from an `on`
drawn row by row; so it writes `on` itself, in exact shares of its weights
over a keyed permutation of the frame's rows, and maps each branch's ranks
through a permutation of its target's keys -- or, for a pair declared unique
together, a branch with no table through distinct values of the column's own
declaration (2.4). Inside a hierarchy the
hierarchy's pass writes the column instead, by its kind
(`apply_windowed_hierarchy`).

Internal: not part of the public API.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from polspec import frames
from polspec._ffi import column_plan, permuted_at, permuted_indices
from polspec._ffi import generate_dataframe as _generate_dataframe
from polspec.errors import GenerationError
from polspec.generation.engine import (
    distinct_pool,
    domain_of,
    unique_at,
    with_room,
)
from polspec.generation.passes.hierarchy import exact_counts
from polspec.generation.seeds import pass_seed

if TYPE_CHECKING:
    from polspec.foreign_key import PolymorphicKey
    from polspec.spec import ColSpec


def on_values(spec: ColSpec) -> pl.Series:
    """The values an `on` column takes, typed: its domain, or a Boolean's
    two, in the order `spec.weights` follows."""
    domain = domain_of(spec)
    if domain is None and spec.dtype == pl.Boolean:
        return pl.Series([False, True], dtype=pl.Boolean)
    if domain is None:  # the spec refuses such an `on`
        raise GenerationError("a polymorphic key's `on` has no finite values")
    return domain


@dataclass(frozen=True)
class OnPlan:
    """A unique key's `on` over a frame: its values, then null when it is
    nullable, and the exact count of each over the frame's rows."""

    values: pl.Series
    counts: list[int]

    @property
    def ends(self) -> pl.Series:
        running, ends = 0, []
        for count in self.counts:
            running += count
            ends.append(running)
        return pl.Series(ends, dtype=pl.UInt64)


def on_plan(spec: ColSpec, rows: int) -> OnPlan:
    """`on`'s values in exact shares of its weights over `rows` rows, null
    taking its own share when the column is nullable."""
    values = on_values(spec)
    weights = spec.weights
    if weights is None or len(weights) != values.len():
        weights = (1.0,) * values.len()
    whole = sum(weights)
    null = spec.null_probability if spec.nullable else 0.0
    shares = [w / whole * (1.0 - null) for w in weights]
    if null > 0:
        shares.append(null)
        values = values.extend_constant(None, 1)
    return OnPlan(values, exact_counts(shares, rows))


def check_disjoint(
    key: PolymorphicKey, sources: Mapping[str, pl.Series], dtype: pl.DataType
) -> None:
    """Refuses `sources` -- each target's keys, by its name -- that share a
    key, when `key`'s column must hold distinct values: a row's key is drawn
    from its own branch alone, so two branches' could meet (Decide 6)."""
    if len(sources) < 2:
        return
    typed = [keys.cast(dtype) for keys in sources.values()]
    # Tables keyed apart -- ranges, prefixes -- span ranges that never
    # meet, which their bounds show without hashing every key.
    spans: list[tuple[Any, Any]] = sorted(
        (keys.min(), keys.max()) for keys in typed if keys.len() > keys.null_count()
    )
    if all(a[1] < b[0] for a, b in itertools.pairwise(spans)):
        return
    every = pl.concat(typed)
    shared = every.len() - every.n_unique()
    if shared:
        raise GenerationError(
            f"PolymorphicKey {key.name!r} keys the unique column "
            f"{key.column!r} from {', '.join(sources)}, and {shared:,} of "
            "their keys appear in more than one: a row's key comes from its "
            "branch's table alone, so two rows could share one. Give the "
            "tables keys of their own, or -- if a row is known by its kind "
            f"and key together -- declare unique_together=[({key.on!r}, "
            f"{key.column!r})] in place of unique=True."
        )


def branch_seed(seed: int, value: Any) -> int:
    """The seed of one branch's draw: its own, so adding a branch moves no
    other's."""
    return pass_seed(seed, f"branch:{value!r}")


def branch_shortfall(
    spec_name: str, key: PolymorphicKey, value: Any, needed: int, have: int
) -> str | None:
    """Why `have` keys of a branch's target cannot fill its `needed`
    distinct rows, or None."""
    if have >= needed:
        return None
    target = key.branches[value].references
    return (
        f"{spec_name} needs {needed:,} distinct {target} keys for "
        f"{key.on}={value!r}, and {target} offers {have:,}: PolymorphicKey "
        f"{key.name!r} keys {key.column!r}, where no {key.on}={value!r} row "
        "holds a key twice. "
        f"Generate more {target} rows, or fewer of these."
    )


def _undrawn(
    key: PolymorphicKey,
    value: Any,
    spec: ColSpec,
    count: int,
    seed: int,
    ranks: pl.Series,
) -> pl.Series:
    """The values the rows of a branch with no table hold, by their `ranks`
    among its `count` rows: distinct ones of the column's declaration."""
    pool = with_room(distinct_pool(spec), count)
    if count:
        # The last one is read first, so every window refuses alike.
        try:
            unique_at(key.column, pool, seed, pl.Series([count - 1], dtype=pl.UInt64))
        except GenerationError as exc:
            raise GenerationError(
                f"PolymorphicKey {key.name!r} keys {key.column!r}, where no "
                f"{key.on}={value!r} row holds a value twice, and that kind has "
                f"no table: its {count:,} rows take distinct values of the "
                f"column's own declaration, which has too few. Give it more, "
                f"or generate fewer rows. ({exc})"
            ) from exc
    return frames.plain(unique_at(key.column, pool, seed, ranks))


def apply_polymorphic_key(
    df: pl.DataFrame,
    columns: dict[str, ColSpec],
    key: PolymorphicKey,
    branch_keys: Mapping[Any, pl.Series],
    seed: int,
    *,
    spec_name: str,
    distinct: bool = False,
    row_offset: int = 0,
    frame_rows: int | None = None,
) -> pl.DataFrame:
    """Rows `[row_offset, row_offset + df.height)` of a frame of `frame_rows`
    with `key`'s column drawn from the table each row's `on` names.

    `branch_keys` are each branch's target keys, by its value, for the
    branches whose target was given; a row of any other branch -- a `None`
    target, or one not given -- keeps its column as drawn, or, where
    `(on, column)` is the composite key, takes distinct values of its
    declaration, and a null key stays null. With `distinct` -- a unique column, or `(on, column)` a
    composite key -- each branch's rows take distinct keys, and the pass
    writes `on` too (see the module).
    """
    m = df.height
    if m == 0:
        return df
    column, on = key.column, key.on
    dtype = df.schema[column]
    for value, keys in branch_keys.items():
        if keys.len() == 0:
            raise GenerationError(
                f"PolymorphicKey {key.name!r} cannot draw {on}={value!r}'s keys: "
                f"{key.branches[value].references} has no non-null keys"
            )
    if not distinct:
        drawn = frames.column(column)
        for value, keys in branch_keys.items():
            plan = column_plan("__pick", "index", n_categories=keys.len())
            picks = _generate_dataframe(
                [plan], m, branch_seed(seed, value), row_offset
            )["__pick"]
            values = frames.plain(keys.gather(picks)).cast(dtype)
            drawn = (
                pl.when((frames.column(on) == pl.lit(value)) & drawn.is_not_null())
                .then(pl.lit(values))
                .otherwise(drawn)
            )
        return df.with_columns(drawn.alias(column))

    n = frame_rows if frame_rows is not None else m
    plan = on_plan(columns[on], n)
    ends = plan.ends
    starts = ends - pl.Series(plan.counts, dtype=pl.UInt64)
    drawn = permuted_indices(n, pass_seed(seed, "on"), row_offset, m)
    bucket = ends.search_sorted(drawn, side="right")
    ranks = drawn - starts.gather(bucket)
    written = frames.plain(df[column])
    present = written.is_not_null()
    kinds = plan.values.to_list()
    for value, keys in branch_keys.items():
        at = kinds.index(value)
        shortfall = branch_shortfall(spec_name, key, value, plan.counts[at], keys.len())
        if shortfall is not None:
            raise GenerationError(shortfall)
        hit = (bucket == at) & present
        if not hit.any():
            continue
        picks = permuted_at(keys.len(), branch_seed(seed, value), ranks.filter(hit))
        values = frames.plain(keys.gather(picks)).cast(dtype)
        written = written.scatter(hit.arg_true(), values)
    if not columns[column].unique:
        # `(on, column)` is the key, so a branch with no table holds distinct
        # values of its own. A unique column's draw is distinct already.
        for at, value in enumerate(kinds):
            if value is None or value in branch_keys:
                continue
            hit = (bucket == at) & present
            values = _undrawn(
                key,
                value,
                columns[column],
                plan.counts[at],
                branch_seed(seed, value),
                ranks.filter(hit),
            )
            written = written.scatter(hit.arg_true(), values.cast(dtype))
    on_column = frames.plain(plan.values.gather(bucket)).cast(df.schema[on])
    return df.with_columns(written.alias(column), on_column.alias(on))
