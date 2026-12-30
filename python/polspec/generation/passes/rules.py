"""`ColRule` as a pass: the rows a rule's condition matches get a value drawn
from its choices or bounds, first matching rule first.

Internal: not part of the public API.
"""

from __future__ import annotations

import dataclasses

import polars as pl

from polspec import frames
from polspec._ffi import column_plan
from polspec._ffi import generate_dataframe as _generate_dataframe
from polspec.dtypes import typed_values
from polspec.generation.engine import generate_random
from polspec.generation.seeds import pass_seed
from polspec.rules import ColRule, rule_condition
from polspec.spec import ColSpec


def sample_choices(
    choices: tuple,
    n: int,
    seed: int | None,
    weights: tuple[float, ...] | None = None,
    dtype: pl.DataType | None = None,
    row_offset: int = 0,
) -> pl.Series:
    """Rows `[row_offset, row_offset + n)` of a column drawn (with
    replacement) from `choices` according to `weights`, typed as `dtype`
    when one is given: an engine column, so a window of it is the whole
    column's rows there.
    """
    domain = (
        typed_values(choices, dtype) if dtype is not None else pl.Series(list(choices))
    )
    if n == 0:
        return domain.clear()
    if len(choices) == 1:
        return domain.gather(pl.repeat(0, n, dtype=pl.UInt32, eager=True))
    plan = column_plan(
        "__idx",
        "index",
        n_categories=len(choices),
        weights=[float(w) for w in weights] if weights is not None else None,
    )
    idx = _generate_dataframe([plan], n, seed, row_offset)["__idx"]
    return domain.gather(idx)


# Below one row in this many, a rule on a text column builds and scatters only
# the rows it matches; above, it builds every row and selects, which costs less
# than a scatter of most of the column. A column of any other type is always
# selected: its values cost less to build than its rows do to find.
_SCATTER_SHARE = 4


def _source(rule: ColRule, spec: ColSpec) -> ColSpec:
    """The column a rule without choices takes its values from: one drawn
    evenly between its bounds, an open end being the column's own; or, for a
    rule that only says there is a value, the column as declared with no
    nulls."""
    if rule.bounds is None:
        return dataclasses.replace(
            spec, nullable=False, null_probability=0.0, rules=(), validators=()
        )
    low, high = rule.bounds.min, rule.bounds.max
    if spec.bounds is not None:
        low = spec.bounds.min if low is None else low
        high = spec.bounds.max if high is None else high
    return ColSpec(spec.dtype, bounds=(low, high), seed_name=spec.seed_name)


def _drawn(
    name: str,
    rule: ColRule,
    spec: ColSpec,
    seed: int | None,
    row_offset: int,
    n: int,
    rows: pl.Series | None = None,
) -> pl.Series:
    """What `rule` gives the window's `n` rows, or those at `rows` alone.

    The draw covers the window whole -- a row's value is its position's --
    but choices are drawn as indices, so a rule matching a tenth of the rows
    builds a tenth of the values."""
    if rule.choices is None:
        values = generate_random({name: _source(rule, spec)}, n, seed, row_offset)
        drawn = values.to_series()
        return drawn if rows is None else drawn.gather(rows)
    if rows is None:
        return sample_choices(
            rule.choices,
            n,
            seed,
            weights=rule.weights,
            dtype=spec.dtype,
            row_offset=row_offset,
        )
    domain = typed_values(rule.choices, spec.dtype)
    if len(rule.choices) == 1:
        return domain.gather(pl.repeat(0, rows.len(), dtype=pl.UInt32, eager=True))
    weights = rule.weights
    plan = column_plan(
        "__idx",
        "index",
        n_categories=len(rule.choices),
        weights=[float(w) for w in weights] if weights is not None else None,
    )
    idx = _generate_dataframe([plan], n, seed, row_offset)["__idx"]
    return domain.gather(idx.gather(rows))


def apply_column_rules(
    df: pl.DataFrame,
    name: str,
    spec: ColSpec,
    seed: int | None,
    *,
    row_offset: int = 0,
) -> pl.DataFrame:
    """Overwrites `name` on the rows its own ColRules match.

    A vectorised pass over the frame as it stands: a row matching a rule's
    `when` takes that rule's value (first matching rule wins); everything
    else keeps the value it already had. Each rule's values are a column of
    their own, drawn in full from its choices or bounds -- keyed by `seed`
    and the rule's place, rows `[row_offset, ...)` of the whole frame's --
    and the pass selects from it. So a row's value depends on that row
    alone, not on how many rows matched before it, and a batch holds the
    values the whole frame holds there.

    `when` sees the frame this pass is given, so a rule keyed on a column
    another pass rewrites reads the rewritten values -- the same values
    validation will check the rule against. `polspec.pass_order.order`
    decides which pass runs first.

    A null stays a null, unless the rule says `nullable=False`. The column's
    nullability was decided when it was drawn, at the declared rate; a rule
    says what a *value* on a matched row is, which is also all validation
    checks it against. A rule that says only `nullable=False` is the other
    way about: it fills the nulls and leaves the values.
    """
    if df.height == 0 or not spec.rules:
        return df
    column = frames.plain(df[name])  # renamed back below
    null = column.is_null()
    text = column.dtype in (pl.String, pl.Binary)
    claimed = pl.repeat(False, df.height, eager=True)
    for index, rule in enumerate(spec.rules):
        applies = (
            df.select(rule_condition(rule).fill_null(False)).to_series() & ~claimed
        )
        claimed = claimed | applies
        if rule.choices is None and rule.bounds is None:
            mask = applies & null
        else:
            mask = applies & ~null if rule.nullable else applies
        matched = mask.sum()
        if not matched:
            continue
        rule_seed = None if seed is None else pass_seed(seed, f"rule:{index}")
        if text and matched * _SCATTER_SHARE < df.height:
            # A rule matching few rows builds only theirs, and writes them in.
            rows = mask.arg_true()
            column = column.scatter(
                rows, _drawn(name, rule, spec, rule_seed, row_offset, df.height, rows)
            )
        else:
            values = _drawn(name, rule, spec, rule_seed, row_offset, df.height)
            column = column.zip_with(~mask, values)
    return df.with_columns(column.alias(name))
