"""A `ColRule` as a constraint: on the rows its `when` matches and no earlier
rule claimed, the value is one the rule allows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from polspec import frames
from polspec.domain import is_textual
from polspec.validation.report import FindingCode

if TYPE_CHECKING:
    from polspec.rules import ColRule
    from polspec.spec import ColSpec


from polspec._colspec.masks import in_values, out_of_bounds
from polspec.expr import root_names
from polspec.rules import rule_condition
from polspec.validation.constraints._base import Constraint, as_bounded, as_strings


@dataclass(kw_only=True)
class _RuleHolds(Constraint):
    column: str
    rule: ColRule
    rowwise: bool = True
    code: FindingCode = "rule"

    def involved(self) -> tuple[str, ...]:
        return (self.column,)

    def details(self, stats: dict[str, list]) -> dict[str, Any]:
        rule = self.rule
        details: dict[str, Any] = {"when": repr(rule.when)}
        if rule.choices is not None:
            details["choices"] = list(rule.choices)
        if rule.bounds is not None:
            details["bounds"] = [rule.bounds.min, rule.bounds.max]
        if not rule.nullable:
            details["nullable"] = False
        return details

    def message(self, count: int, samples: list, stats: dict[str, list]) -> str:
        rule = self.rule
        said = [f"when={rule.when}"]
        if rule.choices is not None:
            said.append(f"choices={rule.choices}")
        if rule.bounds is not None:
            said.append(f"bounds={rule.bounds}")
        if not rule.nullable:
            said.append("nullable=False")
        return (
            f"Column '{self.column}': found {count} value(s) violating "
            f"ColRule({', '.join(said)}). Violating samples: {samples}"
        )


def rule_constraints(
    name: str,
    spec: ColSpec,
    actual_dtype: pl.DataType,
    df_col_names: Sequence[str],
) -> list[Constraint]:
    """One constraint per ColRule, respecting first-match-wins ordering.

    Each rule only governs the rows no earlier rule already claimed, matching
    how `apply_column_rules` assigns them at generation time -- including how
    it reads a null condition. A `when` that evaluates to null on a row does
    not match there, so generation folds it to False before both testing it and
    accumulating it into `claimed`. Doing anything else here lets a null
    propagate through `~claimed` and silently excuse every later rule on that
    row, which is a row generation did rewrite and validation would not check.

    A rule whose `when` names a column the frame lacks, or holds as a dtype
    its declaration does not accept, ends the list: the rows it would have
    claimed are unknown, so no later rule can be checked.
    """
    column = frames.column(name)
    constraints: list[Constraint] = []
    claimed = pl.lit(False)

    for index, rule in enumerate(spec.rules):
        if not root_names(rule.when) <= set(df_col_names):
            # Reported through missing_cols. Which rows this rule claimed
            # cannot be known, so neither can the rows every later rule on
            # the column governs: checking them anyway reports a row this
            # rule rewrote as a failure of the next. No finding beats a
            # false one.
            break
        matches = rule_condition(rule).fill_null(False)
        applies = matches & ~claimed
        claimed = claimed | matches

        refused = _refused(column, rule, spec, actual_dtype)
        if refused is None:
            broken = column.is_null()
        elif rule.nullable:
            broken = column.is_not_null() & refused
        else:
            broken = column.is_null() | refused
        constraints.append(
            _RuleHolds(
                key=f"{name}__rule_{index}",
                mask=applies & broken,
                sample_expr=column.cast(pl.String)
                if is_textual(actual_dtype)
                else column,
                column=name,
                rule=rule,
            )
        )
    return constraints


def _refused(
    column: pl.Expr, rule: ColRule, spec: ColSpec, actual: pl.DataType
) -> pl.Expr | None:
    """The present values `rule` does not allow, or None when it says only
    that there is one."""
    if rule.choices is not None:
        if is_textual(actual):
            return ~column.cast(pl.String).is_in(as_strings(rule.choices, spec.dtype))
        return ~in_values(column, rule.choices, spec.value_dtype, actual)
    if rule.bounds is None:
        return None
    measured, dtype = as_bounded(column, spec.value_dtype, actual)
    outside = out_of_bounds(measured, rule.bounds, dtype)
    # As for a column's own bounds, a NaN is no value to be in or out.
    return outside & column.is_not_nan() if actual.is_float() else outside
