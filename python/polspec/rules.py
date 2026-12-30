"""`ColRule` -- a column's values, restricted on the rows a condition matches.

The declaration, and the check that a rule's choices are distinct. The pass
that applies it to a generated frame is `polspec.generation.passes.rules`.

Internal: not part of the public API.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from polspec._removed import refuse_keyword
from polspec.bound import Bound, coerce_bound, is_pair
from polspec.dtypes import typed_values
from polspec.errors import SpecError
from polspec.expr import Pred, root_names


def reject_duplicate_choices(
    choices: tuple, label: str, dtype: pl.DataType | None = None
) -> None:
    """Rejects a choice that appears twice.

    With a `dtype`, "twice" means twice *once cast to that dtype*: `1` and
    `"1"` on a String column are one value. Without one, as written. Weights
    are positional, so a repeated choice would quietly double its share.
    """
    if dtype is None:
        seen: set = set()
        dupes = []
        for c in choices:
            if c in seen:
                dupes.append(c)
            seen.add(c)
        if dupes:
            raise SpecError(f"{label} contains duplicate values {dupes}")
        return
    try:
        typed = typed_values(choices, dtype)
    except Exception:  # noqa: BLE001 - the domain check reports what the dtype cannot hold
        return
    if typed.n_unique() == len(typed):
        return
    dupes = typed.filter(typed.is_duplicated()).unique(maintain_order=True).to_list()
    raise SpecError(
        f"{label} contains values that are the same once cast to {dtype}: {dupes}"
    )


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class ColRule:
    """Restricts a column's values on rows where `when` matches.

    Generation gives those rows a value the rule allows, in place of
    whatever was freely generated for them, and validation reports one that
    holds any other. Multiple rules on the *same* column are checked in
    declaration order, first match wins (like SQL CASE/WHEN).

    A rule gives `choices` or `bounds`, not both; `nullable=False` goes beside
    either, or stands on its own.

    Parameters
    ----------
    when : Pred
        The condition, built with `polspec.col()`.
    choices : Sequence | dict, optional
        The values a matching row may hold, each as likely, or
        `{value: weight}`. A `None` among them writes a null.
    bounds : tuple | Bound, optional
        The inclusive `(min, max)` a matching row's value lies in, drawn
        evenly between them, for a numeric or temporal column. An end given
        as None is the column's own. *Since 2.5.*
    nullable : bool, optional
        False says a matching row always holds a value. By default a rule
        leaves alone the nulls a nullable column has. On its own, a matching
        row that would be null is drawn as the column declares, and one that
        holds a value keeps it. *Since 2.5.*

    Notes
    -----
    `when` is evaluated against the frame as it stands when the rule runs,
    and the passes run in dependency order: a rule keyed on a column that
    another rule or a foreign key rewrites sees the rewritten values -- the
    same values validation checks the rule against. Two columns whose rules
    each read what the other writes have no such order and are rejected at
    declaration.

    `when` is a predicate built with `polspec.col()`, not an arbitrary polars
    expression, so that every rule can round-trip through a spec file:

        ColRule(when=col("region") == "UK", choices=["RoyalMail"])
        ColRule(when=col("region").is_in(["US", "EU"]) & (col("qty") > 10), choices=["UPS"])

    Examples
    --------
    >>> spec = TableSpec("Shipments", {
    ...     "region": ColSpec(pl.Enum(["UK", "US"])),
    ...     "carrier": ColSpec(pl.Enum(["RoyalMail", "UPS"]), rules=[
    ...         ColRule(when=col("region") == "UK", choices=["RoyalMail"]),
    ...     ]),
    ... })
    >>> frame = generate(spec, 1_000, seed=1)
    >>> frame.filter(pl.col("region") == "UK")["carrier"].unique().to_list()
    ['RoyalMail']
    >>> refunds = TableSpec("Payments", {
    ...     "kind": ColSpec(pl.Enum(["sale", "refund"])),
    ...     "amount": ColSpec(pl.Int64, bounds=(-500, 500), rules=[
    ...         ColRule(when=col("kind") == "refund", bounds=(None, -1)),
    ...     ]),
    ... })
    >>> frame = generate(refunds, 1_000, seed=1)
    >>> bool((frame.filter(pl.col("kind") == "refund")["amount"] < 0).all())
    True
    """

    # Annotated with what a constructed ColRule holds; what the constructor
    # accepts is spelled out in the `__init__` below.
    when: Pred
    choices: tuple[Any, ...] | None = None
    bounds: Bound[Any] | None = None
    nullable: bool = True
    # Read as `weights`; declared through `choices={value: weight}`.
    _weights: tuple[float, ...] | None = None

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            when: Pred,
            choices: Sequence[Any] | Mapping[Any, float] | None = None,
            bounds: Bound[Any] | tuple[Any, Any] | list[Any] | None = None,
            nullable: bool = True,
        ) -> None: ...

    @property
    def weights(self) -> tuple[float, ...] | None:
        """Each choice's weight, in order, or None when each is as likely.
        Declared as `choices={value: weight}`."""
        return self._weights

    def __post_init__(self) -> None:
        if not isinstance(self.when, Pred):
            hint = ""
            if isinstance(self.when, dict) and "column" in self.when:
                hint = (
                    " The one-column dict was removed: write "
                    f"col({self.when['column']!r}) == ... instead."
                )
            raise SpecError(
                "ColRule.when must be a predicate built with col(), got "
                f"{type(self.when).__name__}.{hint}"
            )
        if not root_names(self.when):
            raise SpecError(
                f"ColRule.when must reference at least one column, got {self.when!r}"
            )
        if not isinstance(self.nullable, bool):
            raise SpecError(
                f"ColRule.nullable must be True or False, got {self.nullable!r}"
            )
        self._normalize_bounds()
        if self.choices is None:
            if self._weights is not None:
                raise SpecError("ColRule weights need choices to weigh")
            if self.bounds is None and self.nullable:
                raise SpecError(
                    "ColRule says nothing about the rows it matches. Give it "
                    "choices=, bounds= or nullable=False."
                )
            return
        if self.bounds is not None:
            raise SpecError(
                "ColRule takes choices or bounds, not both: choices are the "
                "whole of what a matching row may hold. Leave out the ones "
                "outside the bounds, and drop bounds."
            )
        self._normalize_choices(self.choices)

    def _normalize_bounds(self) -> None:
        raw: Any = self.bounds
        if raw is None or isinstance(raw, Bound):
            ends = raw
        elif is_pair(raw):
            # Text -- a date or a Decimal, as a spec file holds one -- is
            # read by the column, which knows its type.
            text = any(isinstance(end, str) for end in raw)
            ends = tuple(raw) if text else coerce_bound(raw)
        else:
            raise SpecError(f"ColRule.bounds must be a (min, max) pair, got {raw!r}")
        if isinstance(ends, Bound) and ends.is_open_both:
            raise SpecError(
                "ColRule.bounds has two open ends, which constrain nothing. "
                "Give at least one."
            )
        object.__setattr__(self, "bounds", ends)

    def _normalize_choices(self, choices: Any) -> None:
        if isinstance(choices, dict):
            object.__setattr__(
                self, "_weights", tuple(float(w) for w in choices.values())
            )
            choices = tuple(choices.keys())
        else:
            choices = tuple(choices)
            if self.weights is not None:
                object.__setattr__(
                    self, "_weights", tuple(float(w) for w in self.weights)
                )
        object.__setattr__(self, "choices", choices)
        if not choices:
            raise SpecError("ColRule.choices must not be empty")
        if not self.nullable and None in choices:
            raise SpecError(
                "ColRule.choices holds None, which writes a null, and "
                "nullable=False says a matching row holds none. Drop one."
            )
        reject_duplicate_choices(choices, "ColRule.choices")
        if self.weights is not None:
            if len(self.weights) != len(choices):
                raise SpecError(
                    f"Length of weights ({len(self.weights)}) must match length of choices ({len(choices)})"
                )
            if any(w < 0 for w in self.weights):
                raise SpecError("Weights must all be non-negative")
            if sum(self.weights) <= 0:
                raise SpecError("Sum of weights must be positive")

    def __eq__(self, other: object) -> bool:
        # `when` is a Pred, whose `==` builds a predicate; compare its data form.
        if not isinstance(other, ColRule):
            return False
        return (
            self.when.equals(other.when)
            and self.choices == other.choices
            and self.weights == other.weights
            and self.bounds == other.bounds
            and self.nullable == other.nullable
        )

    def __hash__(self) -> int:
        return hash((self.when, self.choices, self.weights, self.bounds, self.nullable))

    @property
    def writes_nulls(self) -> bool:
        """Whether `None` is among the choices."""
        return self.choices is not None and None in self.choices

    def __repr__(self) -> str:
        """`ColRule(when=..., choices=...)`, weighted choices each beside its
        weight -- the spelling that declares it."""
        said = [f"when={self.when!r}"]
        if self.choices is not None and self.weights is not None:
            pairs = zip(self.choices, self.weights, strict=True)
            shown = ", ".join(f"{v!r}: {w!r}" for v, w in pairs)
            said.append(f"choices={{{shown}}}")
        elif self.choices is not None:
            said.append(f"choices={list(self.choices)!r}")
        if self.bounds is not None:
            ends = self.bounds
            low, high = (ends.min, ends.max) if isinstance(ends, Bound) else ends
            said.append(f"bounds=({low!r}, {high!r})")
        if not self.nullable:
            said.append("nullable=False")
        return f"ColRule({', '.join(said)})"


refuse_keyword(ColRule, "weights", "choices={value: weight}")


def rule_condition(rule: ColRule) -> pl.Expr:
    return rule.when.to_expr()
