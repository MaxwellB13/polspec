"""What a table checks of its foreign and polymorphic keys: their columns, their
targets' where those are known, and that nothing else writes what they do.

Internal: not part of the public API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from polspec.domain import Domain
from polspec.errors import SpecError
from polspec.foreign_key import ForeignKey, PolymorphicKey
from polspec.hierarchy import Hierarchy
from polspec.pass_order import ranks_branches
from polspec.spec import column_kind

if TYPE_CHECKING:
    from polspec.tablespec import TableSpec


def kind_bucket(kind: str) -> str:
    # String/Enum/Categorical columns are all textual domains that can
    # reasonably reference one another (a plain String key pointing at an
    # Enum primary key), so they share one bucket.
    return "string" if kind in ("string", "enum", "categorical") else kind


def foreign_keys(spec: TableSpec) -> None:
    seen: dict[str, ForeignKey] = {}
    for fk in spec.foreign_keys:
        prior = seen.get(fk.name)
        if prior is not None and prior != fk:
            raise SpecError(
                f"Duplicate ForeignKey name {fk.name!r} on {spec.name}: two keys "
                "have it and differ. Give each a distinct name, or drop one."
            )
        seen[fk.name] = fk
        _key(spec, fk)
        if fk.skew and any(spec.columns[name].unique for name in fk.columns):
            raise SpecError(
                f"ForeignKey {fk.name!r} on {spec.name!r} has a skew on a unique "
                "column: no parent there has more than one row, so none has more "
                "than another. Drop one of the two."
            )
        for name in fk.columns:
            if any(rule.bounds is not None for rule in spec.columns[name].rules):
                raise SpecError(
                    f"ForeignKey {fk.name!r} on {spec.name!r} keys {name!r}, "
                    "which has a rule with bounds: the key writes the parent's "
                    "values, whatever the rule asks. Drop one of the two; a rule "
                    "with choices=[None] or nullable=False can stay, since the "
                    "key keeps to where the nulls are."
                )


def _key(spec: TableSpec, fk: ForeignKey) -> None:
    """One key's columns and its target's, when the target is known:
    a `ForeignKey`, or a branch of a `PolymorphicKey`."""
    for col in fk.columns:
        if col not in spec.columns:
            raise SpecError(
                f"ForeignKey {fk.name!r} on {spec.name!r} references "
                f"unknown local column {col!r}"
            )

    target = _target(spec, fk)
    if target is None:
        # A name with no spec behind it yet (a key read from a file).
        # The registry resolves and checks it later.
        return
    target_name = "self" if fk.references == "self" else target.name
    for ref_col in fk.ref_columns:
        if ref_col not in target.columns:
            raise SpecError(
                f"ForeignKey {fk.name!r} on {spec.name!r} references "
                f"unknown column {ref_col!r} on {target_name!r}"
            )
    for col, ref_col in zip(fk.columns, fk.ref_columns, strict=True):
        local_kind = kind_bucket(column_kind(spec.columns[col].dtype))
        ref_kind = kind_bucket(column_kind(target.columns[ref_col].dtype))
        if local_kind != ref_kind:
            raise SpecError(
                f"ForeignKey {fk.name!r} on {spec.name!r}: column "
                f"{col!r} ({spec.columns[col].dtype}) is not "
                f"dtype-compatible with referenced column {ref_col!r} "
                f"({target.columns[ref_col].dtype}) on {target_name!r}"
            )
        local_domain = Domain.of(spec.columns[col])
        conflict = local_domain.rejects(Domain.of(target.columns[ref_col]))
        if conflict is not None:
            raise SpecError(
                f"ForeignKey {fk.name!r} on {spec.name!r}: column "
                f"{col!r} is declared {local_domain}, but the key fills "
                f"it with values from {ref_col!r} on {target_name!r}, "
                f"where {conflict}. A foreign key overwrites its column "
                "with the parent's values, so widen or drop this "
                "column's own bounds/choices, or narrow the parent's."
            )
        # NaN is not a value, so `Domain` says nothing of it; but a
        # parent that holds NaN hands its NaN keys to the child, which
        # then fails its own `nan` claim.
        parent_nan = target.columns[ref_col].nan_probability
        if parent_nan and not spec.columns[col].nan_probability:
            raise SpecError(
                f"ForeignKey {fk.name!r} on {spec.name!r}: column "
                f"{col!r} declares no NaN, but the key fills it from "
                f"{ref_col!r} on {target_name!r}, which declares "
                f"nan_probability={parent_nan}. Declare nan_probability "
                "on this column too, or drop the parent's."
            )


def _target(spec: TableSpec, fk: ForeignKey) -> TableSpec | None:
    """The spec a foreign key points at.

    This spec for `"self"`, the bound target when the key was declared
    against a spec object, `None` for a bare name nothing has resolved.
    """
    if fk.references == "self":
        return spec
    return fk.target


def polymorphic_keys(spec: TableSpec) -> None:
    """Each `PolymorphicKey`: its columns are the spec's, `on` holds a
    finite set of values each with an entry and none without one, each
    branch is a key `_key` accepts, and nothing else writes
    the key's column -- but the hierarchy, whose child column a key
    keyed by its kind supplies (`_tree_key_problem`). A key drawing its
    branches distinct (`ranks_branches`) writes `on` too, in exact
    shares, so nothing else may write that."""
    taken = {fk.name for fk in spec.foreign_keys}
    written = {c for fk in spec.foreign_keys for c in fk.columns}
    h = spec.hierarchy
    if h is not None:
        written |= set(h.columns)
    for key in spec.polymorphic_keys:
        label = f"PolymorphicKey {key.name!r} on {spec.name}"
        if key.name in taken:
            raise SpecError(f"{label} has the name of another key on it.")
        taken.add(key.name)
        for column in (key.column, key.on):
            if column not in spec.columns:
                raise SpecError(f"{label} references unknown column {column!r}")
        values = Domain.of(spec.columns[key.on]).values
        if values is None and spec.columns[key.on].dtype == pl.Boolean:
            values = (False, True)
        if values is None:
            raise SpecError(
                f"{label} names its branch by {key.on!r}, which has no finite "
                "set of values: declare its choices, or an Enum or Boolean "
                "dtype."
            )
        declared = list(values)
        missing = [v for v in declared if v not in key.targets]
        if missing:
            raise SpecError(
                f"{label} has no entry for {missing}, value(s) {key.on!r} "
                "takes. Give each a target, or None for a table not "
                "modelled yet."
            )
        extra = [v for v in key.targets if v not in declared]
        if extra:
            raise SpecError(
                f"{label} has an entry for {extra}, which {key.on!r} never "
                f"takes: its values are {declared}."
            )
        column = spec.columns[key.column]
        in_tree = h is not None and key.column == h.child
        problem = None
        if in_tree:
            problem = _tree_key_problem(spec, key, h)
        elif key.column in written:
            problem = "a foreign key or the hierarchy writes it"
        elif column.rules:
            problem = "it carries rules"
        elif column.derive is not None:
            problem = "it is derived"
        if problem is not None:
            raise SpecError(
                f"{label} keys {key.column!r}, but {problem}. Drop one of the two."
            )
        written.add(key.column)
        if ranks_branches(spec, key) and not in_tree:
            on = spec.columns[key.on]
            problem = None
            if key.on in written:
                problem = "a key or the hierarchy writes it"
            elif on.rules:
                problem = "it carries rules"
            elif on.derive is not None:
                problem = "it is derived"
            elif on.unique:
                problem = "it is unique, and each value names many rows"
            if problem is not None:
                held = (
                    f"keys the unique column {key.column!r}"
                    if column.unique
                    else f"keys {key.column!r}, unique together with {key.on!r}"
                )
                undo = (
                    f"{key.column!r}'s unique=True"
                    if column.unique
                    else "the __unique_together__ group"
                )
                raise SpecError(
                    f"{label} {held}, so it writes {key.on!r} itself, in "
                    f"exact shares of its weights -- but {problem}. Drop "
                    f"one of the two, or {undo}."
                )
            written.add(key.on)
        for fk in key.branches.values():
            _key(spec, fk)


def _tree_key_problem(spec: TableSpec, key: PolymorphicKey, h: Hierarchy) -> str | None:
    """Why `key`, on the hierarchy's child column, cannot supply its
    references, or None (2.3): its branch is the hierarchy's kind, the
    layout is positional, no foreign key keys the child too, and the
    internal kind's branch, if any, is the parent key's table."""
    if h.kind is None or key.on != h.kind:
        return (
            f"{key.column!r} is the hierarchy's child column, which the "
            "hierarchy writes, and a key there must take its branch from "
            "the hierarchy's kind"
            + ("" if h.kind is None else f", {h.kind!r}")
            + f", not {key.on!r}"
        )
    if h.layout == "whole":
        return (
            "the hierarchy has layout='whole', 2.0's builder, which draws "
            "its references from the column alone"
        )
    for fk in spec.foreign_keys:
        if key.column in fk.columns:
            return f"ForeignKey {fk.name!r} keys it already"
    internal = key.targets.get(h.internal)
    for fk in spec.foreign_keys:
        if (
            fk.columns == (h.parent,)
            and internal is not None
            and (fk.references, fk.ref_columns)
            != (internal.references, internal.ref_columns)
        ):
            return (
                f"its {h.internal!r} branch is {internal.references}."
                f"{internal.ref_columns[0]}, and ForeignKey {fk.name!r} keys "
                f"the parent column to {fk.references}.{fk.ref_columns[0]}; "
                "a node with children is in both columns, so point them "
                "at the same column"
            )
    return None
