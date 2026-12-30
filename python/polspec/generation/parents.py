"""The parent tables a call was given, as the keys a pass draws from.

`references=` names tables by spec, and any of them may be lazy. A call
reads each table once and each key's distinct values once, however many
windows, keys and passes ask for them (`Parents`); what can be refused of
them before a row is made is refused here.

Internal: not part of the public API.
"""

from __future__ import annotations

import difflib
import warnings
from typing import Any

import polars as pl

from polspec import frames
from polspec.errors import GenerationError
from polspec.foreign_key import ForeignKey, PolymorphicKey, key_branches
from polspec.frames import References
from polspec.generation.passes.foreign_keys import (
    parent_keys_of,
    unique_parent_shortfall,
)
from polspec.generation.passes.hierarchy import Supplied
from polspec.generation.passes.polymorphic import (
    branch_shortfall,
    check_disjoint,
    on_plan,
)
from polspec.pass_order import hierarchy_keys, hierarchy_polymorphic, ranks_branches
from polspec.tablespec import TableSpec, resolve_references

__all__ = [
    "Parents",
    "check_overlaps",
    "check_shortfalls",
    "warn_overwritten",
    "warn_unused",
]


class Parents:
    """The tables `references=` gave the keys of one spec, read when first
    asked for and once: a `LazyFrame` is collected once a call, for the
    columns the keys name, and a key's distinct values -- which take
    hashing every parent row -- are read once for every window."""

    def __init__(self, spec: TableSpec, references: References) -> None:
        given = resolve_references(references, lambda frame: frame)
        self.given = frozenset(given)
        # Each table a key names, and the columns its keys draw from.
        self._columns: dict[str, dict[str, None]] = {}
        for fk in key_branches(spec):
            if fk.references != "self":
                named = self._columns.setdefault(fk.references, {})
                named.update(dict.fromkeys(fk.ref_columns))
        self._tables: dict[str, pl.DataFrame | pl.LazyFrame] = {
            name: frame
            for name, frame in given.items()
            if name in self._columns and frame is not None
        }
        self._keys: dict[tuple[str, tuple[str, ...]], pl.DataFrame] = {}

    @property
    def wanted(self) -> frozenset[str]:
        """Every table a key of the spec points at."""
        return frozenset(self._columns)

    def keys(self, fk: ForeignKey) -> pl.DataFrame | None:
        """The distinct keys `fk`'s parent offers (`parent_keys_of`), or None
        when its table was not given."""
        at = (fk.references, fk.ref_columns)
        if at not in self._keys:
            table = self._tables.get(fk.references)
            if table is None:
                return None
            if isinstance(table, pl.LazyFrame):
                columns = frames.columns(list(self._columns[fk.references]))
                table = self._tables[fk.references] = table.select(columns).collect()
            self._keys[at] = parent_keys_of(fk, table)
        return self._keys[at]

    def supplied(
        self, fk: ForeignKey | None, *, label: str | None = None
    ) -> Supplied | None:
        """`fk`'s parent keys as the references a pass draws, or None for no
        key, or one whose table was not given."""
        keys = None if fk is None else self.keys(fk)
        if fk is None or keys is None:
            return None
        return Supplied(fk.name, keys.to_series(), label=label)

    def branches(self, key: PolymorphicKey) -> dict[Any, Supplied]:
        """Each branch of `key` whose table was given, by its value."""
        out: dict[Any, Supplied] = {}
        for value, fk in key.branches.items():
            label = f"PolymorphicKey {key.name!r} ({key.on}={value!r})"
            supplied = self.supplied(fk, label=label)
            if supplied is not None:
                out[value] = supplied
        return out


def warn_unused(spec: TableSpec, parents: Parents, *, stacklevel: int) -> None:
    """Warns when a supplied parent went unused *and* a key went unfilled.

    A foreign key whose target has no data is left exactly as freely
    generated, which is documented and deliberate -- `references` is optional.
    What is not deliberate is supplying a parent under a name nothing asked
    for: the caller believes that key was satisfied, generation quietly did
    not satisfy it, and `validate()` then reports the key as unresolved. A
    misspelled spec name is the usual cause.

    Both halves have to hold before this says anything. A `Registry` hands
    every spec the whole set of frames generated so far, most of which any one
    spec has no key for, so an unused parent on its own is ordinary.
    """
    if not parents.given or not parents.wanted:
        return
    unfilled = sorted(parents.wanted - parents.given)
    unused = sorted(parents.given - parents.wanted)
    if not unfilled or not unused:
        return
    hints = []
    for name in unfilled:
        close = difflib.get_close_matches(name, unused, n=1)
        hints.append(f"{name!r}{f' (supplied {close[0]!r}?)' if close else ''}")
    warnings.warn(
        f"{spec.name}: references={{...}} supplied {unused} that no foreign key "
        f"points at, while {', '.join(hints)} went unfilled. Those columns are "
        "generated freely, so validate() will report the key as unresolved. "
        f"{spec.name} references: {sorted(parents.wanted)}.",
        stacklevel=stacklevel + 1,
    )


def warn_overwritten(spec: TableSpec, parents: Parents, *, stacklevel: int) -> None:
    """Warns of a rule with `choices` on a column a foreign key fills: the key
    runs last and writes its parent's values, whatever the rule chose, so
    `validate()` finds the rule broken.

    Not refused, as a rule with `bounds` is: such a spec was accepted before
    2.5, and holds for data that is only validated. A rule that chooses null
    is kept, since the key leaves nulls be."""
    in_tree = {fk.name for fk in hierarchy_keys(spec) if fk is not None}
    for fk in spec.foreign_keys:
        filled = fk.references == "self" or fk.references in parents.given
        if fk.name in in_tree or not filled:
            continue
        for name in fk.columns:
            if any(
                value is not None
                for rule in spec.columns[name].rules
                for value in rule.choices or ()
            ):
                warnings.warn(
                    f"{spec.name}: a rule on {name!r} chooses its values, and "
                    f"ForeignKey {fk.name!r} then fills the column from its "
                    "parent, so the rows the rule matches may break it. Drop "
                    "the rule, or key a column of its own.",
                    stacklevel=stacklevel + 1,
                )


def check_overlaps(spec: TableSpec, parents: Parents) -> None:
    """Refuses a polymorphic key whose column must hold distinct values --
    unique, or a hierarchy's child -- drawn from tables that share a key. A
    table two branches, or a branch and the parent key, name is one source."""
    tree_key = hierarchy_polymorphic(spec)
    for key in spec.polymorphic_keys:
        if key is not tree_key and not spec.columns[key.column].unique:
            continue
        sources: dict[str, pl.Series] = {}
        for value, supplied in parents.branches(key).items():
            fk = key.branches[value]
            sources.setdefault(f"{fk.references}.{fk.ref_columns[0]}", supplied.values)
        parent_fk = hierarchy_keys(spec)[0] if key is tree_key else None
        got = parents.supplied(parent_fk)
        if parent_fk is not None and got is not None:
            name = f"{parent_fk.references}.{parent_fk.ref_columns[0]}"
            sources.setdefault(name, got.values)
        check_disjoint(key, sources, spec.columns[key.column].dtype)


def check_shortfalls(spec: TableSpec, parents: Parents, rows: int) -> None:
    """Refuses a parent too small for the distinct keys `rows` rows take.

    A stream asks before its first batch: a unique key draws the whole
    frame's keys window by window, so the pass alone would refuse only when
    a later batch ran past the parent, halfway through a sink. A key
    supplying a hierarchy is the hierarchy's to measure: it needs a key a
    node, not a key a row.
    """
    in_tree = {fk.name for fk in hierarchy_keys(spec) if fk is not None}
    for fk in spec.foreign_keys:
        if fk.name in in_tree or fk.every_parent:
            continue  # the hierarchy's to measure, or `shared_out`'s
        keys = parents.keys(fk)
        if keys is None:
            continue
        shortfall = unique_parent_shortfall(fk, spec.columns, keys.height, rows)
        if shortfall is not None:
            raise GenerationError(shortfall)
    tree_key = hierarchy_polymorphic(spec)
    for key in spec.polymorphic_keys:
        if key is tree_key or not ranks_branches(spec, key):
            continue
        plan = on_plan(spec.columns[key.on], rows)
        branches = parents.branches(key)
        for value, needed in zip(plan.values.to_list(), plan.counts, strict=True):
            if value is None or value not in branches:
                continue
            have = branches[value].values.len()
            shortfall = branch_shortfall(spec.name, key, value, needed, have)
            if shortfall is not None:
                raise GenerationError(shortfall)
