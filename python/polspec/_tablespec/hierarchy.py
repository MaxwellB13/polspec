"""What a table checks of its hierarchy: its columns, the keys that supply its
references, and its kind.

Internal: not part of the public API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from polspec._tablespec.keys import kind_bucket
from polspec.domain import Domain
from polspec.errors import SpecError
from polspec.foreign_key import ForeignKey
from polspec.hierarchy import Hierarchy
from polspec.spec import column_kind

if TYPE_CHECKING:
    from polspec.tablespec import TableSpec


def links(spec: TableSpec) -> None:
    """Rejects a hierarchy that cannot be built over these columns.

    The pass overwrites both columns outright, so anything else that also
    writes one of them has no order that leaves both satisfied -- the same
    reason a composite key refuses to share a column with a rule.
    """
    h = spec.hierarchy
    if h is None:
        return
    if not isinstance(h, Hierarchy):
        raise SpecError(
            f"TableSpec.hierarchy must be a Hierarchy, got {type(h).__name__}"
        )
    named = (("child", h.child), ("parent", h.parent), ("kind", h.kind))
    for label, name in named:
        if name is not None and name not in spec.columns:
            raise SpecError(
                f"Hierarchy.{label} references unknown column {name!r} on {spec.name}"
            )
    child_kind = kind_bucket(column_kind(spec.columns[h.child].dtype))
    parent_kind = kind_bucket(column_kind(spec.columns[h.parent].dtype))
    if child_kind != parent_kind:
        raise SpecError(
            f"Hierarchy on {spec.name!r}: {h.child!r} "
            f"({spec.columns[h.child].dtype}) and {h.parent!r} "
            f"({spec.columns[h.parent].dtype}) hold the same references and "
            "must be dtype-compatible."
        )
    for name in h.columns:
        if spec.columns[name].rules:
            raise SpecError(
                f"Column {name!r} carries rules and is part of the hierarchy "
                f"on {spec.name}. The hierarchy pass rewrites both its "
                "columns from one pool of references, so a rule assigning "
                "values from a fixed set would break the links it just "
                "made. Keep the rules, or the hierarchy, but not both."
            )
    _link_keys(spec, h)
    if spec.columns[h.parent].unique:
        raise SpecError(
            f"Hierarchy.parent {h.parent!r} on {spec.name} is declared "
            "unique=True, but a reference with more than one child appears "
            "in the parent column once per child. Declare unique=True on "
            f"the child column ({h.child!r}) instead, where it is true."
        )
    if h.kind is not None:
        _kind(spec, h)


def _link_keys(spec: TableSpec, h: Hierarchy) -> None:
    """A foreign key on a link column supplies the hierarchy's references
    (2.3): one column, into another table, one key a column -- and one
    on each pointing at the same column, since a node with children is
    in both. Nothing else may key a column the hierarchy writes."""
    keyed: dict[str, ForeignKey] = {}
    for fk in spec.foreign_keys:
        written = sorted(set(fk.columns).intersection(h.columns))
        if not written:
            continue
        problem = None
        if h.kind in fk.columns:
            problem = f"{h.kind!r} is the kind column, which the hierarchy writes"
        elif len(fk.columns) != 1:
            problem = (
                "the key has more than one column, and a key supplying a "
                "hierarchy's references has one"
            )
        elif fk.references == "self":
            problem = (
                "the key points at this spec's own rows, which the "
                "hierarchy already links, child to parent"
            )
        elif h.layout == "whole":
            problem = (
                "the hierarchy has layout='whole', 2.0's builder, which "
                "draws its references from the column alone"
            )
        elif written[0] in keyed:
            problem = f"ForeignKey {keyed[written[0]].name!r} keys it already"
        if problem is not None:
            raise SpecError(
                f"ForeignKey {fk.name!r} on {spec.name} keys hierarchy "
                f"column(s) {written}, but {problem}. Drop the key, or the "
                "hierarchy."
            )
        keyed[written[0]] = fk
    child, parent = keyed.get(h.child), keyed.get(h.parent)
    if (
        child is not None
        and parent is not None
        and (child.references, child.ref_columns)
        != (parent.references, parent.ref_columns)
    ):
        raise SpecError(
            f"The hierarchy on {spec.name} is keyed to two tables: "
            f"{h.child!r} to {child.references}.{child.ref_columns[0]} "
            f"and {h.parent!r} to {parent.references}."
            f"{parent.ref_columns[0]}. A node with children is in both "
            "columns, so its reference must satisfy both keys: point "
            "them at the same column, or key the parent alone."
        )


def _kind(spec: TableSpec, h: Hierarchy) -> None:
    """The kind column holds a finite set of values, `internal` among
    them, and repeats: the hierarchy writes each child's kind from it."""
    column = spec.columns[str(h.kind)]
    values = Domain.of(column).values
    if values is None:
        raise SpecError(
            f"Hierarchy.kind {h.kind!r} on {spec.name} has no finite set of "
            "values to write: declare its choices, or an Enum dtype."
        )
    if h.internal not in values:
        raise SpecError(
            f"Hierarchy.internal {h.internal!r} is not one of kind column "
            f"{h.kind!r}'s values on {spec.name}: {list(values)}"
        )
    if column.unique:
        raise SpecError(
            f"Hierarchy.kind {h.kind!r} on {spec.name} is declared "
            "unique=True, but every child with children takes the same "
            f"kind, {h.internal!r}."
        )
