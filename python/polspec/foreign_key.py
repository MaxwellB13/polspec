"""`ForeignKey` -- referential integrity between specs, declared.

The pass that fills a key's column from its parent is
`polspec.generation.passes.foreign_keys`.

Internal: not part of the public API.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, Any

from polspec.constants import FILLED_IN
from polspec.errors import SpecError

if TYPE_CHECKING:
    from polspec.framespec import FrameSpec
    from polspec.tablespec import TableSpec


def default_fk_name(columns: tuple[str, ...], references: str) -> str:
    return f"fk_{'_'.join(columns)}__{references}"


@dataclass(eq=False, frozen=True, slots=True)
class ForeignKey:
    """Declares referential integrity: one or more columns must only contain
    values that exist in another FrameSpec's (or this same FrameSpec's) columns.

    Parameters
    ----------
    columns : str | Sequence[str]
        The local column(s) that must reference existing parent values.
    references : type[FrameSpec] | TableSpec | str
        The spec this key references -- a `FrameSpec` subclass, a
        `TableSpec`, or a spec's *name* -- or the literal string "self" for a
        self-referencing key (an `employee.manager_id` pointing back at
        `employee.id`). "self" always resolves to whichever spec the key ends
        up declared or inherited on, not the class it was first written in.

        After construction `references` is always a string: the target's
        name. When a spec object was given, it is kept as `target`, so its
        columns can be checked at declaration; a bare name has no `target`
        until a registry resolves it.
    ref_columns : str | Sequence[str] | None, optional
        The referenced column(s) on the target, in the same order as
        `columns`. Defaults to `columns` (same names on both sides).
    name : str | None, optional
        A human-readable identifier. Defaults to a name derived from the
        columns and target.
    every_parent : bool, optional
        Every key the parent holds is held by at least one row here, as an
        order has at least one line. Generation gives each parent one row
        and shares the rest out evenly at random, and refuses fewer rows
        than there are parents; validation reports the parents with none
        (`childless_parent`). Not for a key into the spec's own rows.
        *Since 2.5.*
    skew : float, optional
        How unevenly the parents share the rows: the most popular parent's
        rows, then the second's, fall as `1 / rank**skew`. 0, the default,
        is even; at 1 the first has twice the second's and ten times the
        tenth's. Which parents are popular is random. With `every_parent`,
        it shares out the rows past each parent's first. `drift()` reports
        data whose skew has moved (`skew_moved`); validation does not judge
        it. Not for a unique column, nor a key into the spec's own rows.
        *Since 2.5.*

    Notes
    -----
    Rows where any of `columns` is null are exempt (standard FK semantics --
    a null foreign key means "no reference", not "an invalid one").

    Examples
    --------
    >>> class CustomerSpec(FrameSpec):
    ...     id = ColSpec(pl.Int64, bounds=(1, 1_000), unique=True)
    >>> class OrderSpec(FrameSpec):
    ...     customer_id = ColSpec(pl.Int64, bounds=(1, 1_000))
    ...     __foreign_keys__ = [
    ...         ForeignKey("customer_id", references=CustomerSpec, ref_columns="id"),
    ...     ]
    >>> class EmployeeSpec(FrameSpec):
    ...     id = ColSpec(pl.Int64, unique=True)
    ...     manager_id = ColSpec(pl.Int64, nullable=True)
    ...     __foreign_keys__ = [
    ...         ForeignKey("manager_id", references="self", ref_columns="id"),
    ...     ]
    """

    # Annotated with what a constructed ForeignKey holds: tuples of names, and
    # the referenced spec's *name* whatever the constructor was handed. The
    # accepted forms are spelled out in the `__init__` below, which exists
    # only for type checkers.
    columns: tuple[str, ...]
    # Everything after this is keyword-only: a positional call would freeze
    # the order of the fields, and say nothing about what each argument is.
    _: KW_ONLY
    references: str
    ref_columns: tuple[str, ...] = FILLED_IN
    name: str = FILLED_IN
    every_parent: bool = False
    skew: float = 0.0
    # The spec the key points at, when it was declared against one or a
    # registry has resolved its name. Filled in, never passed.
    # Left out of the repr: it is the whole parent spec, and `references`
    # already names it.
    target: TableSpec | None = field(default=None, init=False, repr=False)

    if TYPE_CHECKING:

        def __init__(
            self,
            columns: str | Sequence[str],
            *,
            references: type[FrameSpec] | TableSpec | str,
            ref_columns: str | Sequence[str] | None = None,
            name: str | None = None,
            every_parent: bool = False,
            skew: float = 0.0,
        ) -> None: ...

    def __post_init__(self) -> None:
        given_cols: Any = self.columns
        cols = (given_cols,) if isinstance(given_cols, str) else tuple(given_cols)
        if not cols:
            raise SpecError("ForeignKey.columns must not be empty")
        object.__setattr__(self, "columns", cols)

        given_ref_cols: Any = self.ref_columns
        if given_ref_cols is None:
            ref_cols = cols
        elif isinstance(given_ref_cols, str):
            ref_cols = (given_ref_cols,)
        else:
            ref_cols = tuple(given_ref_cols)
        if len(ref_cols) != len(cols):
            raise SpecError(
                f"ForeignKey.ref_columns ({ref_cols}) must have the same length as "
                f"columns ({cols})"
            )
        object.__setattr__(self, "ref_columns", ref_cols)

        from polspec.tablespec import TableSpec  # local: tablespec imports this module

        ref: Any = self.references
        target: TableSpec | None = self.target
        if isinstance(ref, TableSpec):
            target, ref = ref, ref.name
        elif isinstance(ref, type) and isinstance(
            getattr(ref, "spec", None), TableSpec
        ):
            target, ref = ref.spec, ref.spec.name
        elif not isinstance(ref, str) or not ref:
            raise SpecError(
                "ForeignKey.references must be a FrameSpec subclass, a TableSpec, "
                f"a spec name, or the literal string 'self', got {self.references!r}"
            )
        if ref == "self":
            target = None
        object.__setattr__(self, "references", ref)
        object.__setattr__(self, "target", target)

        name: Any = self.name
        if name is None:
            object.__setattr__(self, "name", default_fk_name(cols, ref))

        if not isinstance(self.every_parent, bool):
            raise SpecError(
                "ForeignKey.every_parent must be True or False, got "
                f"{self.every_parent!r}"
            )
        if self.every_parent and ref == "self":
            raise SpecError(
                f"ForeignKey {self.name!r} is every_parent=True on a key into the "
                "spec's own rows: every row would need another pointing at it, "
                "so none could come last. Leave it out, or reference another spec."
            )
        given: Any = self.skew
        if (
            isinstance(given, bool)
            or not isinstance(given, (int, float))
            or not 0 <= given < math.inf
        ):
            raise SpecError(
                "ForeignKey.skew must be a number from 0, an even share, up; "
                f"got {given!r}"
            )
        object.__setattr__(self, "skew", float(given))
        if self.skew and ref == "self":
            raise SpecError(
                f"ForeignKey {self.name!r} has a skew on a key into the spec's own "
                "rows, which is drawn evenly. For a tree whose parents have "
                "several children each, declare a Hierarchy and its branching."
            )

    def __repr__(self) -> str:
        given = ["columns", "references", "ref_columns", "name"]
        if self.every_parent:
            given.append("every_parent")
        if self.skew:
            given.append("skew")
        return f"ForeignKey({', '.join(f'{n}={getattr(self, n)!r}' for n in given)})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ForeignKey):
            return False
        return (
            self.name == other.name
            and self.columns == other.columns
            and self.ref_columns == other.ref_columns
            and self.references == other.references
            and self.every_parent == other.every_parent
            and self.skew == other.skew
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.name,
                self.columns,
                self.ref_columns,
                self.references,
                self.every_parent,
                self.skew,
            )
        )


def bound_to(fk: ForeignKey, target: TableSpec) -> ForeignKey:
    """`fk` with its target resolved: what a registry does for a key that
    names its parent."""
    bound = dataclasses.replace(fk)
    object.__setattr__(bound, "target", target)
    return bound


def default_polymorphic_name(column: str, on: str) -> str:
    return f"pk_{column}__{on}"


@dataclass(eq=False, frozen=True, slots=True)
class PolymorphicKey:
    """Declares a column whose values are keys of one of several tables, the
    table named by another column of the row: an `item_id` that is a
    document's id where `item_kind` is `"document"`, and an image's where it
    is `"image"`. *Added in 2.3.*

    Declared in `__foreign_keys__` beside the `ForeignKey`s, and held on the
    spec as `polymorphic_keys`.

    Parameters
    ----------
    column : str
        The local column holding the keys.
    on : str
        The column naming each row's branch. Its values are a finite set --
        `choices`, an `Enum`, a `Boolean` -- and each has an entry in
        `targets`.
    targets : Mapping[value, target | None]
        For each value of `on`, the column the row's key is one of:
        `(Spec, "column")`, with the spec given as a `FrameSpec`, a
        `TableSpec` or its name, or a spec alone for a column of the same
        name. `None` for a branch whose table is not modelled: its rows'
        keys are not checked.
    name : str | None, optional
        A human-readable identifier. Defaults to one derived from `column`
        and `on`.

    Notes
    -----
    Each branch is checked as a `ForeignKey` over the rows of its value,
    with a `foreign_key` finding of its own; a row whose `column` or `on`
    is null is exempt.

    Generation draws each row's key from the table its `on` value names,
    when `references=` gives it; a `None` branch, or a table not given,
    keeps the column's own draw. A unique `column` writes `on` too, in
    exact shares of its weights, and needs the tables' keys disjoint; with
    `(on, column)` in `unique_together` instead, each branch's keys are
    distinct and the tables may share keys. On
    a hierarchy's child column, keyed by the hierarchy's `kind`, it
    supplies the hierarchy's references.

    Examples
    --------
    >>> class Document(FrameSpec):
    ...     doc_id = ColSpec(pl.String, unique=True)
    >>> class Image(FrameSpec):
    ...     image_id = ColSpec(pl.String, unique=True)
    >>> class Attachment(FrameSpec):
    ...     item_kind = ColSpec(pl.Enum(["document", "image", "link"]))
    ...     item_id = ColSpec(pl.String)
    ...     __foreign_keys__ = [
    ...         PolymorphicKey("item_id", on="item_kind", targets={
    ...             "document": (Document, "doc_id"),
    ...             "image": (Image, "image_id"),
    ...             "link": None,
    ...         }),
    ...     ]
    """

    column: str
    _: KW_ONLY
    on: str
    # Each value of `on` and its branch, normalised to a one-column
    # `ForeignKey` -- or None, unconstrained.
    targets: Mapping[Any, ForeignKey | None]
    name: str = FILLED_IN

    if TYPE_CHECKING:

        def __init__(
            self,
            column: str,
            *,
            on: str,
            targets: Mapping[Any, Any],
            name: str | None = None,
        ) -> None: ...

    def __post_init__(self) -> None:
        from polspec._frozen import FrozenDict

        for label, value in (("column", self.column), ("on", self.on)):
            if not isinstance(value, str) or not value:
                raise SpecError(
                    f"PolymorphicKey.{label} must be a column name, got {value!r}"
                )
        if self.column == self.on:
            raise SpecError(
                f"PolymorphicKey on {self.column!r} names its branch by the "
                "same column: on= is another column of the row."
            )
        name: Any = self.name
        if name is None:
            name = default_polymorphic_name(self.column, self.on)
        elif not isinstance(name, str) or not name:
            raise SpecError(f"PolymorphicKey.name must be a string, got {name!r}")
        object.__setattr__(self, "name", name)
        given: Any = self.targets
        if not isinstance(given, Mapping) or not given:
            raise SpecError(
                "PolymorphicKey.targets must map each value of "
                f"{self.on!r} to a target or None, got {given!r}"
            )
        branches: dict[Any, ForeignKey | None] = {}
        for value, target in given.items():
            branches[value] = self._branch(value, target, name)
        object.__setattr__(self, "targets", FrozenDict(branches))

    def _branch(self, value: Any, target: Any, name: str) -> ForeignKey | None:
        if target is None or isinstance(target, ForeignKey):
            if isinstance(target, ForeignKey) and target.columns != (self.column,):
                raise SpecError(
                    f"PolymorphicKey {name!r}: the branch {value!r} keys "
                    f"{list(target.columns)}, not {self.column!r}"
                )
            return target
        if isinstance(target, tuple):
            if len(target) != 2 or not isinstance(target[1], str):
                raise SpecError(
                    f"PolymorphicKey {name!r}: the branch {value!r} is "
                    f"{target!r}; a target is (spec, 'column'), a spec, or None"
                )
            references, ref_column = target
        else:
            references, ref_column = target, self.column
        if references == "self":
            raise SpecError(
                f"PolymorphicKey {name!r}: the branch {value!r} points at this "
                "spec's own rows, which a polymorphic key does not."
            )
        return ForeignKey(
            self.column,
            references=references,
            ref_columns=ref_column,
            name=f"{name}:{value}",
        )

    @property
    def branches(self) -> dict[Any, ForeignKey]:
        """Each value of `on` with a target, and its branch as a one-column
        `ForeignKey` over the rows of that value."""
        return {v: fk for v, fk in self.targets.items() if fk is not None}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PolymorphicKey):
            return False
        return (
            self.name == other.name
            and self.column == other.column
            and self.on == other.on
            and list(self.targets.items()) == list(other.targets.items())
        )

    def __hash__(self) -> int:
        return hash((self.name, self.column, self.on, tuple(self.targets)))

    def __repr__(self) -> str:
        targets = ", ".join(
            f"{v!r}: {None if fk is None else (fk.references, fk.ref_columns[0])!r}"
            for v, fk in self.targets.items()
        )
        return (
            f"PolymorphicKey({self.column!r}, on={self.on!r}, "
            f"targets={{{targets}}}, name={self.name!r})"
        )


def bound_branches(
    key: PolymorphicKey, targets: Mapping[str, TableSpec]
) -> PolymorphicKey:
    """`key` with each branch's target resolved from `targets`, by name:
    what a registry does for keys that name their parents."""
    bound = dataclasses.replace(key)
    branches = {
        value: (
            fk
            if fk is None or fk.references not in targets
            else bound_to(fk, targets[fk.references])
        )
        for value, fk in key.targets.items()
    }
    from polspec._frozen import FrozenDict

    object.__setattr__(bound, "targets", FrozenDict(branches))
    return bound


def key_branches(spec: TableSpec) -> list[ForeignKey]:
    """Every one-target key `spec` declares: its foreign keys, then each
    polymorphic key's branches -- what points at another table."""
    return [
        *spec.foreign_keys,
        *(fk for key in spec.polymorphic_keys for fk in key.branches.values()),
    ]
