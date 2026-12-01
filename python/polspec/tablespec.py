"""`TableSpec` -- a spec as a value.

A `FrameSpec` class body is the convenient way to *write* a spec. This is the
thing it builds: an immutable record of the columns, checks, composite keys
and foreign keys, with the declaration-time validation that keeps them
consistent, and pure operations that derive one spec from another.

Every verb the library offers -- generate, validate, serialize, render --
takes a `TableSpec`. `FrameSpec` classmethods forward to them with `cls.spec`.

Internal: not part of the public API.
"""

from __future__ import annotations

import dataclasses
import difflib
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, MISSING, dataclass, field, fields
from typing import TYPE_CHECKING, Any, Literal

import polars as pl

from polspec._frozen import FrozenDict
from polspec.bound import Bound, coerce_bound
from polspec.checks import Check
from polspec.domain import Domain
from polspec.dtypes import map_parts
from polspec.errors import SpecError
from polspec.expr import root_names
from polspec.foreign_key import (
    ForeignKey,
    PolymorphicKey,
    default_fk_name,
    default_polymorphic_name,
)
from polspec.hierarchy import Hierarchy
from polspec.pass_order import ordered_passes, passes_of, ranks_branches
from polspec.spec import ColSpec, check_description, column_kind, is_dtype

if TYPE_CHECKING:
    from polspec.catspec import CatSpec
    from polspec.joining import JoinHow


class ColumnNames:
    """A spec's column names as attributes, read-only: `Orders.names.total`
    is the name the data uses for the column declared as `total`."""

    __slots__ = ("_names",)

    _names: FrozenDict[str, str]

    def __init__(self, names: Mapping[str, str]) -> None:
        object.__setattr__(self, "_names", FrozenDict(names))

    def __getattr__(self, item: str) -> str:
        try:
            return self._names[item]
        except KeyError:
            pass
        close = difflib.get_close_matches(item, list(self._names), n=1)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        raise AttributeError(f"No column {item!r}{hint}") from None

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ColumnNames is read-only")

    def __dir__(self) -> list[str]:
        return list(self._names)

    def __iter__(self) -> Iterator[str]:
        """Each column's name once, in the spec's order."""
        return iter(dict.fromkeys(self._names.values()))

    def __repr__(self) -> str:
        return f"ColumnNames({list(self)!r})"

    def __reduce__(self) -> tuple[type[ColumnNames], tuple[dict[str, str]]]:
        return type(self), (dict(self._names),)


def _parse_rows(rows: Any) -> Bound[int] | None:
    """`TableSpec.rows` as a `Bound`: whole, non-negative ends, at least one
    of them saying something."""
    if rows is None:
        return None
    if not isinstance(rows, (Bound, tuple, list)) or (
        not isinstance(rows, Bound) and len(rows) != 2
    ):
        raise SpecError(f"TableSpec.rows must be a (min, max) pair, got {rows!r}")
    bound = coerce_bound(rows)
    assert bound is not None  # noqa: S101 - None returned above
    for end in (bound.min, bound.max):
        if end is None:
            continue
        if not isinstance(end, int) or isinstance(end, bool) or end < 0:
            raise SpecError(
                f"TableSpec.rows ends must be non-negative integers, got {rows!r}"
            )
    if bound.is_open_both:
        raise SpecError(
            "TableSpec.rows needs at least one end; leave it out for any number of rows"
        )
    return bound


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


def parse_unique_together(val: Any) -> tuple[tuple[str, ...], ...]:
    """Normalises the loose forms `__unique_together__` accepts.

    A single group may be written as a list of names; several groups as a list
    of lists; a lone string means a one-column group.
    """
    out: list[tuple[str, ...]] = []

    def add(group: tuple[str, ...]) -> None:
        if group and group not in out:
            out.append(group)

    if val is None:
        return ()
    if isinstance(val, str):
        add((val,))
    elif isinstance(val, Sequence):
        if not val:
            return ()
        if all(isinstance(x, str) for x in val):
            add(tuple(val))
        else:
            for item in val:
                if isinstance(item, str):
                    add((item,))
                elif isinstance(item, Sequence):
                    add(tuple(str(x) for x in item))
                else:
                    raise SpecError(
                        "Elements of unique_together must be strings or sequences "
                        f"of strings, got {type(item).__name__}"
                    )
    else:
        raise SpecError(
            "unique_together must be a sequence of column names or sequence of "
            f"sequences, got {type(val).__name__}"
        )
    return tuple(out)


def _dedupe[T](items: Sequence[T], kind: type[T], label: str) -> tuple[T, ...]:
    out: list[T] = []
    for item in items:
        if not isinstance(item, kind):
            raise SpecError(
                f"Items in {label} must be {kind.__name__} instances, got "
                f"{type(item).__name__}"
            )
        if item not in out:
            out.append(item)
    return tuple(out)


def _fk_kind_bucket(kind: str) -> str:
    # String/Enum/Categorical columns are all textual domains that can
    # reasonably reference one another (a plain String key pointing at an
    # Enum primary key), so they share one bucket.
    return "string" if kind in ("string", "enum", "categorical") else kind


# Methods 2.0 renamed, each old name answered with the new.
RENAMED = {"tag": "tagged"}


# The public functions that take a spec: what a `TableSpec` is asked
# for as a method, and answered with the function to call. A test holds it
# to `polspec`'s own functions.
SPEC_VERBS = frozenset(
    {
        "assert_valid",
        "diff",
        "drift",
        "estimated_size",
        "generate",
        "generate_batches",
        "inspect",
        "read",
        "scan",
        "sink_csv",
        "sink_ipc",
        "sink_ndjson",
        "sink_parquet",
        "strategy",
        "to_dict",
        "to_markdown",
        "to_mermaid",
        "to_python",
        "to_yaml",
        "validate",
    }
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


@dataclass(frozen=True, slots=True)
class TableSpec:
    """The columns and constraints of one table, as an immutable value.

    Parameters
    ----------
    name : str
        What the table is called: the class name for a `FrameSpec`, the
        `name:` key for a file. Foreign keys refer to a spec by this name.
    columns : Mapping[str, ColSpec | DataType]
        Column name to declaration, in the order columns should appear. A
        bare dtype is a column of it: `{"id": pl.Int64}` is
        `{"id": ColSpec(pl.Int64)}`.
    description : str | None
        What the table holds, for a reader: `to_markdown` shows it, and
        neither generation nor validation reads it.
    rows : Bound[int] | tuple[int | None, int | None] | None
        How many rows the table may hold, either end open: `(1, None)` for a
        table that must not be empty. `validate()` reports a `row_count`
        finding outside it. `generate()` makes the rows it is asked for, so a
        smaller frame than `rows` allows is validated with `rows=False`.
    checks : Sequence[Check]
        Multi-column invariants; see `FrameSpec.__checks__`.
    unique_together : Sequence[Sequence[str]]
        Composite unique keys. A single group may be given as a flat list.
    foreign_keys : Sequence[ForeignKey | PolymorphicKey]
        Referential-integrity constraints. A `PolymorphicKey` given here is
        held in `polymorphic_keys`.
    polymorphic_keys : Sequence[PolymorphicKey]
        Columns whose keys are another table's, the table named by another
        column of the row. *Added in 2.3.*
    hierarchy : Hierarchy | None
        Declares two columns as a parent/child edge list; see `Hierarchy`.
    order_by : Sequence[str]
        Columns the rows come sorted by, the first the major key, as
        `DataFrame.sort(by)` takes them: `["ts"]` for one order across the
        frame, `["user_id", "ts"]` for an order within each user. Nulls come
        last. `generate()` sorts its rows so, and `validate()` checks them.
    descending : bool | Sequence[bool]
        Whether each `order_by` column runs high to low: one bool for all of
        them, or one per column.
    order : {"sorted", "drawn"}
        How `generate()` gives the rows their order. `"sorted"`, the
        default, sorts the finished frame. `"drawn"` draws the first
        `order_by` column already in order, each row's value from its
        position, so the streaming verbs can produce the frame batch by
        batch. Only for a column of numbers, dates, times or a finite set
        of values that no pass writes; with more than one `order_by`
        column, the first must be unique. *Added in 2.2.*

    Notes
    -----
    Everything a `FrameSpec` class body validates at declaration is validated
    here, so a `TableSpec` that constructs is one that can be used.

    Examples
    --------
    >>> spec = TableSpec("Orders", {
    ...     "id": ColSpec(pl.Int64, unique=True),
    ...     "total": ColSpec(pl.Float64, bounds=(0, 100)),
    ... })
    >>> spec
    TableSpec('Orders', {
        'id': ColSpec(Int64, unique=True),
        'total': ColSpec(Float64, bounds=(0, 100)),
    })
    >>> spec.select("total").schema()
    Schema({'total': Float64})
    >>> spec.names.total
    'total'
    """

    name: str
    columns: Mapping[str, ColSpec] = field(default_factory=dict)
    # Everything after this is keyword-only: a positional call would freeze
    # the order of the fields, and say nothing about what each argument is.
    _: KW_ONLY
    description: str | None = None
    rows: Bound[int] | None = None
    checks: Sequence[Check] = ()
    unique_together: Sequence[Sequence[str]] = ()
    foreign_keys: Sequence[ForeignKey] = ()
    hierarchy: Hierarchy | None = None
    polymorphic_keys: Sequence[PolymorphicKey] = ()
    # What an instance holds, normalised; what the constructor accepts is
    # spelled out in the `__init__` below, which exists only for type
    # checkers.
    order_by: tuple[str, ...] = ()
    descending: tuple[bool, ...] = ()
    order: Literal["sorted", "drawn"] = "sorted"

    if TYPE_CHECKING:

        def __init__(
            self,
            name: str,
            columns: Mapping[str, ColSpec | pl.DataType | type[pl.DataType]] = (
                FrozenDict()
            ),
            *,
            description: str | None = None,
            rows: Bound[int] | tuple[int | None, int | None] | None = None,
            checks: Sequence[Check] = (),
            unique_together: Sequence[Sequence[str]] = (),
            foreign_keys: Sequence[ForeignKey | PolymorphicKey] = (),
            hierarchy: Hierarchy | None = None,
            polymorphic_keys: Sequence[PolymorphicKey] = (),
            order_by: str | Sequence[str] = (),
            descending: bool | Sequence[bool] = False,
            order: Literal["sorted", "drawn"] = "sorted",
        ) -> None: ...

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise SpecError(
                f"TableSpec.name must be a non-empty string, got {self.name!r}"
            )
        check_description(self.description, "TableSpec")
        object.__setattr__(self, "rows", _parse_rows(self.rows))
        if not isinstance(self.columns, Mapping):
            raise SpecError(
                "TableSpec.columns must be a mapping of column name to ColSpec, "
                f"got {type(self.columns).__name__}"
            )
        columns: dict[str, ColSpec] = {}
        for raw_key, raw_value in self.columns.items():
            key = str(raw_key)
            value = ColSpec(raw_value) if is_dtype(raw_value) else raw_value
            if not isinstance(value, ColSpec):
                raise SpecError(
                    f"columns[{key!r}] must be a ColSpec or a dtype, got "
                    f"{type(value).__name__}"
                )
            if "\x00" in key:
                # Arrow's C interface, which carries every generated frame,
                # holds a field name as a C string; a NUL would end it.
                raise SpecError(
                    f"Column name {key!r} contains a NUL character, which no "
                    "generated frame can carry."
                )
            if value.col_name is not None and value.col_name != key:
                raise SpecError(
                    f"columns[{key!r}] declares col_name={value.col_name!r}, which "
                    "conflicts with its key. The key already is the column name."
                )
            columns[key] = value
        object.__setattr__(self, "columns", FrozenDict(columns))
        object.__setattr__(self, "checks", _dedupe(tuple(self.checks), Check, "checks"))
        object.__setattr__(
            self, "unique_together", parse_unique_together(self.unique_together)
        )
        # A polymorphic key is declared beside the foreign keys, and held
        # apart from them: every reader of `foreign_keys` meets one kind.
        declared = tuple(self.foreign_keys)
        polymorphic = (
            *self.polymorphic_keys,
            *(k for k in declared if isinstance(k, PolymorphicKey)),
        )
        object.__setattr__(
            self,
            "foreign_keys",
            _dedupe(
                tuple(k for k in declared if not isinstance(k, PolymorphicKey)),
                ForeignKey,
                "foreign_keys",
            ),
        )
        object.__setattr__(
            self,
            "polymorphic_keys",
            _dedupe(polymorphic, PolymorphicKey, "polymorphic_keys"),
        )
        order_by, descending = parse_order(self.order_by, self.descending)
        object.__setattr__(self, "order_by", order_by)
        object.__setattr__(self, "descending", descending)

        self._validate_seed_names()
        self._validate_rules()
        self._validate_derived()
        self._validate_validators()
        self._validate_unique_together()
        self._validate_checks()
        self._validate_foreign_keys()
        self._validate_polymorphic_keys()
        self._validate_hierarchy()
        self._validate_order()
        self._validate_pass_order()

    # ------------------------------------------------------------------
    # Declaration-time validation

    def _validate_seed_names(self) -> None:
        """Two columns seeded alike draw identical values -- a surprise, not
        a feature (a rule is how one column copies another) -- so the name
        each column is seeded from must be its own.
        """
        seeded_as: dict[str, str] = {}
        for col_name, spec in self.columns.items():
            key = spec.seed_name if spec.seed_name is not None else col_name
            if (other := seeded_as.get(key)) is not None:
                raise SpecError(
                    f"Columns {other!r} and {col_name!r} would both be seeded as "
                    f"{key!r} and draw identical values. Give one a different "
                    "seed_name."
                )
            seeded_as[key] = col_name

    # ------------------------------------------------------------------

    def _validate_rules(self) -> None:
        for col_name, spec in self.columns.items():
            for rule in spec.rules:
                for ref_col in sorted(root_names(rule.when)):
                    if ref_col not in self.columns:
                        raise SpecError(
                            f"ColRule on column {col_name!r} references unknown "
                            f"column {ref_col!r}"
                        )

    def _validate_derived(self) -> None:
        """A derived column reads columns the spec declares, other than
        itself; is nullable when one of them is, since its value is null
        where theirs is; and is written by its expression alone -- not by a
        foreign key, a composite key's repair or a hierarchy."""
        keyed = {c for fk in self.foreign_keys for c in fk.columns}
        grouped = {c for group in self.unique_together for c in group}
        tree = set(self.hierarchy.columns) if self.hierarchy is not None else set()
        for col_name, spec in self.columns.items():
            if spec.derive is None:
                continue
            reads = root_names(spec.derive)
            if col_name in reads:
                raise SpecError(
                    f"Column {col_name!r} is derived from itself: "
                    f"derive={spec.derive!r}"
                )
            for ref_col in sorted(reads):
                if ref_col not in self.columns:
                    raise SpecError(
                        f"Column {col_name!r} is derived from unknown column "
                        f"{ref_col!r}: derive={spec.derive!r}"
                    )
            nullable_inputs = sorted(r for r in reads if self.columns[r].nullable)
            if nullable_inputs and not spec.nullable:
                raise SpecError(
                    f"Column {col_name!r} is derived from nullable "
                    f"{nullable_inputs}, so it is null where they are: declare "
                    "it nullable=True"
                )
            for writers, what in (
                (keyed, "a foreign key's column"),
                (grouped, "part of a composite unique key"),
                (tree, "a column of the hierarchy"),
            ):
                if col_name in writers:
                    raise SpecError(
                        f"Column {col_name!r} is derived and {what}, which would "
                        "write it too. A derived column's values are its "
                        "expression's alone."
                    )

    def _validate_validators(self) -> None:
        for col_name, spec in self.columns.items():
            for validator in spec.validators:
                other_cols = set(validator.expr.meta.root_names()) - {col_name}
                if other_cols:
                    raise SpecError(
                        f"ColSpec.validators on column {col_name!r} references "
                        f"other column(s) {sorted(other_cols)}: {validator.expr!r}. "
                        "A ColSpec validator may only reference its own column -- "
                        "use FrameSpec.__checks__ for cross-column invariants."
                    )

    def _validate_unique_together(self) -> None:
        for group in self.unique_together:
            for col_name in group:
                if col_name not in self.columns:
                    raise SpecError(
                        f"Composite unique key {group} references unknown column "
                        f"{col_name!r}"
                    )
                # The repair that separates repeated combinations resamples
                # these columns, which would overwrite whatever a rule put
                # there; running it the other way round would let the rule
                # reintroduce the repeats. Neither order works.
                if self.columns[col_name].rules:
                    raise SpecError(
                        f"Column {col_name!r} carries rules and is part of the "
                        f"composite unique key {list(group)}. A rule assigns "
                        "values from a fixed set, which is how two rows end up "
                        "sharing a combination; keep the rules, or the "
                        "composite key, but not both on this column."
                    )
                # As `unique=True` refuses it: no NaN equals another, so a
                # combination holding one is neither distinct nor repeated
                # -- and the repair, hashing NaN as one value, drew them all
                # away.
                if self.columns[col_name].nan_probability:
                    raise SpecError(
                        f"Column {col_name!r} declares nan_probability and is "
                        f"part of the composite unique key {list(group)}: no "
                        "NaN equals another, so a key has nothing to say about "
                        "one. Drop one or the other on this column."
                    )

    def _validate_order(self) -> None:
        self._validate_order_columns()
        if self.order not in ("sorted", "drawn"):
            raise SpecError(f"order must be 'sorted' or 'drawn', got {self.order!r}")
        if self.order == "drawn":
            self._validate_drawn_order()

    def _validate_drawn_order(self) -> None:
        if not self.order_by:
            raise SpecError(
                "order='drawn' draws the first order_by column in order, and "
                "order_by is empty"
            )
        reason = why_order_not_drawn(self)
        if reason is not None:
            raise SpecError(
                f"order='drawn' cannot draw {self.order_by[0]!r} in order: "
                f"{reason}. Declare order='sorted', the default, to sort the "
                "rows instead."
            )

    def _validate_order_columns(self) -> None:
        seen: set[str] = set()
        for col_name in self.order_by:
            if col_name not in self.columns:
                raise SpecError(
                    f"order_by {list(self.order_by)} references unknown column "
                    f"{col_name!r}"
                )
            if col_name in seen:
                raise SpecError(
                    f"order_by {list(self.order_by)} names {col_name!r} twice"
                )
            seen.add(col_name)
            dtype = self.columns[col_name].dtype
            # Polars sorts nested values too, but by rules a spec should not
            # promise and a reader would have to look up.
            if dtype.is_nested() or map_parts(dtype) is not None:
                raise SpecError(
                    f"order_by names {col_name!r}, a {dtype} column: order by "
                    "a column of single values"
                )

    def _validate_checks(self) -> None:
        seen: dict[str, Check] = {}
        for check in self.checks:
            # A regex selector or `pl.all()` names no column here, and passes;
            # a column the spec does not declare is a claim about nothing it
            # can generate, and a column validation will not find.
            unknown = sorted(set(check.expr.meta.root_names()) - set(self.columns))
            if unknown:
                raise SpecError(
                    f"Check {check.name!r} on {self.name} references unknown "
                    f"column(s) {unknown}. A check may only name columns the "
                    "spec declares."
                )
            prior = seen.get(check.name)
            if prior is not None:
                raise SpecError(
                    f"Duplicate Check name {check.name!r} on {self.name}: "
                    f"{prior.expr!r} vs {check.expr!r}. Give each Check a "
                    "distinct name, or reuse the exact same Check instance/"
                    "definition to inherit it unchanged."
                )
            seen[check.name] = check

    def _validate_foreign_keys(self) -> None:
        seen: dict[str, ForeignKey] = {}
        for fk in self.foreign_keys:
            prior = seen.get(fk.name)
            if prior is not None and prior != fk:
                raise SpecError(
                    f"Duplicate ForeignKey name {fk.name!r} on {self.name} "
                    "points at two different targets/columns. Give each "
                    "ForeignKey a distinct name."
                )
            seen[fk.name] = fk
            self._validate_key(fk)

    def _validate_key(self, fk: ForeignKey) -> None:
        """One key's columns and its target's, when the target is known:
        a `ForeignKey`, or a branch of a `PolymorphicKey`."""
        for col in fk.columns:
            if col not in self.columns:
                raise SpecError(
                    f"ForeignKey {fk.name!r} on {self.name!r} references "
                    f"unknown local column {col!r}"
                )

        target = self._resolve_target(fk)
        if target is None:
            # A name with no spec behind it yet (a key read from a file).
            # The registry resolves and checks it later.
            return
        target_name = "self" if fk.references == "self" else target.name
        for ref_col in fk.ref_columns:
            if ref_col not in target.columns:
                raise SpecError(
                    f"ForeignKey {fk.name!r} on {self.name!r} references "
                    f"unknown column {ref_col!r} on {target_name!r}"
                )
        for col, ref_col in zip(fk.columns, fk.ref_columns, strict=True):
            local_kind = _fk_kind_bucket(column_kind(self.columns[col].dtype))
            ref_kind = _fk_kind_bucket(column_kind(target.columns[ref_col].dtype))
            if local_kind != ref_kind:
                raise SpecError(
                    f"ForeignKey {fk.name!r} on {self.name!r}: column "
                    f"{col!r} ({self.columns[col].dtype}) is not "
                    f"dtype-compatible with referenced column {ref_col!r} "
                    f"({target.columns[ref_col].dtype}) on {target_name!r}"
                )
            local_domain = Domain.of(self.columns[col])
            conflict = local_domain.rejects(Domain.of(target.columns[ref_col]))
            if conflict is not None:
                raise SpecError(
                    f"ForeignKey {fk.name!r} on {self.name!r}: column "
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
            if parent_nan and not self.columns[col].nan_probability:
                raise SpecError(
                    f"ForeignKey {fk.name!r} on {self.name!r}: column "
                    f"{col!r} declares no NaN, but the key fills it from "
                    f"{ref_col!r} on {target_name!r}, which declares "
                    f"nan_probability={parent_nan}. Declare nan_probability "
                    "on this column too, or drop the parent's."
                )

    def _validate_polymorphic_keys(self) -> None:
        """Each `PolymorphicKey`: its columns are the spec's, `on` holds a
        finite set of values each with an entry and none without one, each
        branch is a key `_validate_key` accepts, and nothing else writes
        the key's column -- but the hierarchy, whose child column a key
        keyed by its kind supplies (`_tree_key_problem`). A key drawing its
        branches distinct (`ranks_branches`) writes `on` too, in exact
        shares, so nothing else may write that."""
        taken = {fk.name for fk in self.foreign_keys}
        written = {c for fk in self.foreign_keys for c in fk.columns}
        h = self.hierarchy
        if h is not None:
            written |= set(h.columns)
        for key in self.polymorphic_keys:
            label = f"PolymorphicKey {key.name!r} on {self.name}"
            if key.name in taken:
                raise SpecError(f"{label} has the name of another key on it.")
            taken.add(key.name)
            for column in (key.column, key.on):
                if column not in self.columns:
                    raise SpecError(f"{label} references unknown column {column!r}")
            values = Domain.of(self.columns[key.on]).values
            if values is None and self.columns[key.on].dtype == pl.Boolean:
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
            column = self.columns[key.column]
            in_tree = h is not None and key.column == h.child
            problem = None
            if in_tree:
                problem = self._tree_key_problem(key, h)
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
            if ranks_branches(self, key) and not in_tree:
                on = self.columns[key.on]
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
                self._validate_key(fk)

    def _tree_key_problem(self, key: PolymorphicKey, h: Hierarchy) -> str | None:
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
        for fk in self.foreign_keys:
            if key.column in fk.columns:
                return f"ForeignKey {fk.name!r} keys it already"
        internal = key.targets.get(h.internal)
        for fk in self.foreign_keys:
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

    def _validate_hierarchy(self) -> None:
        """Rejects a hierarchy that cannot be built over these columns.

        The pass overwrites both columns outright, so anything else that also
        writes one of them has no order that leaves both satisfied -- the same
        reason a composite key refuses to share a column with a rule.
        """
        h = self.hierarchy
        if h is None:
            return
        if not isinstance(h, Hierarchy):
            raise SpecError(
                f"TableSpec.hierarchy must be a Hierarchy, got {type(h).__name__}"
            )
        named = (("child", h.child), ("parent", h.parent), ("kind", h.kind))
        for label, name in named:
            if name is not None and name not in self.columns:
                raise SpecError(
                    f"Hierarchy.{label} references unknown column {name!r} on "
                    f"{self.name}"
                )
        child_kind = _fk_kind_bucket(column_kind(self.columns[h.child].dtype))
        parent_kind = _fk_kind_bucket(column_kind(self.columns[h.parent].dtype))
        if child_kind != parent_kind:
            raise SpecError(
                f"Hierarchy on {self.name!r}: {h.child!r} "
                f"({self.columns[h.child].dtype}) and {h.parent!r} "
                f"({self.columns[h.parent].dtype}) hold the same references and "
                "must be dtype-compatible."
            )
        for name in h.columns:
            if self.columns[name].rules:
                raise SpecError(
                    f"Column {name!r} carries rules and is part of the hierarchy "
                    f"on {self.name}. The hierarchy pass rewrites both its "
                    "columns from one pool of references, so a rule assigning "
                    "values from a fixed set would break the links it just "
                    "made. Keep the rules, or the hierarchy, but not both."
                )
        self._validate_hierarchy_keys(h)
        if self.columns[h.parent].unique:
            raise SpecError(
                f"Hierarchy.parent {h.parent!r} on {self.name} is declared "
                "unique=True, but a reference with more than one child appears "
                "in the parent column once per child. Declare unique=True on "
                f"the child column ({h.child!r}) instead, where it is true."
            )
        if h.kind is not None:
            self._validate_hierarchy_kind(h)

    def _validate_hierarchy_keys(self, h: Hierarchy) -> None:
        """A foreign key on a link column supplies the hierarchy's references
        (2.3): one column, into another table, one key a column -- and one
        on each pointing at the same column, since a node with children is
        in both. Nothing else may key a column the hierarchy writes."""
        keyed: dict[str, ForeignKey] = {}
        for fk in self.foreign_keys:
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
                    f"ForeignKey {fk.name!r} on {self.name} keys hierarchy "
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
                f"The hierarchy on {self.name} is keyed to two tables: "
                f"{h.child!r} to {child.references}.{child.ref_columns[0]} "
                f"and {h.parent!r} to {parent.references}."
                f"{parent.ref_columns[0]}. A node with children is in both "
                "columns, so its reference must satisfy both keys: point "
                "them at the same column, or key the parent alone."
            )

    def _validate_hierarchy_kind(self, h: Hierarchy) -> None:
        """The kind column holds a finite set of values, `internal` among
        them, and repeats: the hierarchy writes each child's kind from it."""
        spec = self.columns[str(h.kind)]
        values = Domain.of(spec).values
        if values is None:
            raise SpecError(
                f"Hierarchy.kind {h.kind!r} on {self.name} has no finite set of "
                "values to write: declare its choices, or an Enum dtype."
            )
        if h.internal not in values:
            raise SpecError(
                f"Hierarchy.internal {h.internal!r} is not one of kind column "
                f"{h.kind!r}'s values on {self.name}: {list(values)}"
            )
        if spec.unique:
            raise SpecError(
                f"Hierarchy.kind {h.kind!r} on {self.name} is declared "
                "unique=True, but every child with children takes the same "
                f"kind, {h.internal!r}."
            )

    def _validate_pass_order(self) -> None:
        """Rejects rules and keys whose passes cannot be run in any order.

        Generation applies each pass to the frame the ones before it
        produced, so a pass reading a column another rewrites has to run
        after it. Two that each read what the other writes have no such
        order, and whichever ran second would leave the first one's rows
        failing their own validation.
        """
        ordered_passes(self)

    @property
    def declared_keys(self) -> tuple[ForeignKey | PolymorphicKey, ...]:
        """Every key as `__foreign_keys__` declares them: the foreign keys,
        then the polymorphic keys. *Added in 2.3.*"""
        return (*self.foreign_keys, *self.polymorphic_keys)

    def _resolve_target(self, fk: ForeignKey) -> TableSpec | None:
        """The spec a foreign key points at.

        This spec for `"self"`, the bound target when the key was declared
        against a spec object, `None` for a bare name nothing has resolved.
        """
        if fk.references == "self":
            return self
        return fk.target

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def __getitem__(self, name: str) -> ColSpec:
        try:
            return self.columns[name]
        except KeyError:
            raise KeyError(f"{self.name} has no column {name!r}") from None

    def __getattr__(self, name: str) -> Any:
        # Reached only when ordinary lookup fails. A spec is a value, and
        # every verb is a function over it, so the declarations import no
        # verb; `profile(df).validate(df)` is told which function to call
        # rather than only that there is no such attribute.
        if name in RENAMED:
            raise AttributeError(
                f"TableSpec.{name} is TableSpec.{RENAMED[name]} since 2.0."
            )
        if name in SPEC_VERBS:
            raise AttributeError(
                f"TableSpec has no method {name!r}: a spec is a value, and "
                f"every verb is a function over it. Call "
                f"polspec.{name}(spec, ...), or FrameSpec.from_spec(spec) for "
                "a class with the methods."
            )
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __contains__(self, name: object) -> bool:
        return name in self.columns

    def __iter__(self) -> Iterator[str]:
        return iter(self.columns)

    def __len__(self) -> int:
        return len(self.columns)

    def __eq__(self, other: object) -> bool:
        """Equal when every part is -- the columns *in order*.

        `columns` is a mapping, and two mappings holding the same items in
        a different order compare equal; but a spec's order is part of what
        it declares -- `schema()`, a generated frame and `validate()`'s
        output all follow it -- so two specs whose schemas differ are not
        equal.
        """
        if not isinstance(other, TableSpec):
            return NotImplemented
        return (
            self.name == other.name
            and self.description == other.description
            and self.rows == other.rows
            and list(self.columns.items()) == list(other.columns.items())
            and self.checks == other.checks
            and self.unique_together == other.unique_together
            and self.foreign_keys == other.foreign_keys
            and self.polymorphic_keys == other.polymorphic_keys
            and self.hierarchy == other.hierarchy
            and self.order_by == other.order_by
            and self.descending == other.descending
            and self.order == other.order
        )

    def __hash__(self) -> int:
        """A hash over the spec's shape, so a spec can be a dict key.

        `references={Orders.spec: df}` is one of the three forms `generate`
        and `validate` document, and the dataclass's generated `__hash__`
        cannot serve it: `columns` is a mapping, and a `ColSpec` carrying
        `distribution_params` holds a dict of its own.

        So this hashes the parts that are cheap and certainly hashable -- the
        name, the column names in order, the composite keys -- and leaves the
        column declarations to `__eq__`, which still compares them in full.
        Two equal specs agree on all three, which is all a hash must promise.
        """
        return hash((self.name, tuple(self.columns), self.unique_together))

    def __repr__(self) -> str:
        """The spec as declared: its columns one to a line, then each table
        claim that differs from its default."""
        columns = "".join(
            f"\n    {name!r}: {column!r}," for name, column in self.columns.items()
        )
        parts = [repr(self.name), "{" + columns + ("\n}" if columns else "}")]
        for f in fields(self):
            if f.name in ("name", "columns"):
                continue
            value = getattr(self, f.name)
            default = (
                f.default_factory() if f.default_factory is not MISSING else f.default
            )
            if value == default or (f.name == "descending" and not any(value)):
                continue
            shown = (value.min, value.max) if isinstance(value, Bound) else value
            parts.append(f"{f.name}={shown!r}")
        return f"TableSpec({', '.join(parts)})"

    @classmethod
    def from_schema(cls, schema: Any, *, name: str = "Schema") -> TableSpec:
        """A spec of `schema`'s columns, each declaring nothing but its dtype.

        `schema` is a `pl.Schema`, a mapping of column name to dtype, or
        anything with an Arrow schema (`__arrow_c_schema__`): a `pyarrow`
        schema, another spec. Each column is `ColSpec(dtype)` -- not
        nullable, so a frame with nulls fails until a column says it may
        hold them. For a spec that says more, profile data: `profile()`.
        """
        if not isinstance(schema, Mapping):
            if not hasattr(schema, "__arrow_c_schema__"):
                raise SpecError(
                    "TableSpec.from_schema takes a pl.Schema, a mapping of column "
                    f"name to dtype, or an Arrow schema; got {type(schema).__name__}"
                )
            schema = pl.Schema(schema)
        return cls(name, {str(column): dtype for column, dtype in schema.items()})

    @property
    def names(self) -> ColumnNames:
        """Each column's name, as an attribute: `spec.names.total` is
        `"total"`, so code can name a column without spelling it as text."""
        return ColumnNames({column: column for column in self.columns})

    def schema(self) -> pl.Schema:
        """The Polars schema this spec declares: column name to dtype."""
        return pl.Schema({name: spec.dtype for name, spec in self.columns.items()})

    def __arrow_c_schema__(self) -> object:
        """This spec's schema through the Arrow PyCapsule interface, so
        `pl.Schema(spec)`, `pyarrow.schema(spec)` and any other reader of the
        interface take a spec where they take a schema."""
        return self.schema().__arrow_c_schema__()

    def tagged(
        self,
        *tags: str | Sequence[str],
        match: Literal["any", "all"] = "any",
    ) -> list[str]:
        """Column names carrying any (or all) of the tags, in declaration order."""
        flattened: list[str] = []
        for t in tags:
            if isinstance(t, str):
                flattened.append(t)
            elif isinstance(t, Sequence):
                flattened.extend(str(item) for item in t)
            else:
                raise TypeError(
                    f"Tag must be a string or sequence of strings, got {type(t).__name__}"
                )
        if not flattened:
            return []
        target_tags = set(flattened)
        if match == "any":
            return [
                name
                for name, spec in self.columns.items()
                if any(t in spec.tags for t in target_tags)
            ]
        if match == "all":
            return [
                name
                for name, spec in self.columns.items()
                if target_tags.issubset(spec.tags)
            ]
        raise ValueError(f"Invalid match mode: {match!r}. Expected 'any' or 'all'.")

    # ------------------------------------------------------------------
    # Structural operations -- each returns a new TableSpec
    # ------------------------------------------------------------------

    def with_name(self, name: str) -> TableSpec:
        """A copy of this spec under a different name."""
        return dataclasses.replace(self, name=name)

    def with_rows(
        self, rows: Bound[int] | tuple[int | None, int | None] | None
    ) -> TableSpec:
        """A copy of this spec holding `rows` rows; `None` for any number."""
        return dataclasses.replace(self, rows=rows)

    def with_description(self, description: str | None) -> TableSpec:
        """A copy of this spec with `description` in place of its own."""
        return dataclasses.replace(self, description=description)

    def with_columns(
        self,
        mapping: Mapping[str, ColSpec] | None = None,
        /,
        **columns: ColSpec,
    ) -> TableSpec:
        """Adds columns, or replaces existing ones of the same name in place."""
        merged = dict(self.columns)
        merged.update(mapping or {})
        merged.update(columns)
        return dataclasses.replace(self, columns=merged)

    def with_checks(self, *checks: Check) -> TableSpec:
        """A copy of this spec with `checks` added to the ones it has."""
        return dataclasses.replace(self, checks=(*self.checks, *checks))

    def with_foreign_keys(
        self, *foreign_keys: ForeignKey | PolymorphicKey
    ) -> TableSpec:
        """A copy of this spec with `foreign_keys` -- and polymorphic keys --
        added to the ones it has."""
        return dataclasses.replace(
            self, foreign_keys=(*self.foreign_keys, *foreign_keys)
        )

    def with_hierarchy(self, hierarchy: Hierarchy | None) -> TableSpec:
        """A copy of this spec declaring (or, with None, dropping) a hierarchy."""
        return dataclasses.replace(self, hierarchy=hierarchy)

    def with_unique_together(self, *groups: Sequence[str]) -> TableSpec:
        """A copy of this spec with `groups` added as composite unique keys."""
        return dataclasses.replace(
            self,
            unique_together=(*self.unique_together, *(tuple(g) for g in groups)),
        )

    def with_order_by(
        self,
        *names: str,
        descending: bool | Sequence[bool] = False,
        order: Literal["sorted", "drawn"] | None = None,
    ) -> TableSpec:
        """A copy of this spec whose rows come in order of `names`; with none,
        a copy with no order. `order` is how they are given it (see
        `TableSpec`), this spec's own when not given. *`order` added in 2.2.*"""
        how = order if order is not None else (self.order if names else "sorted")
        return dataclasses.replace(
            self, order_by=names, descending=descending, order=how
        )

    def _require_columns(self, names: Sequence[str], verb: str) -> None:
        require_named(self, names, verb)

    def _without(self, dropped: set[str]) -> dict[str, Any]:
        """Constraint fields with every mention of `dropped` columns removed.

        A composite key, foreign key, check or order that loses a member is
        removed whole -- a check says nothing once a column it compares is
        gone, and an order without one of its columns is not the order
        declared. A
        rule on a surviving column that points at a dropped one is left for
        validation to reject: silently dropping a rule would change what the
        surviving column generates.
        """
        return {
            "checks": tuple(
                c for c in self.checks if not dropped & set(c.expr.meta.root_names())
            ),
            "unique_together": tuple(
                g for g in self.unique_together if not dropped & set(g)
            ),
            "foreign_keys": tuple(
                fk for fk in self.foreign_keys if not dropped & set(fk.columns)
            ),
            "polymorphic_keys": tuple(
                k for k in self.polymorphic_keys if not dropped & {k.column, k.on}
            ),
            "hierarchy": _hierarchy_without(self.hierarchy, dropped),
            **(
                {"order_by": (), "descending": (), "order": "sorted"}
                if dropped & set(self.order_by)
                else {}
            ),
        }

    def drop(self, *names: str | Sequence[str]) -> TableSpec:
        """Removes columns, and any composite key, foreign key or check that
        used them. The names may be given one by one or as a list, as
        Polars' own `drop` takes them."""
        names = _listed(names)
        self._require_columns(names, "drop")
        dropped = set(names)
        columns = {k: v for k, v in self.columns.items() if k not in dropped}
        return dataclasses.replace(self, columns=columns, **self._without(dropped))

    def select(self, *names: str | Sequence[str]) -> TableSpec:
        """Keeps only the named columns, in the order given: one by one or
        as a list, as Polars' own `select` takes them."""
        names = _listed(names)
        self._require_columns(names, "select")
        dropped = set(self.columns) - set(names)
        columns = {n: self.columns[n] for n in names}
        return dataclasses.replace(self, columns=columns, **self._without(dropped))

    def rename(self, mapping: Mapping[str, str]) -> TableSpec:
        """Renames columns, rewriting every constraint that names them.

        Rules, validators, checks, composite keys, foreign keys, the
        hierarchy and the order are rewritten. A validator or check written as a raw
        `pl.Expr` cannot be: rewriting Polars expressions is not something
        this library does, so renaming a column one names is refused. Write it
        with `col()`, whose predicates rename like everything else.
        """
        self._require_columns(list(mapping), "rename")
        taken = set(self.columns) - set(mapping)
        targets = list(mapping.values())
        for old, new in mapping.items():
            if new in taken or targets.count(new) > 1:
                raise SpecError(f"Cannot rename {old!r} to {new!r}: that name is taken")

        def new_name(n: str) -> str:
            return mapping.get(n, n)

        columns: dict[str, ColSpec] = {}
        for key, spec in self.columns.items():
            updates: dict[str, Any] = {}
            if spec.col_name is not None:
                updates["col_name"] = None
            validators = tuple(
                renamed_check(v, mapping, f"validator {v.name!r} on {key!r}")
                for v in spec.validators
            )
            if validators != spec.validators:
                updates["validators"] = validators
            if any(root_names(r.when) & set(mapping) for r in spec.rules):
                updates["rules"] = tuple(
                    dataclasses.replace(r, when=r.when.rename(mapping))
                    for r in spec.rules
                )
            if spec.derive is not None and root_names(spec.derive) & set(mapping):
                updates["derive"] = spec.derive.rename(mapping)
            columns[new_name(key)] = (
                dataclasses.replace(spec, **updates) if updates else spec
            )

        foreign_keys: list[ForeignKey] = []
        for fk in self.foreign_keys:
            cols = tuple(new_name(c) for c in fk.columns)
            ref_cols = (
                tuple(new_name(c) for c in fk.ref_columns)
                if fk.references == "self"
                else fk.ref_columns
            )
            keep_name = fk.name != default_fk_name(fk.columns, fk.references)
            foreign_keys.append(
                ForeignKey(
                    cols,
                    references=fk.target if fk.target is not None else fk.references,
                    ref_columns=ref_cols,
                    name=fk.name if keep_name else None,
                )
            )
        polymorphic_keys = []
        for key in self.polymorphic_keys:
            keep_name = key.name != default_polymorphic_name(key.column, key.on)
            polymorphic_keys.append(
                PolymorphicKey(
                    new_name(key.column),
                    on=new_name(key.on),
                    targets={
                        value: None
                        if fk is None
                        else (
                            fk.target if fk.target is not None else fk.references,
                            fk.ref_columns[0],
                        )
                        for value, fk in key.targets.items()
                    },
                    name=key.name if keep_name else None,
                )
            )
        hierarchy = self.hierarchy
        if hierarchy is not None:
            hierarchy = dataclasses.replace(
                hierarchy,
                child=new_name(hierarchy.child),
                parent=new_name(hierarchy.parent),
                kind=None if hierarchy.kind is None else new_name(hierarchy.kind),
            )
        return dataclasses.replace(
            self,
            columns=columns,
            checks=tuple(
                renamed_check(c, mapping, f"check {c.name!r}") for c in self.checks
            ),
            unique_together=tuple(
                tuple(new_name(c) for c in g) for g in self.unique_together
            ),
            foreign_keys=tuple(foreign_keys),
            polymorphic_keys=tuple(polymorphic_keys),
            hierarchy=hierarchy,
            order_by=tuple(new_name(c) for c in self.order_by),
        )

    def prefix(self, text: str) -> TableSpec:
        """Every column renamed with `text` in front, as `rename` renames:
        every claim follows, and a raw `pl.Expr` naming a column is refused."""
        return self.rename({c: f"{text}{c}" for c in self.columns})

    def suffix(self, text: str) -> TableSpec:
        """Every column renamed with `text` after it; see `prefix`."""
        return self.rename({c: f"{c}{text}" for c in self.columns})

    def join(
        self,
        other: SpecLike,
        on: str | Sequence[str] | None = None,
        *,
        left_on: str | Sequence[str] | None = None,
        right_on: str | Sequence[str] | None = None,
        how: JoinHow = "inner",
        suffix: str = "_right",
        coalesce: bool | None = None,
        name: str | None = None,
    ) -> TableSpec:
        """The spec of `frame.join(other_frame, ...)`, for frames of this spec
        and `other`, with the arguments `LazyFrame.join` takes.

        The columns, their order and their names are those the installed
        Polars gives the join, read from a join of two empty frames, so every
        `how`, `suffix` and `coalesce` behaves as it does on data. Each
        column then carries the claims about its values from the side it
        came from: dtype, bounds, choices, weights, format, pattern,
        lengths, tags, description, validators and default. A side that can
        go unmatched -- the right of `left`, the left of `right`, both of
        `full` -- becomes nullable.

        A claim about rows is not carried: checks, rules, foreign keys,
        composite keys, the hierarchy, the order and `rows` are dropped,
        each to be added back with its `with_*` if it still holds. A
        column's `unique` survives only when the other side's join key is
        declared unique -- a single unique column, or a composite key -- since
        then no row of this side is repeated. `semi` and `anti` keep this
        spec as it is, but for `rows` and the order: Polars does not promise
        a join keeps its rows' order.

        The name defaults to `Left_Right`. Join keys of different dtypes
        are refused, as Polars refuses them.
        """
        from polspec.joining import joined

        return joined(
            self,
            as_table_spec(other),
            on=on,
            left_on=left_on,
            right_on=right_on,
            how=how,
            suffix=suffix,
            coalesce=coalesce,
            name=name,
        )

    def with_catspec(self, catspec: CatSpec | type[CatSpec]) -> TableSpec:
        """Re-points columns at the registry's Enum and Categorical types.

        A column whose name resolves in the registry (exactly, or by case)
        takes the registry's dtype; everything else it declared carries over.
        `choices` a new Enum cannot hold, and `weights` over a domain that
        changed size, are dropped with a warning.

        Takes the registry as a value or as the class body that declares it.
        """
        # Here, not at the top: `catspec` imports this module.
        from polspec.catspec import (
            as_catspec,
            categories_of,
            enum_categories,
            pool_of,
            resolve_key,
        )

        catspec = as_catspec(catspec)
        new_columns: dict[str, ColSpec] = {}
        for col_name, spec in self.columns.items():
            resolved = resolve_key(catspec, col_name)
            if resolved is None:
                new_columns[col_name] = spec
                continue
            kind, key = resolved
            if kind == "enum":
                new_columns[col_name] = _retype_column(
                    col_name, spec, pl.Enum(enum_categories(catspec, key))
                )
            else:
                new_columns[col_name] = _retype_column(
                    col_name,
                    spec,
                    pl.Categorical(categories_of(catspec, key)),
                    choices=pool_of(catspec, key) or spec.choices,
                )
        return dataclasses.replace(self, columns=new_columns)


def _hierarchy_without(
    hierarchy: Hierarchy | None, dropped: set[str]
) -> Hierarchy | None:
    """`hierarchy` once `dropped` columns are gone: none without a link
    column, and without its kind once the kind column goes."""
    if hierarchy is None or dropped & {hierarchy.child, hierarchy.parent}:
        return None
    if hierarchy.kind in dropped:
        return dataclasses.replace(hierarchy, kind=None, internal=None)
    return hierarchy


def _listed(names: tuple[str | Sequence[str], ...]) -> tuple[str, ...]:
    """Column names given one by one, or in lists, as one tuple."""
    flat: list[str] = []
    for name in names:
        if isinstance(name, str):
            flat.append(name)
        elif isinstance(name, Sequence):
            flat.extend(name)
        else:
            raise TypeError(
                f"Column names are strings or lists of them, got {type(name).__name__}"
            )
    return tuple(flat)


def renamed_check(check: Check, mapping: Mapping[str, str], what: str) -> Check:
    """`check` with the columns `mapping` renames renamed in it.

    One written with `col()` is its predicate renamed; its name follows the
    predicate if it was the default, and stays if it was given. One over a
    raw `pl.Expr` that names a renamed column is refused -- it would keep
    naming a column the spec no longer has, and fail only when validated.
    """
    renamed = sorted(set(check.expr.meta.root_names()) & set(mapping))
    if not renamed:
        return check
    if check.pred is None:
        raise SpecError(
            f"Cannot rename {renamed}: the {what} is a raw polars expression "
            "naming it, which polspec cannot rewrite. Write it with polspec.col() "
            "so it renames with the column, or drop it, rename, and re-declare "
            "it against the new name."
        )
    keep_name = check.name != repr(check.pred)
    return Check(
        check.pred.rename(mapping),
        name=check.name if keep_name else None,
        description=check.description,
        ignore_nulls=check.ignore_nulls,
    )


def _retype_column(
    col_name: str,
    spec: ColSpec,
    dtype: pl.DataType,
    *,
    choices: Sequence[Any] | None = None,
) -> ColSpec:
    """Re-points a ColSpec at a new dtype, keeping everything else it declared.

    `dataclasses.replace` rather than a field-by-field rebuild: a rebuild
    silently drops whatever field it forgets to list.

    Four fields a dtype change can genuinely invalidate are handled
    explicitly: `choices`, which may name values outside the new dtype's
    domain; `weights`, which is positional over a domain that just changed
    size; and `format` (with its `extra_values`) and `pattern`, which only
    a `String` column can carry. Each is
    dropped with a warning rather than carried into a confusing ColSpec
    error further down.
    """
    updates: dict[str, Any] = {"dtype": dtype}

    for field_name in ("format", "extra_values", "pattern"):
        value = getattr(spec, field_name)
        if value is not None:
            warnings.warn(
                f"Column {col_name!r}: dropping {field_name}={value!r} while "
                f"re-typing to {dtype!r}, which cannot carry one. The registry's "
                "categories become the column's domain.",
                stacklevel=4,
            )
            updates[field_name] = None

    new_choices = tuple(choices) if choices is not None else spec.choices
    if choices is None and new_choices is not None and isinstance(dtype, pl.Enum):
        valid = set(dtype.categories.to_list())
        stale = [c for c in new_choices if c not in valid]
        if stale:
            warnings.warn(
                f"Column {col_name!r}: dropping choices {stale} while re-typing "
                f"to {dtype!r}, whose categories do not include them. The new "
                "dtype's own categories become the column's domain.",
                stacklevel=4,
            )
            new_choices = None
    updates["choices"] = new_choices

    if new_choices is not None:
        new_domain = len(new_choices)
    elif isinstance(dtype, pl.Enum):
        new_domain = len(dtype.categories)
    else:
        new_domain = None

    if spec.weights is not None and (
        new_domain is None or new_domain != len(spec.weights)
    ):
        warnings.warn(
            f"Column {col_name!r}: dropping {len(spec.weights)} weight(s) while "
            f"re-typing to {dtype!r}, which defines "
            f"{new_domain if new_domain is not None else 'no'} value(s) for them "
            "to apply to. Re-declare weights against the new domain if the "
            "distribution mattered.",
            stacklevel=4,
        )
        updates["_weights"] = None

    return dataclasses.replace(spec, **updates)


# What a verb takes where it takes a spec: the `TableSpec`, or a `FrameSpec`
# class, whose `.spec` it is. Spelled `type` because a declaration cannot
# import `FrameSpec`; `as_table_spec` refuses any other class by name.
SpecLike = TableSpec | type


def as_table_spec(obj: Any) -> TableSpec:
    """The `TableSpec` behind `obj`: itself, or a `FrameSpec` subclass's `.spec`."""
    if isinstance(obj, TableSpec):
        return obj
    spec = getattr(obj, "spec", None)
    if isinstance(obj, type) and isinstance(spec, TableSpec):
        return spec
    # A class is named as itself: `type(obj)` of any class is `type`.
    got = f"the class {obj.__name__}" if isinstance(obj, type) else type(obj).__name__
    raise TypeError(f"Expected a TableSpec or a FrameSpec subclass, got {got}")


def as_spec_name(obj: Any) -> str:
    """The name a `references=` key stands for: a spec, a class, or the name itself."""
    if isinstance(obj, str):
        return obj
    return as_table_spec(obj).name


def require_named(spec: TableSpec, names: Sequence[str], verb: str) -> None:
    """Refuses `names` that are not columns of `spec`, saying which, for
    the verb -- `drop`, `select`, `join on` -- that was given them."""
    unknown = [n for n in names if n not in spec.columns]
    if unknown:
        raise SpecError(f"Cannot {verb} {unknown} from {spec.name}: no such column(s)")


def require_columns(spec: TableSpec) -> None:
    """Refuses a spec with nothing to generate, validate or write.

    Every verb needs at least one column, and each used to raise this itself;
    one copy so the four of them keep saying the same thing.
    """
    if not spec.columns:
        raise SpecError(f"{spec.name} declares no ColSpec columns")


def resolve_references(
    references: Mapping[Any, pl.DataFrame | pl.LazyFrame] | None,
    coerce: Callable[[pl.DataFrame | pl.LazyFrame], Any],
) -> dict[str, Any]:
    """Keys a `references=` mapping by spec name, coercing each frame.

    A mapping, specifically: every other collection this API takes is a
    sequence, so passing one here is an easy mistake and used to surface as an
    `AttributeError` from this function rather than as a polspec error.
    """
    if not references:
        return {}
    if not isinstance(references, Mapping):
        raise SpecError(
            "references= must be a mapping of parent spec to its DataFrame, got "
            f"{type(references).__name__}. Key it by the spec, its FrameSpec "
            "class, or its name: references={Customers: customers_df}."
        )
    return {as_spec_name(key): coerce(frame) for key, frame in references.items()}
