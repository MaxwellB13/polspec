"""`FrameSpec` -- declaring a `TableSpec` as a class body, and the facade over it.

    class Orders(FrameSpec):
        order_id = ColSpec(pl.Int64, unique=True)
        status = ColSpec(pl.Enum(["NEW", "PAID"]))
        __checks__ = [Check(...)]

    Orders.spec            # the TableSpec the class body built
    Orders.generate(1_000) # every verb forwards to a function over `Orders.spec`

The metaclass takes the `ColSpec` attributes and the dunder declarations out
of the class namespace *before* the class exists, so a column can be named
`schema` or `tagged` without shadowing the method of the same name. Column
attributes are still reachable as `Orders.order_id`, through a fallback that
only runs when ordinary attribute lookup fails; `Orders.column("schema")` and
`Orders.spec["schema"]` reach a column whatever it is called.

Internal: not part of the public API.
"""

from __future__ import annotations

import difflib
import inspect
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Unpack, cast, overload

import polars as pl

from polspec._removed import removed, renamed_keywords
from polspec._tablespec.uniqueness import parse_unique_together
from polspec.catspec import CatSpec
from polspec.checks import Check, DeclaredCheck
from polspec.errors import SpecError
from polspec.foreign_key import ForeignKey, PolymorphicKey
from polspec.hierarchy import Hierarchy
from polspec.rules import ColRule
from polspec.spec import ColSpec, is_dtype
from polspec.tablespec import ColumnNames, TableSpec

if TYPE_CHECKING:
    import os

    from polars._typing import IpcCompression, ParquetCompression

    from polspec import validation
    from polspec.compare import DriftKeywords, DriftOptions, DriftReport
    from polspec.frames import Method, References
    from polspec.profiler import ProfileKeywords, ProfileOptions
    from polspec.validation import ValidationKeywords, ValidationOptions


def _is_declaration_value(value: Any) -> bool:
    """Whether a class-body value under a declaration name is data, not code.

    `checks`, `foreign_keys` and `unique_together` double as accessor names,
    so a method or descriptor under one of them is left alone.
    """
    return not (
        value is None
        or callable(value)
        or isinstance(value, (classmethod, staticmethod, property))
    )


def _pop_declaration(
    ns: dict[str, Any], names: tuple[str, ...], kind: type | tuple[type, ...]
) -> list[Any]:
    """Removes `__checks__`/`checks`-style declarations from a namespace.

    Accepts a single instance or a sequence of them, under either spelling.
    """
    kinds = kind if isinstance(kind, tuple) else (kind,)
    label = " or ".join(k.__name__ for k in kinds)
    out: list[Any] = []
    for attr in names:
        if attr not in ns or not _is_declaration_value(ns[attr]):
            continue
        value = ns.pop(attr)
        if isinstance(value, kinds):
            items: Sequence[Any] = [value]
        elif isinstance(value, Sequence) and not isinstance(value, str):
            items = value
        else:
            raise SpecError(
                f"{names[0]} must be a {label} or sequence of {label} "
                f"instances, got {type(value).__name__}"
            )
        for item in items:
            if not isinstance(item, kinds):
                raise SpecError(
                    f"Items in {names[0]} must be {label} instances, got "
                    f"{type(item).__name__}"
                )
            if item not in out:
                out.append(item)
    return out


def _pop_hierarchy(ns: dict[str, Any]) -> Hierarchy | None:
    """Removes `__hierarchy__` from a class body, under either spelling."""
    for attr in ("__hierarchy__", "hierarchy"):
        if attr in ns and _is_declaration_value(ns[attr]):
            value = ns.pop(attr)
            if not isinstance(value, Hierarchy):
                raise SpecError(
                    f"__hierarchy__ must be a Hierarchy instance, got "
                    f"{type(value).__name__}"
                )
            return value
    return None


def _pop_order(ns: dict[str, Any]) -> tuple[Any, Any, Any] | None:
    """`__order_by__`, `__descending__` and `__order__`, or None when the
    body declares no order of its own. `__order__` alone keeps the order a
    parent declared, and says how it is given: `__order_by__` is then None."""
    how = ns.pop("__order__", None)
    if "__order_by__" not in ns:
        if "__descending__" in ns:
            raise SpecError("__descending__ needs an __order_by__ to apply to")
        return None if how is None else (None, None, how)
    return ns.pop("__order_by__"), ns.pop("__descending__", False), how


# `__rows__` left out of a class body, as opposed to `__rows__ = None`, which
# clears what a parent declared.
_INHERITED = object()


def _pop_description(ns: dict[str, Any]) -> str | None:
    """`__description__`: this class's alone, so never inherited -- a
    subclass is another table. A docstring is not read, as it is written for
    whoever maintains the class."""
    return ns.pop("__description__", None)


def _pop_unique_together(ns: dict[str, Any]) -> Any:
    for attr in ("__unique_together__", "unique_together"):
        if attr in ns and _is_declaration_value(ns[attr]):
            return ns.pop(attr)
    return None


# Every name a class body declares through, and what each declares.
DECLARATION_DUNDERS = (
    "__columns__",
    "__checks__",
    "__foreign_keys__",
    "__unique_together__",
    "__hierarchy__",
    "__order_by__",
    "__descending__",
    "__order__",
    "__description__",
    "__rows__",
)

# The dunders Python itself puts in a class body's namespace, or that a
# class may set for Python's sake, which no misspelling check may read.
_PYTHON_DUNDERS = (
    frozenset(dir(type))
    | frozenset(dir(object))
    | {
        "__annotate__",
        "__annotate_func__",
        "__annotations__",
        "__classcell__",
        "__dict__",
        "__doc__",
        "__firstlineno__",
        "__module__",
        "__orig_bases__",
        "__qualname__",
        "__slots__",
        "__static_attributes__",
        "__type_params__",
        "__weakref__",
    }
)

# Where each kind of declaration belongs, for one found anywhere else.
_BELONGS = (
    (ColRule, "a ColSpec's rules=[...]"),
    (Check, "__checks__"),
    (ForeignKey, "__foreign_keys__"),
    (PolymorphicKey, "__foreign_keys__"),
    (Hierarchy, "__hierarchy__"),
)


def _refuse_mistakes(name: str, ns: Mapping[str, Any]) -> None:
    """Refuses what is left of a class body that looks like a declaration
    polspec would not read: once the declarations are popped, anything still
    holding one was meant to be one, and dropping it silently would make a
    spec that says less than its class body.

    - a column in a tuple, as a trailing comma after `ColSpec(...)` makes;
    - a rule, check, key or hierarchy under a name polspec does not read;
    - a dunder spelt close to one polspec reads (`__unique_togther__`).
    """
    for attr, value in ns.items():
        if callable(value) or isinstance(value, (classmethod, staticmethod, property)):
            continue
        if attr.startswith("__") and attr.endswith("__"):
            if attr in _PYTHON_DUNDERS:
                continue
            close = difflib.get_close_matches(
                attr, DECLARATION_DUNDERS, n=1, cutoff=0.8
            )
            if close:
                raise SpecError(
                    f"{name} declares {attr}, which polspec does not read: did you "
                    f"mean {close[0]}?"
                )
            continue
        if attr.startswith("_"):
            continue
        items = list(value) if isinstance(value, (tuple, list)) else [value]
        if any(isinstance(item, ColSpec) for item in items):
            raise SpecError(
                f"{name}.{attr} is a {type(value).__name__} holding a ColSpec, not "
                "a column: a trailing comma after ColSpec(...) makes one. Remove it."
            )
        for kind, home in _BELONGS:
            if any(isinstance(item, kind) for item in items):
                raise SpecError(
                    f"{name}.{attr} holds a {kind.__name__}, which polspec reads "
                    f"only from {home}: under {attr!r} it would declare nothing."
                )


@dataclass(frozen=True, slots=True)
class _Body:
    """What a class body declares, popped from its namespace."""

    own_columns: dict[str, ColSpec]
    declared: Mapping[Any, Any] | None
    removed: set[str]
    checks: list[Check]
    foreign_keys: list[ForeignKey | PolymorphicKey]
    unique_together: Any
    hierarchy: Hierarchy | None
    order: tuple[Any, Any, Any] | None
    description: str | None
    rows: Any


def _read_body(
    name: str, ns: dict[str, Any], parents: Sequence[_FrameSpecMeta]
) -> _Body:
    """Pops every declaration from a class body's namespace, refusing what
    is left that looks like one polspec would not read."""
    own_columns: dict[str, ColSpec] = {}
    for attr in list(ns):
        if attr.startswith("_"):
            continue
        if isinstance(ns[attr], ColSpec):
            own_columns[attr] = ns.pop(attr)
        elif is_dtype(ns[attr]):  # `order_id = pl.Int64`: a column of it
            own_columns[attr] = ColSpec(ns.pop(attr))
    declared = ns.pop("__columns__", None)
    checks = _pop_declaration(ns, ("__checks__", "checks"), Check)
    # `@check` functions, in the order the body declares them.
    for attr in list(ns):
        if isinstance(ns[attr], DeclaredCheck):
            declared_check = ns.pop(attr).as_check(attr)
            if any(c.name == declared_check.name for c in checks):
                raise SpecError(
                    f"{name} declares two checks named {declared_check.name!r}"
                )
            checks.append(declared_check)
    foreign_keys = _pop_declaration(
        ns, ("__foreign_keys__", "foreign_keys"), (ForeignKey, PolymorphicKey)
    )
    unique_together = _pop_unique_together(ns)
    hierarchy = _pop_hierarchy(ns)
    order = _pop_order(ns)
    description = _pop_description(ns)
    doc = ns.get("__doc__")
    if description is None and parents and isinstance(doc, str) and doc.strip():
        # The class's own docstring says what the table holds, as
        # `__description__` would; `__description__` wins over it.
        description = inspect.cleandoc(doc)
    rows = ns.pop("__rows__", _INHERITED)
    _refuse_mistakes(name, ns)
    # A non-ColSpec value assigned over an inherited column attribute
    # removes that column; the value itself stays an ordinary attribute.
    removed = {
        attr
        for attr in ns
        if not attr.startswith("_") and any(attr in p._attr_to_col for p in parents)
    }
    return _Body(
        own_columns,
        declared,
        removed,
        checks,
        foreign_keys,
        unique_together,
        hierarchy,
        order,
        description,
        rows,
    )


def _added[T](into: list[T], items: Iterable[T]) -> None:
    """Each of `items` appended to `into` unless it is there already."""
    for item in items:
        if item not in into:
            into.append(item)


@dataclass(slots=True)
class _Merged:
    """A spec's parts as inheritance and the body build them up."""

    columns: dict[str, ColSpec] = field(default_factory=dict)
    attr_to_col: dict[str, str] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    foreign_keys: list[ForeignKey | PolymorphicKey] = field(default_factory=list)
    unique_together: list[tuple[str, ...]] = field(default_factory=list)


def _inherited(parents: Sequence[_FrameSpecMeta]) -> _Merged:
    """The parents' columns, checks, keys and groups, the nearest last so
    it wins."""
    merged = _Merged()
    for parent in reversed(parents):
        merged.columns.update(parent.spec.columns)
        merged.attr_to_col.update(parent._attr_to_col)
        _added(merged.checks, parent.spec.checks)
        _added(merged.foreign_keys, parent.spec.foreign_keys)
        _added(merged.foreign_keys, parent.spec.polymorphic_keys)
        _added(merged.unique_together, (tuple(g) for g in parent.spec.unique_together))
    return merged


def _place_attributes(name: str, merged: _Merged, body: _Body) -> None:
    """The body's column attributes, each under its column name, after the
    columns it removes; an override replaces the column it renames."""
    for attr in body.removed:
        merged.columns.pop(merged.attr_to_col.pop(attr), None)
    for attr, colspec in body.own_columns.items():
        final = colspec.col_name if colspec.col_name is not None else attr
        colliding = next(
            (a for a, c in merged.attr_to_col.items() if c == final and a != attr),
            None,
        )
        if colliding is not None:
            raise SpecError(
                f"Columns {colliding!r} and {attr!r} on {name} both resolve to "
                f"the column name {final!r} (via col_name). Give each a distinct "
                "col_name, or rename one of the attributes."
            )
        prior = merged.attr_to_col.get(attr)
        if prior is not None and prior != final:
            del merged.columns[prior]
        merged.columns[final] = colspec
        merged.attr_to_col[attr] = final


def _declared_columns(declared: Mapping[Any, Any] | None) -> dict[str, ColSpec]:
    """`__columns__`, each value a `ColSpec` -- or a dtype, made one."""
    if declared is None:
        return {}
    if not isinstance(declared, Mapping):
        raise SpecError(
            "__columns__ must be a mapping of column name to ColSpec, got "
            f"{type(declared).__name__}"
        )
    columns = {}
    for raw_key, raw_value in declared.items():
        key = str(raw_key)
        value = ColSpec(raw_value) if is_dtype(raw_value) else raw_value
        if not isinstance(value, ColSpec):
            raise SpecError(
                f"__columns__[{key!r}] must be a ColSpec or a dtype, got "
                f"{type(value).__name__}"
            )
        if value.col_name is not None and value.col_name != key:
            raise SpecError(
                f"__columns__[{key!r}] declares col_name={value.col_name!r}, "
                "which conflicts with its __columns__ key. col_name only "
                "applies to columns declared as class attributes -- for "
                "__columns__, the dict key already is the column name."
            )
        columns[key] = value
    return columns


def _build_table_spec(
    name: str, parents: Sequence[_FrameSpecMeta], body: _Body
) -> tuple[TableSpec, dict[str, str]]:
    """Merges inherited specs with a class body's own declarations.

    Returns the spec and the attribute-name to column-name mapping that a
    subclass needs in order to override or remove a column by attribute.
    """
    merged = _inherited(parents)
    _place_attributes(name, merged, body)
    merged.columns.update(_declared_columns(body.declared))
    _added(merged.checks, body.checks)
    _added(merged.foreign_keys, body.foreign_keys)
    _added(merged.unique_together, parse_unique_together(body.unique_together))

    # What a body does not declare it inherits from the nearest parent that
    # does, as columns and checks are: a hierarchy, an order, a row count.
    hierarchy = body.hierarchy
    if hierarchy is None:
        hierarchy = next(
            (p.spec.hierarchy for p in parents if p.spec.hierarchy is not None), None
        )
    inherited = next(
        (
            (p.spec.order_by, p.spec.descending, p.spec.order)
            for p in parents
            if p.spec.order_by
        ),
        ((), False, "sorted"),
    )
    order = body.order
    if order is None:
        order = inherited
    elif order[0] is None:
        # `__order__` alone: the parent's order, given the way it says.
        order = (inherited[0], inherited[1], order[2])
    order_by, descending, how = order
    how = how if how is not None else "sorted"
    rows = body.rows
    if rows is _INHERITED:
        rows = next((p.spec.rows for p in parents if p.spec.rows is not None), None)

    spec = TableSpec(
        name,
        merged.columns,
        description=body.description,
        rows=rows,
        checks=merged.checks,
        unique_together=merged.unique_together,
        foreign_keys=merged.foreign_keys,
        hierarchy=hierarchy,
        order_by=order_by,
        descending=descending,
        order=how,
    )
    return spec, merged.attr_to_col


class _FrameSpecMeta(type):
    """Builds `cls.spec` from a class body, keeping columns off the class itself."""

    spec: TableSpec
    _attr_to_col: dict[str, str]

    def __new__(
        mcls, name: str, bases: tuple[type, ...], ns: dict[str, Any], **kwargs: Any
    ) -> _FrameSpecMeta:
        prebuilt: TableSpec | None = ns.pop("__tablespec__", None)
        parents = [b for b in bases if isinstance(b, _FrameSpecMeta)]

        body = _read_body(name, ns, parents)

        cls = super().__new__(mcls, name, bases, ns, **kwargs)
        if prebuilt is not None:
            cls.spec = prebuilt if prebuilt.name == name else prebuilt.with_name(name)
            cls._attr_to_col = {}
        else:
            cls.spec, cls._attr_to_col = _build_table_spec(name, parents, body)
        return cls

    @property
    def names(cls) -> ColumnNames:
        """Each column's name, by the attribute it is declared as:
        `Orders.names.unit_price` is `"Unit Price"` when that column says
        `col_name="Unit Price"`, so code can name a column without spelling
        it as text."""
        return ColumnNames(
            {column: column for column in cls.spec.columns} | cls._attr_to_col
        )

    def __arrow_c_schema__(cls) -> object:
        """The spec's schema through the Arrow PyCapsule interface:
        `pl.Schema(Orders)` and `pyarrow.schema(Orders)` take the class."""
        return cls.spec.__arrow_c_schema__()

    def __getattr__(cls, item: str) -> Any:
        # Reached only when ordinary lookup fails, so a method always wins
        # over a column of the same name.
        if not item.startswith("__"):
            spec = cls.__dict__.get("spec")
            if spec is not None:
                col = spec.columns.get(item)
                if col is not None:
                    return col
        raise AttributeError(f"type object {cls.__name__!r} has no attribute {item!r}")


class FrameSpec(metaclass=_FrameSpecMeta):
    """Base class for declaring a DataFrame/LazyFrame specification.

    Subclass it and assign a `ColSpec` per column, in the order columns should
    appear:

        class DataSource(FrameSpec):
            string_1 = ColSpec(pl.String)
            enum_1 = ColSpec(pl.Enum(["mammal", "reptile"]), nullable=True)
            int_1 = ColSpec(pl.Int64, bounds=(-100, 100), nullable=True)

        df = DataSource.generate(1_000_000, seed=42)

    The class body builds `DataSource.spec`, a `TableSpec`; every classmethod
    here forwards to a function over it. A column may take any name: one that
    collides with a method (`schema`, `tag`, ...) is reachable as
    `DataSource.column("schema")` while the method keeps working. Names that
    cannot be attributes at all -- a leading underscore, or one straight from
    data -- go through `__columns__`:

        class Raw(FrameSpec):
            __columns__ = {"_id": ColSpec(pl.Int64), "Unit Price": ColSpec(pl.Float64)}

    Examples
    --------
    >>> class Orders(FrameSpec):
    ...     "One row per order."
    ...
    ...     id = ColSpec(pl.Int64, unique=True)
    ...     status = ColSpec(pl.Enum, choices={"NEW": 0.7, "PAID": 0.3})
    ...     total = ColSpec(pl.Float64, bounds=(0, 100))
    ...
    >>> frame = Orders.generate(1_000, seed=1)
    >>> Orders.validate(frame).height
    1000
    >>> Orders.spec.description
    'One row per order.'
    >>> Orders.names.status
    'status'
    """

    spec: ClassVar[TableSpec]
    _attr_to_col: ClassVar[dict[str, str]]

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_spec(cls, spec: TableSpec, *, name: str | None = None) -> type[FrameSpec]:
        """A `FrameSpec` subclass wrapping an existing `TableSpec`."""
        cls_ = _FrameSpecMeta(name or spec.name, (FrameSpec,), {"__tablespec__": spec})
        return cast("type[FrameSpec]", cls_)

    @classmethod
    @renamed_keywords(categories="catspec")
    def from_yaml(
        cls,
        source: str | Path,
        *,
        catspec: CatSpec | type[CatSpec] | str | Path | None = None,
        strict: bool = True,
    ) -> type[FrameSpec]:
        """Builds a new FrameSpec subclass from a YAML file written by `to_yaml`.

        `catspec` is a CatSpec registry, or a path to one, used to resolve
        shared Enums and Categoricals; when omitted, a `categories:` key in
        the file is loaded automatically. An unknown key in the file is an
        error unless `strict=False`, which downgrades it to a warning.
        """
        from polspec import serialization

        return cls.from_spec(
            serialization.from_yaml(source, catspec=catspec, strict=strict)
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pl.DataFrame,
        *,
        name: str = "Profiled",
        describe: bool = False,
        options: ProfileOptions | None = None,
        **keywords: Unpack[ProfileKeywords],
    ) -> type[FrameSpec]:
        """Infers a spec by profiling an existing DataFrame.

        `polspec.profile` as a `FrameSpec`, with its defaults: weights,
        shapes, keys and order recorded. `describe=True` leaves those four
        out unless asked, so it describes what each column is rather than a
        stand-in for the data. *Since 2.0: 1.x left them out by default.*
        A frame with no rows still describes its columns' dtypes. A string or
        categorical column with at most `max_unique_enum` distinct values,
        repeating, becomes an `Enum`; one whose values have a `format` -- an
        email, a UUID, a country code -- names it, unless `formats=False`;
        one of codes writes the `pattern` they share, unless
        `patterns=False`.
        `calculate_bounds` records observed `(min, max)` for numeric and
        temporal columns and `(min_len, max_len)` for strings and binary.

        `options` is a `ProfileOptions`, or pass its fields as keywords:
        `round_bounds` and `round_rates` write bounds and rates at a
        person's precision.
        """
        if not isinstance(df, pl.DataFrame):
            raise TypeError(f"Expected pl.DataFrame, got {type(df).__name__}")
        from polspec.frames import sample_rows
        from polspec.profiler import profile_options, profiled_table

        opts = profile_options(options, keywords, describe=describe)
        # The columns directly, not through `profile`: a frame with no rows
        # still describes its columns' dtypes, which `profile` refuses.
        frame = sample_rows(df, opts.sample, opts.seed)
        return cls.from_spec(profiled_table(frame, opts, name))

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @classmethod
    def column(cls, name: str) -> ColSpec:
        """The declaration of one column, whatever it is called. *Named
        `col` before 2.0, which `polspec.col` -- a predicate -- shared.*"""
        return cls.spec[name]

    col = classmethod(removed("FrameSpec", "col", "column"))
    tag = classmethod(removed("FrameSpec", "tag", "tagged"))

    @classmethod
    def schema(cls) -> pl.Schema:
        """The Polars schema this spec declares: column name to dtype."""
        return cls.spec.schema()

    @classmethod
    def tagged(
        cls,
        *tags: str | Sequence[str],
        match: Literal["any", "all"] = "any",
    ) -> list[str]:
        """Column names carrying any (or all) of the tags, in declaration order."""
        return cls.spec.tagged(*tags, match=match)

    # ------------------------------------------------------------------
    # Shared categories
    # ------------------------------------------------------------------

    @classmethod
    def catspec(cls) -> CatSpec:
        """The CatSpec registry this spec's Enum and Categorical columns imply."""
        return CatSpec.from_spec(cls.spec)

    @classmethod
    def with_catspec(
        cls,
        catspec: CatSpec | type[CatSpec],
        *,
        name: str | None = None,
    ) -> type[FrameSpec]:
        """A new FrameSpec subclass with columns re-typed against `catspec`."""
        return cls.from_spec(
            cls.spec.with_catspec(catspec), name=name or f"{cls.__name__}WithCatSpec"
        )

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    @classmethod
    def to_yaml(cls, path: str | Path | None = None) -> str:
        """This spec as human-readable YAML, written to the file `path` too
        when one is given."""
        from polspec import serialization

        return serialization.to_yaml(cls.spec, path)

    @classmethod
    def to_python(cls, path: str | Path | None = None) -> str:
        """This spec as an importable Python module defining a subclass,
        written to the file `path` too when one is given."""
        from polspec import serialization

        return serialization.to_python(cls.spec, path)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @classmethod
    def generate(
        cls,
        n: int,
        *,
        method: Literal["random", "cartesian"] = "random",
        seed: int | None = None,
        references: References = None,
        cycles: int = 0,
        self_references: int = 0,
        max_bytes: int | None = None,
        fixed: Mapping[str, Any] | None = None,
        checks: bool | None = None,
    ) -> pl.DataFrame:
        """Generates a DataFrame matching this spec.

        `cycles` and `self_references` apply only to a spec declaring a
        `__hierarchy__`, and deliberately violate it. See
        `polspec.generation.generate` for the full contract. `scan()` is
        the lazy verb.
        """
        from polspec import generation

        return generation.generate(
            cls.spec,
            n,
            method=method,
            seed=seed,
            references=references,
            cycles=cycles,
            self_references=self_references,
            max_bytes=max_bytes,
            fixed=fixed,
            checks=checks,
        )

    @classmethod
    def estimated_size(cls, n: int) -> int:
        """Bytes a frame of `n` generated rows is expected to hold.

        See `polspec.estimated_size`. `generate()` warns when the estimate
        passes four gibibytes, and takes `max_bytes=` to refuse instead.
        """
        from polspec import sizing

        return sizing.estimated_size(cls.spec, n)

    @classmethod
    def scan(
        cls,
        n: int,
        *,
        seed: int | None = None,
        batch_size: int | None = None,
        method: Literal["random", "cartesian"] = "random",
        references: References = None,
        fixed: Mapping[str, Any] | None = None,
        checks: bool | None = None,
        cycles: int = 0,
        self_references: int = 0,
    ) -> pl.LazyFrame:
        """A `LazyFrame` of `n` rows, generated as they are collected.

        Unlike `generate()`, which builds the whole frame before it
        returns, nothing is generated until the plan is collected -- and
        then only the columns and rows the plan asks for:

            Orders.scan(50_000_000, seed=1).sink_parquet("orders.parquet")
            Orders.scan(50_000_000, seed=1).select("total").head(5).collect()

        The first streams in bounded memory; the second generates five rows
        of one column. A projected column holds the values the whole frame
        would: every column is seeded by its name, so dropping its
        neighbours cannot move it.

        Rows come in batches, so a scan carries `generate_batches`' terms:
        a spec declaring a `__hierarchy__` is refused, and a `unique=True`
        column or a `__unique_together__` group is distinct within a batch
        rather than across `n`. Leaving `batch_size` unset lets polars ask
        for the size it wants; setting it pins the size.
        """
        from polspec import generation

        return generation.scan(
            cls.spec,
            n,
            seed=seed,
            batch_size=batch_size,
            method=method,
            references=references,
            fixed=fixed,
            checks=checks,
            cycles=cycles,
            self_references=self_references,
        )

    @classmethod
    def generate_batches(
        cls,
        n: int,
        *,
        batch_size: int = 100_000,
        method: Literal["random", "cartesian"] = "random",
        seed: int | None = None,
        references: References = None,
        fixed: Mapping[str, Any] | None = None,
        checks: bool | None = None,
        cycles: int = 0,
        self_references: int = 0,
    ) -> Iterator[pl.DataFrame]:
        """Yields chunks of generated rows without holding all `n` in memory.

        Each batch is a window onto the one frame `seed` describes: a column
        no pass rewrites holds, batch by batch, exactly the rows
        `generate(n, seed=seed)` would, whatever `batch_size` is.
        """
        from polspec import generation

        return generation.generate_batches(
            cls.spec,
            n,
            batch_size=batch_size,
            method=method,
            seed=seed,
            references=references,
            fixed=fixed,
            checks=checks,
            cycles=cycles,
            self_references=self_references,
        )

    # The sink options are spelled out here rather than forwarded as
    # `**kwargs`, for the reason `generation.sinks` gives: a typo in one of
    # them fails here, with completion, rather than inside a writer several
    # frames away. The trailing `**kwargs` is the writer passthrough each
    # sink documents, and is the one thing that has to stay open.

    @classmethod
    def sink_parquet(
        cls,
        path: str | Path,
        n: int,
        *,
        batch_size: int = 100_000,
        compression: ParquetCompression = "zstd",
        method: Method = "random",
        seed: int | None = None,
        references: References = None,
        fixed: Mapping[str, Any] | None = None,
        checks: bool | None = None,
        cycles: int = 0,
        self_references: int = 0,
        **kwargs: Any,
    ) -> None:
        """Generates `n` rows and streams them to a Parquet file in batches.

        Extra keyword arguments go to `pl.LazyFrame.sink_parquet`.
        """
        from polspec import generation

        generation.sink_parquet(
            cls.spec,
            path,
            n,
            batch_size=batch_size,
            compression=compression,
            method=method,
            seed=seed,
            references=references,
            fixed=fixed,
            checks=checks,
            cycles=cycles,
            self_references=self_references,
            **kwargs,
        )

    @classmethod
    def sink_csv(
        cls,
        path: str | Path,
        n: int,
        *,
        batch_size: int = 100_000,
        include_header: bool = True,
        method: Method = "random",
        seed: int | None = None,
        references: References = None,
        fixed: Mapping[str, Any] | None = None,
        checks: bool | None = None,
        cycles: int = 0,
        self_references: int = 0,
        **kwargs: Any,
    ) -> None:
        """Generates `n` rows and streams them to a CSV file in batches.

        Extra keyword arguments go to `pl.LazyFrame.sink_csv`.
        """
        from polspec import generation

        generation.sink_csv(
            cls.spec,
            path,
            n,
            batch_size=batch_size,
            include_header=include_header,
            method=method,
            seed=seed,
            references=references,
            fixed=fixed,
            checks=checks,
            cycles=cycles,
            self_references=self_references,
            **kwargs,
        )

    @classmethod
    def sink_ipc(
        cls,
        path: str | Path,
        n: int,
        *,
        batch_size: int = 100_000,
        compression: IpcCompression | None = "zstd",
        method: Method = "random",
        seed: int | None = None,
        references: References = None,
        fixed: Mapping[str, Any] | None = None,
        checks: bool | None = None,
        cycles: int = 0,
        self_references: int = 0,
        **kwargs: Any,
    ) -> None:
        """Generates `n` rows and streams them to an Arrow IPC file in batches.

        Extra keyword arguments go to `pl.LazyFrame.sink_ipc`.
        """
        from polspec import generation

        generation.sink_ipc(
            cls.spec,
            path,
            n,
            batch_size=batch_size,
            compression=compression,
            method=method,
            seed=seed,
            references=references,
            fixed=fixed,
            checks=checks,
            cycles=cycles,
            self_references=self_references,
            **kwargs,
        )

    @classmethod
    def sink_ndjson(
        cls,
        path: str | Path,
        n: int,
        *,
        batch_size: int = 100_000,
        method: Method = "random",
        seed: int | None = None,
        references: References = None,
        fixed: Mapping[str, Any] | None = None,
        checks: bool | None = None,
        cycles: int = 0,
        self_references: int = 0,
        **kwargs: Any,
    ) -> None:
        """Generates `n` rows and streams them to an NDJSON file in batches.

        Extra keyword arguments go to `pl.LazyFrame.sink_ndjson`.
        """
        from polspec import generation

        generation.sink_ndjson(
            cls.spec,
            path,
            n,
            batch_size=batch_size,
            method=method,
            seed=seed,
            references=references,
            fixed=fixed,
            checks=checks,
            cycles=cycles,
            self_references=self_references,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Drift
    # ------------------------------------------------------------------

    @classmethod
    def diff(
        cls,
        other: TableSpec | type[FrameSpec],
        *,
        renames: Mapping[str, str] | None = None,
        options: DriftOptions | None = None,
        **keywords: Unpack[DriftKeywords],
    ) -> DriftReport:
        """What changed from this spec to `other`, as a `DriftReport`.

        This spec is the *old* side. See `polspec.diff`.
        """
        from polspec import compare as drift_module

        return drift_module.diff(
            cls.spec, other, renames=renames, options=options, **keywords
        )

    @classmethod
    def drift(
        cls,
        df: pl.DataFrame | pl.LazyFrame,
        *,
        options: DriftOptions | None = None,
        **keywords: Unpack[DriftKeywords],
    ) -> DriftReport:
        """How `df` has moved relative to this spec, as a `DriftReport`:
        `polspec.drift`, which takes every `DriftOptions` field as a keyword
        or `options=` as an object."""
        from polspec import compare as drift_module

        return drift_module.drift(cls.spec, df, options=options, **keywords)

    # ------------------------------------------------------------------
    # Documentation
    # ------------------------------------------------------------------

    @classmethod
    def to_markdown(
        cls,
        path: str | Path | None = None,
        *,
        title: str | None = None,
        choices: Literal["summary", "appendix", "full"] = "summary",
    ) -> str:
        """A Markdown data dictionary for this spec, written to `path` if
        given; `choices` as `polspec.to_markdown` takes it."""
        from polspec.render import framespec_to_markdown

        return framespec_to_markdown(cls.spec, path, title=title, choices=choices)

    @classmethod
    def to_mermaid(
        cls, path: str | Path | None = None, *, title: str | None = None
    ) -> str:
        """A Mermaid entity-relationship diagram for this spec."""
        from polspec.render import framespec_to_mermaid

        return framespec_to_mermaid(cls.spec, path, title=title)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @classmethod
    def read(cls, path: str | os.PathLike[str], **reader_options: Any) -> pl.DataFrame:
        """A data file as a frame, in the terms this spec declares -- read, not
        validated. See `polspec.read`: the extension picks the reader, a
        declared date or time that arrived as text is parsed, and nothing else
        is cast.
        """
        from polspec import reading

        return reading.read(cls.spec, path, **reader_options)

    # Every validation option is named here, for completion and so a typo is
    # a `TypeError` from this signature rather than from somewhere inside
    # `validation`. The defaults are not repeated: `None` means "whatever
    # `ValidationOptions` says", and only the keywords actually given are
    # forwarded, so `options=` still conflicts with a keyword exactly when
    # the caller wrote both.

    @classmethod
    def inspect(
        cls,
        df: pl.DataFrame | pl.LazyFrame,
        *,
        options: ValidationOptions | None = None,
        references: References = None,
        **keywords: Unpack[ValidationKeywords],
    ) -> validation.ValidationReport:
        """Everything this spec has to say about `df`, as a `ValidationReport`.

        Never raises for a frame that fails: each violation is a `Finding`
        with a code, a count, samples and, for row-level findings, the
        offending rows reachable lazily through `report.rows(finding)` or
        `report.failing_rows()`. Takes the same options as `validate`.
        """
        from polspec import validation

        return validation.inspect(
            cls.spec,
            df,
            options=options,
            references=references,
            **_given(keywords),
        )

    @overload
    @classmethod
    def validate(
        cls,
        df: pl.DataFrame,
        *,
        options: ValidationOptions | None = None,
        references: References = None,
        **keywords: Unpack[ValidationKeywords],
    ) -> pl.DataFrame: ...

    @overload
    @classmethod
    def validate(
        cls,
        df: pl.LazyFrame,
        *,
        options: ValidationOptions | None = None,
        references: References = None,
        **keywords: Unpack[ValidationKeywords],
    ) -> pl.LazyFrame: ...

    @classmethod
    def validate(
        cls,
        df: pl.DataFrame | pl.LazyFrame,
        *,
        options: ValidationOptions | None = None,
        references: References = None,
        **keywords: Unpack[ValidationKeywords],
    ) -> pl.DataFrame | pl.LazyFrame:
        """Validates a DataFrame or LazyFrame against this spec.

        Raises `ValidationError` carrying a `ValidationReport` of every
        violation, or returns the (optionally transformed) frame -- a
        LazyFrame if `df` was one. Use `inspect` for the report without the
        exception.

        Parameters
        ----------
        df : pl.DataFrame | pl.LazyFrame
            The frame to validate.
        options : ValidationOptions, optional
            Every option at once, as a value. Cannot be combined with the
            keywords below.
        references : mapping, optional
            Parent frames for foreign keys into other specs, keyed by that
            spec, its FrameSpec class, or its name.
        **keywords
            The options one at a time, as `ValidationKeywords` lists them:
            `extra_cols`, `missing_cols`, `strict_dtypes`, `cast`,
            `fill_defaults`, `parse_text` and `streaming`, and each check
            switch by the
            `ValidationOptions` field it sets (`unique`, `order`, ...).

        Notes
        -----
        A keyword left out, or given as `None`, takes the
        `ValidationOptions` default; see that class for what every option
        means.
        """
        from polspec import validation

        return validation.validate(
            cls.spec,
            df,
            options=options,
            references=references,
            **_given(keywords),
        )


def _given(options: Mapping[str, Any] | None = None, /, **more: Any) -> dict[str, Any]:
    """The validation keywords the caller actually passed.

    `None` is the facade's "not given", so the defaults live on
    `ValidationOptions` alone and `options=` conflicts with a keyword only
    when the caller wrote both.
    """
    given = {**(options or {}), **more}
    return {name: value for name, value in given.items() if value is not None}
