"""The field registry: one description of each declaration's fields.

YAML writing, YAML reading, Python-source emission and the "does this file
need `import datetime`" question are all derived from the tables below, so a
new field on `ColSpec` (or `ColRule`, `Check`, `ForeignKey`, `TableSpec`) is
one entry here. A parity test asserts every dataclass field has one.

Each `Field` knows its key, how to turn a value into YAML-safe data and back,
how to render it as Python source, and when to leave it out of a file.

Internal: not part of the public API.
"""

from __future__ import annotations

import decimal
import difflib
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from polspec.bound import Bound
from polspec.checks import Check
from polspec.constants import DEFAULT_EXTRA_SHARE, DEFAULT_NULL_PROBABILITY
from polspec.errors import SerializationError, SpecError
from polspec.expr import from_data as pred_from_data
from polspec.foreign_key import (
    ForeignKey,
    PolymorphicKey,
    default_fk_name,
    default_polymorphic_name,
)
from polspec.hierarchy import Hierarchy
from polspec.rules import ColRule
from polspec.scalars import from_plain, is_tagged, to_plain
from polspec.serialization.dtypes import dtype_from_data, dtype_to_data, dtype_to_source
from polspec.spec import ColSpec
from polspec.tablespec import TableSpec

if TYPE_CHECKING:
    from polspec.catspec import CatSpec


@dataclass(frozen=True, slots=True)
class Ctx:
    """What a reader needs beyond the data: the registry, how strict to be,
    and whether the file left out `version:` -- a file from before the key,
    or one written by hand."""

    categories: CatSpec | None = None
    strict: bool = True
    versionless: bool = False


def _identity(value: Any) -> Any:
    return value


def _read_identity(value: Any, ctx: Ctx, path: str) -> Any:
    return value


def _never(value: Any, obj: Any) -> bool:
    return False


def _if_none(value: Any, obj: Any) -> bool:
    return value is None


def _if_falsy(value: Any, obj: Any) -> bool:
    return not value


def _if_true(value: Any, obj: Any) -> bool:
    return value is True


def _if_false(value: Any, obj: Any) -> bool:
    return value is False


@dataclass(frozen=True, slots=True)
class Field:
    name: str
    attr: str | None = None
    positional: bool = False
    omit_if: Callable[[Any, Any], bool] = _if_none
    to_data: Callable[[Any], Any] = _identity
    from_data: Callable[[Any, Ctx, str], Any] = _read_identity
    to_source: Callable[[Any], str] = repr
    # The constructor keyword, when it is not the key: `weights:` is read
    # into `_weights`, since 2.0 declares weights inside `choices`.
    keyword: str | None = None

    @property
    def attribute(self) -> str:
        return self.attr or self.name


# ---------------------------------------------------------------------------
# The generic operations
# ---------------------------------------------------------------------------


def encode(obj: Any, fields: Sequence[Field]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields:
        value = getattr(obj, f.attribute)
        if f.omit_if(value, obj):
            continue
        out[f.name] = f.to_data(value)
    return out


def check_unknown_keys(
    data: Mapping[str, Any], known: Sequence[str], ctx: Ctx, path: str
) -> None:
    """Rejects (or warns about) keys the reader does not know.

    Silently ignoring a key is the worst outcome: a renamed or misspelt
    option is then read as its default without a word.
    """
    unknown = [k for k in data if k not in known]
    if not unknown:
        return
    parts = []
    for key in unknown:
        where = f"{path}.{key}" if path else key
        close = difflib.get_close_matches(str(key), [str(k) for k in known], n=1)
        parts.append(f"{where!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
    message = f"Unknown key(s) in spec file: {', '.join(parts)}"
    if ctx.strict:
        old = (
            " A file with no 'version:' key may be format 1, from polspec 0.x: "
            "polspec 1.x reads one and writes it back as version 4."
            if ctx.versionless
            else ""
        )
        raise SerializationError(
            message + ". Pass strict=False to ignore unknown keys." + old
        )
    warnings.warn(message + "; ignored.", stacklevel=4)


def decode(
    cls: type,
    data: Mapping[str, Any],
    fields: Sequence[Field],
    ctx: Ctx,
    path: str,
    *,
    extra_known: Sequence[str] = (),
) -> Any:
    if not isinstance(data, Mapping):
        raise SerializationError(
            f"{path or 'the spec'} must be a mapping, got {type(data).__name__}"
        )
    check_unknown_keys(data, [f.name for f in fields] + list(extra_known), ctx, path)
    kwargs: dict[str, Any] = {}
    for f in fields:
        if f.name in data:
            # The key is also the constructor keyword; `attr` is only where
            # the value lives once constructed (Check reads `pred`, takes `expr`).
            kwargs[f.keyword or f.name] = f.from_data(
                data[f.name], ctx, f"{path}.{f.name}" if path else f.name
            )
    try:
        return cls(**kwargs)
    except SpecError as exc:
        # The declaration is refused where it is built, which does not know
        # where in the file it came from; this does. Same error, located.
        if not path:
            raise
        raise SpecError(f"{path}: {exc}") from exc


def to_source(
    obj: Any,
    fields: Sequence[Field],
    ctor: str,
    written: Mapping[str, str | None] | None = None,
) -> str:
    """`obj` as the Python that declares it. `written` gives some fields'
    source outright, in their usual place; None leaves one out."""
    args: list[str] = []
    for f in fields:
        if written is not None and f.name in written:
            source = written[f.name]
            if source is not None:
                args.append(source if f.positional else f"{f.name}={source}")
            continue
        value = getattr(obj, f.attribute)
        if f.omit_if(value, obj):
            continue
        rendered = f.to_source(value)
        args.append(rendered if f.positional else f"{f.name}={rendered}")
    return f"{ctor}({', '.join(args)})"


# ---------------------------------------------------------------------------
# Value codecs shared by several fields
# ---------------------------------------------------------------------------


def _bound_to_data(value: Bound) -> list[Any]:
    # A Decimal endpoint is written as the exact string it prints as; YAML
    # has no decimal type, and a float would not be the bound declared. A
    # time or a duration, which YAML cannot hold either, is tagged.
    return [
        str(v) if isinstance(v, decimal.Decimal) else to_plain(v)
        for v in (value.min, value.max)
    ]


def _bound_from_data(value: Any, ctx: Ctx, path: str) -> tuple[Any, Any]:
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 2:
        raise SerializationError(f"{path} must be a two-element list, got {value!r}")
    low, high = _values_from_data(value, path)
    return (low, high)


def _extras_to_data(extras: Mapping[str, float]) -> list[str] | dict[str, float]:
    """A format's extras as they were most likely written: a list when every
    share is the default, a mapping of value to share otherwise."""
    if all(share == DEFAULT_EXTRA_SHARE for share in extras.values()):
        return list(extras)
    return dict(extras)


def _values_to_data(values: Sequence[Any]) -> list[Any]:
    """Choices as a file holds them: a Decimal as the exact string it prints
    as, as a bound's end is, and a time or a duration tagged."""
    return [str(v) if isinstance(v, decimal.Decimal) else to_plain(v) for v in values]


def _values_from_data(value: Any, path: str) -> Any:
    """Choices, or a bound's two ends, read back: the tagged forms untagged.

    A `{choice: weight}` mapping, which `ColSpec` takes too, passes as it is:
    its keys are the choices, and a mapping key cannot be a tagged form.
    """
    if isinstance(value, Mapping) and not is_tagged(value):
        return value
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise SerializationError(f"{path} must be a list, got {value!r}")
    try:
        return [from_plain(v) for v in value]
    except ValueError as exc:
        raise SerializationError(f"{path}: {exc}") from exc


def _value_to_data(value: Any) -> Any:
    """One value, as `_values_to_data` writes each choice."""
    (written,) = _values_to_data([value])
    return written


def _value_from_data(value: Any, ctx: Ctx, path: str) -> Any:
    try:
        return from_plain(value)
    except ValueError as exc:
        raise SerializationError(f"{path}: {exc}") from exc


def _bound_to_source(value: Bound) -> str:
    return f"({value.min!r}, {value.max!r})"


def _tags_to_data(value: tuple[str, ...]) -> str | list[str]:
    return value[0] if len(value) == 1 else list(value)


def _tags_to_source(value: tuple[str, ...]) -> str:
    return repr(value[0]) if len(value) == 1 else repr(list(value))


def _when_from_data(value: Any, ctx: Ctx, path: str) -> Any:
    if isinstance(value, dict) and "column" in value:
        # Format 1's one-column condition, which 2.0 no longer migrates.
        column = value["column"]
        raise SerializationError(
            f"{path}: {value!r} is a format 1 rule condition, which polspec 2.0 "
            f"does not read: write it as a predicate, as col({column!r}) == ... "
            "writes one, or read the file with polspec 1.x, which writes it back "
            "as version 4."
        )
    return pred_from_data(value)


# ---------------------------------------------------------------------------
# Check / validators
# ---------------------------------------------------------------------------


def _default_check_name(value: Any, check: Check) -> bool:
    return check.pred is not None and value == repr(check.pred)


CHECK_FIELDS: tuple[Field, ...] = (
    Field(
        "expr",
        attr="pred",
        positional=True,
        omit_if=_never,
        to_data=lambda pred: pred.to_data(),
        from_data=lambda v, ctx, path: pred_from_data(v),
        to_source=lambda pred: pred.to_source(),
    ),
    Field("name", omit_if=_default_check_name),
    Field("description"),
    Field("ignore_nulls", omit_if=lambda v, obj: v is True),
)


def check_to_data(check: Check) -> dict[str, Any]:
    if check.pred is None:
        raise SerializationError(f"Check {check.name!r} wraps a raw polars.Expr")
    return encode(check, CHECK_FIELDS)


def check_from_data(value: Any, ctx: Ctx, path: str) -> Check:
    if not isinstance(value, Mapping) or "expr" not in value:
        raise SerializationError(
            f"{path}: a check or validator needs an 'expr' key, got {value!r}"
        )
    return decode(Check, value, CHECK_FIELDS, ctx, path)


def check_to_source(check: Check) -> str:
    if check.pred is None:
        raise SerializationError(f"Check {check.name!r} wraps a raw polars.Expr")
    return to_source(check, CHECK_FIELDS, "Check")


def _persistable(validators: tuple[Check, ...]) -> list[Check]:
    return [v for v in validators if v.pred is not None]


# ---------------------------------------------------------------------------
# ColRule
# ---------------------------------------------------------------------------

COLRULE_FIELDS: tuple[Field, ...] = (
    Field(
        "when",
        omit_if=_never,
        to_data=lambda pred: pred.to_data(),
        from_data=_when_from_data,
        to_source=lambda pred: pred.to_source(),
    ),
    Field(
        "choices",
        to_data=_values_to_data,
        from_data=lambda v, ctx, path: _values_from_data(v, path),
        to_source=lambda v: repr(list(v)),
    ),
    Field("weights", to_data=list, keyword="_weights"),
    # Added in 2.5 on version 4, written only when set, and refused by name
    # by a release that does not know them.
    Field(
        "bounds",
        to_data=_bound_to_data,
        from_data=_bound_from_data,
        to_source=_bound_to_source,
    ),
    Field("nullable", omit_if=_if_true),
)


def _rule_from_data(value: Any, ctx: Ctx, path: str) -> ColRule:
    return decode(ColRule, value, COLRULE_FIELDS, ctx, path)


# ---------------------------------------------------------------------------
# ColSpec
# ---------------------------------------------------------------------------


def _fields_from_data(value: Any, ctx: Ctx, path: str) -> dict[str, ColSpec]:
    """A struct's `fields:` mapping, each value a column in its own right."""
    if not isinstance(value, Mapping):
        raise SerializationError(
            f"{path}: fields must be a mapping of name to column, got {value!r}"
        )
    return {
        str(name): colspec_from_data(field, ctx, f"{path}.{name}")
        for name, field in value.items()
    }


COLSPEC_FIELDS: tuple[Field, ...] = (
    Field(
        "dtype",
        positional=True,
        omit_if=_never,
        to_data=dtype_to_data,
        from_data=lambda v, ctx, path: dtype_from_data(v, ctx.categories),
        to_source=dtype_to_source,
    ),
    # The column's key already is its name; col_name is a class-body affordance.
    Field("col_name", omit_if=lambda v, obj: True),
    Field("nullable", omit_if=_if_false),
    # Added optional keys on version 4: a file without them claims nothing
    # it did not before.
    Field("optional", omit_if=_if_false),
    Field(
        "default",
        to_data=_value_to_data,
        from_data=_value_from_data,
    ),
    Field(
        "bounds",
        to_data=_bound_to_data,
        from_data=_bound_from_data,
        to_source=_bound_to_source,
    ),
    Field("tags", omit_if=_if_falsy, to_data=_tags_to_data, to_source=_tags_to_source),
    # An added optional key on version 4: nothing reads it but a person.
    Field("description", omit_if=_if_none),
    Field("unique", omit_if=_if_false),
    Field(
        "null_probability",
        omit_if=lambda v, obj: v == DEFAULT_NULL_PROBABILITY,
    ),
    Field(
        "element_null_probability",
        omit_if=lambda v, obj: not v,
    ),
    Field("nan_probability", omit_if=lambda v, obj: not v),
    Field(
        "string_length",
        to_data=_bound_to_data,
        from_data=_bound_from_data,
        to_source=_bound_to_source,
    ),
    Field(
        "list_length",
        to_data=_bound_to_data,
        from_data=_bound_from_data,
        to_source=_bound_to_source,
    ),
    Field(
        "fields",
        to_data=lambda v: {name: colspec_to_data(cs) for name, cs in v.items()},
        from_data=_fields_from_data,
        to_source=lambda v: (
            "{"
            + ", ".join(f"{name!r}: {colspec_to_source(cs)}" for name, cs in v.items())
            + "}"
        ),
    ),
    Field("format"),
    Field(
        "extra_values",
        to_data=_extras_to_data,
        to_source=lambda v: repr(_extras_to_data(v)),
    ),
    Field("pattern"),
    Field("seed_name"),
    Field("distribution"),
    Field(
        "distribution_params",
        omit_if=_if_falsy,
        to_data=dict,
        to_source=lambda v: repr(dict(v)),
    ),
    Field(
        "choices",
        to_data=_values_to_data,
        from_data=lambda v, ctx, path: _values_from_data(v, path),
        to_source=lambda v: repr(list(v)),
    ),
    Field("weights", to_data=list, keyword="_weights"),
    Field(
        "rules",
        omit_if=_if_falsy,
        to_data=lambda rules: [encode(r, COLRULE_FIELDS) for r in rules],
        from_data=lambda v, ctx, path: tuple(
            _rule_from_data(r, ctx, f"{path}[{i}]") for i, r in enumerate(v)
        ),
        to_source=lambda rules: (
            "[" + ", ".join(_rule_to_source(r) for r in rules) + "]"
        ),
    ),
    Field(
        "validators",
        omit_if=lambda v, obj: not _persistable(v),
        to_data=lambda v: [check_to_data(c) for c in _persistable(v)],
        from_data=lambda v, ctx, path: tuple(
            check_from_data(c, ctx, f"{path}[{i}]") for i, c in enumerate(v)
        ),
        to_source=lambda v: (
            "[" + ", ".join(check_to_source(c) for c in _persistable(v)) + "]"
        ),
    ),
    # An added optional key on version 4: a file without one claims nothing
    # it did not before, and 1.3 refuses one by name.
    Field(
        "derive",
        to_data=lambda pred: pred.to_data(),
        from_data=lambda v, ctx, path: pred_from_data(v),
        to_source=lambda pred: pred.to_source(),
    ),
    # Added in 1.6 on version 4, as `derive` was in 1.4: written only when
    # set, and refused by name by a release that does not know it.
    Field("text_format"),
)


def _rule_to_source(rule: ColRule) -> str:
    if rule.choices is None or rule.weights is None:
        return to_source(rule, COLRULE_FIELDS, "ColRule")
    written = {
        "choices": _weighted_source(rule.choices, rule.weights),
        "weights": None,
    }
    return to_source(rule, COLRULE_FIELDS, "ColRule", written)


def colspec_to_data(spec: ColSpec) -> dict[str, Any]:
    return encode(spec, COLSPEC_FIELDS)


def colspec_from_data(value: Any, ctx: Ctx, path: str) -> ColSpec:
    if isinstance(value, str):  # `order_id: Int64`, a column of nothing but its dtype
        value = {"dtype": value}
    if not isinstance(value, Mapping) or "dtype" not in value:
        raise SerializationError(f"{path}: a column needs a 'dtype' key, got {value!r}")
    return decode(ColSpec, value, COLSPEC_FIELDS, ctx, path)


def _weighted_source(choices: Sequence[Any], weights: Sequence[float]) -> str:
    """Weighted choices as the `{value: weight}` dict that declares them."""
    pairs = zip(choices, weights, strict=True)
    return "{" + ", ".join(f"{v!r}: {w!r}" for v, w in pairs) + "}"


def colspec_to_source(spec: ColSpec) -> str:
    """A column as Python. Weights are written inside `choices`, each value
    beside its share -- `choices={"A": 0.5, ...}` -- the only spelling
    since 2.0: an Enum's as `ColSpec(pl.Enum, choices=...)`, a Boolean's as
    `choices={False: ..., True: ...}`."""
    if spec.weights is None:
        return to_source(spec, COLSPEC_FIELDS, "ColSpec")
    written: dict[str, str | None] = {"weights": None}
    if spec.choices is not None:
        written["choices"] = _weighted_source(spec.choices, spec.weights)
    elif isinstance(spec.value_dtype, pl.Enum):
        categories = spec.value_dtype.categories.to_list()
        if isinstance(spec.dtype, pl.Enum):
            written["dtype"] = "pl.Enum"
        written["choices"] = _weighted_source(categories, spec.weights)
    else:
        written["choices"] = _weighted_source((False, True), spec.weights)
    return to_source(spec, COLSPEC_FIELDS, "ColSpec", written)


# ---------------------------------------------------------------------------
# ForeignKey
# ---------------------------------------------------------------------------


def _same_as_columns(value: Any, fk: ForeignKey) -> bool:
    return value == fk.columns


def _default_fk(value: Any, fk: ForeignKey) -> bool:
    return value == default_fk_name(fk.columns, fk.references)


FK_FIELDS: tuple[Field, ...] = (
    Field("columns", omit_if=_never, to_data=list, to_source=lambda v: repr(list(v))),
    Field("references", omit_if=_never),
    Field(
        "ref_columns",
        omit_if=_same_as_columns,
        to_data=list,
        to_source=lambda v: repr(list(v)),
    ),
    Field("name", omit_if=_default_fk),
    Field("every_parent", omit_if=_if_false),
    Field("skew", omit_if=lambda v, obj: v == 0),
    # Bound at declaration from a spec object; a file only ever holds the name.
    Field("target", omit_if=lambda v, obj: True),
)


def fk_from_data(value: Any, ctx: Ctx, path: str) -> ForeignKey:
    if not isinstance(value, Mapping) or "columns" not in value:
        raise SerializationError(
            f"{path}: a foreign key needs a 'columns' key, got {value!r}"
        )
    return decode(ForeignKey, value, FK_FIELDS, ctx, path)


def fk_to_source(fk: ForeignKey) -> str:
    return to_source(fk, FK_FIELDS, "ForeignKey")


# ---------------------------------------------------------------------------
# PolymorphicKey: an entry of `foreign_keys:` with `kind: polymorphic` (2.3)
# ---------------------------------------------------------------------------

_POLYMORPHIC_KEYS = ("kind", "column", "on", "targets", "name")
_BRANCH_KEYS = ("references", "ref_column")


def polymorphic_to_data(key: PolymorphicKey) -> dict[str, Any]:
    targets: dict[Any, Any] = {}
    for value, fk in key.targets.items():
        if not isinstance(value, (str, int)):  # a bool is an int
            raise SerializationError(
                f"PolymorphicKey {key.name!r} branches on {value!r}; a file "
                "holds a branch's value as text, an integer or a boolean."
            )
        targets[value] = (
            None
            if fk is None
            else {"references": fk.references, "ref_column": fk.ref_columns[0]}
        )
    out: dict[str, Any] = {
        "kind": "polymorphic",
        "column": key.column,
        "on": key.on,
        "targets": targets,
    }
    if key.name != default_polymorphic_name(key.column, key.on):
        out["name"] = key.name
    return out


def polymorphic_from_data(
    value: Mapping[str, Any], ctx: Ctx, path: str
) -> PolymorphicKey:
    if True in value and "on" not in value:
        # YAML 1.1 reads a bare `on:` key as the boolean true, which is what
        # a hand-written file holds; polspec writes it quoted.
        value = {("on" if k is True else k): v for k, v in value.items()}
    check_unknown_keys(value, _POLYMORPHIC_KEYS, ctx, path)
    for needed in ("column", "on", "targets"):
        if needed not in value:
            raise SerializationError(
                f"{path}: a polymorphic key needs a {needed!r} key, got {value!r}"
            )
    given = value["targets"]
    if not isinstance(given, Mapping):
        raise SerializationError(
            f"{path}.targets must map each value to a target or null, got {given!r}"
        )
    targets: dict[Any, Any] = {}
    for branch, target in given.items():
        where = f"{path}.targets.{branch}"
        if target is None:
            targets[branch] = None
            continue
        if not isinstance(target, Mapping) or "references" not in target:
            raise SerializationError(
                f"{where} must be null or name its 'references', got {target!r}"
            )
        check_unknown_keys(target, _BRANCH_KEYS, ctx, where)
        targets[branch] = (
            target["references"],
            target.get("ref_column", value["column"]),
        )
    try:
        return PolymorphicKey(
            value["column"], on=value["on"], targets=targets, name=value.get("name")
        )
    except SpecError as exc:
        raise SpecError(f"{path}: {exc}") from exc


def polymorphic_to_source(key: PolymorphicKey) -> str:
    targets = ", ".join(
        f"{value!r}: "
        + ("None" if fk is None else repr((fk.references, fk.ref_columns[0])))
        for value, fk in key.targets.items()
    )
    name = (
        ""
        if key.name == default_polymorphic_name(key.column, key.on)
        else f", name={key.name!r}"
    )
    return f"PolymorphicKey({key.column!r}, on={key.on!r}, targets={{{targets}}}{name})"


def key_to_data(key: ForeignKey | PolymorphicKey) -> dict[str, Any]:
    if isinstance(key, PolymorphicKey):
        return polymorphic_to_data(key)
    return encode(key, FK_FIELDS)


def key_from_data(value: Any, ctx: Ctx, path: str) -> ForeignKey | PolymorphicKey:
    if isinstance(value, Mapping) and value.get("kind") == "polymorphic":
        return polymorphic_from_data(value, ctx, path)
    if isinstance(value, Mapping) and "kind" in value:
        raise SerializationError(
            f"{path}.kind is {value['kind']!r}; the one kind of key a file "
            "names is 'polymorphic'"
        )
    return fk_from_data(value, ctx, path)


def key_to_source(key: ForeignKey | PolymorphicKey) -> str:
    if isinstance(key, PolymorphicKey):
        return polymorphic_to_source(key)
    return fk_to_source(key)


# ---------------------------------------------------------------------------
# Hierarchy
# ---------------------------------------------------------------------------


HIERARCHY_FIELDS: tuple[Field, ...] = (
    Field("child", omit_if=_never),
    Field("parent", omit_if=_never),
    Field("max_depth", omit_if=_never),
    Field("branching", omit_if=_if_none),
    Field("roots", omit_if=_if_none),
    # An added optional key on version 4 (2.1): written only for the layout
    # that is not the default, so a 2.0 file reads, and a file that sets it
    # is refused by 2.0 by name.
    Field("layout", omit_if=lambda v, obj: v == "windowed"),
    # Added optional keys on version 4 (2.3), each written only when set.
    Field("levels", omit_if=_if_none, to_data=list, to_source=lambda v: repr(list(v))),
    Field("kind", omit_if=_if_none),
    Field("internal", omit_if=lambda v, obj: obj.kind is None),
)


def hierarchy_from_data(value: Any, ctx: Ctx, path: str) -> Hierarchy:
    if not isinstance(value, Mapping) or "child" not in value:
        raise SerializationError(
            f"{path}: a hierarchy needs a 'child' key, got {value!r}"
        )
    return decode(Hierarchy, value, HIERARCHY_FIELDS, ctx, path)


def hierarchy_to_source(hierarchy: Hierarchy) -> str:
    return to_source(hierarchy, HIERARCHY_FIELDS, "Hierarchy")


# ---------------------------------------------------------------------------
# TableSpec
# ---------------------------------------------------------------------------


def _columns_from_data(value: Any, ctx: Ctx, path: str) -> dict[str, ColSpec]:
    if not isinstance(value, Mapping) or not value:
        raise SerializationError("the spec declares no columns")
    return {
        str(name): colspec_from_data(col, ctx, f"{path}.{name}")
        for name, col in value.items()
    }


TABLESPEC_FIELDS: tuple[Field, ...] = (
    Field("name", omit_if=_never),
    # An added optional key on version 4: nothing reads it but a person.
    Field("description", omit_if=_if_none),
    Field(
        "columns",
        omit_if=_never,
        to_data=lambda cols: {name: colspec_to_data(cs) for name, cs in cols.items()},
        from_data=_columns_from_data,
    ),
    Field(
        "unique_together",
        omit_if=_if_falsy,
        to_data=lambda groups: [list(g) for g in groups],
    ),
    # The foreign keys, then any polymorphic key (2.3) as an entry of
    # `kind: polymorphic` -- an added optional form on version 4, which an
    # older reader refuses by its unknown keys.
    Field(
        "foreign_keys",
        attr="declared_keys",
        omit_if=_if_falsy,
        to_data=lambda keys: [key_to_data(k) for k in keys],
        from_data=lambda v, ctx, path: [
            key_from_data(k, ctx, f"{path}[{i}]") for i, k in enumerate(v)
        ],
    ),
    Field(
        "checks",
        omit_if=lambda v, obj: not _persistable(v),
        to_data=lambda v: [check_to_data(c) for c in _persistable(v)],
        from_data=lambda v, ctx, path: [
            check_from_data(c, ctx, f"{path}[{i}]") for i, c in enumerate(v)
        ],
    ),
    Field(
        "hierarchy",
        omit_if=_if_none,
        to_data=lambda h: encode(h, HIERARCHY_FIELDS),
        from_data=lambda v, ctx, path: hierarchy_from_data(v, ctx, path),
    ),
    # An added optional key on version 4: a file without it declares no
    # order, which is what an older reader assumes of it.
    Field("order_by", omit_if=_if_falsy, to_data=list),
    Field(
        "descending",
        omit_if=lambda flags, spec: not any(flags),
        # One flag for every column when they agree, as `sort` takes it.
        to_data=lambda flags: flags[0] if len(set(flags)) == 1 else list(flags),
    ),
    # An added optional key on version 4 (2.2): written only for a drawn
    # order, so a 2.1 file reads, and a file that sets it is refused by 2.1
    # by name.
    Field("order", omit_if=lambda v, spec: v == "sorted"),
    # An added optional key on version 4: a file without it allows any number
    # of rows, which is what an older reader assumes of it.
    Field(
        "rows",
        omit_if=_if_none,
        to_data=_bound_to_data,
        from_data=_bound_from_data,
    ),
)

# Keys a spec file may carry that are not TableSpec fields.
FILE_KEYS: tuple[str, ...] = ("version", "categories")


def tablespec_to_data(spec: TableSpec) -> dict[str, Any]:
    return encode(spec, TABLESPEC_FIELDS)


def tablespec_from_data(data: Mapping[str, Any], ctx: Ctx) -> TableSpec:
    if not isinstance(data, Mapping):
        raise SerializationError(
            f"A spec file must hold a mapping, got {type(data).__name__}"
        )
    body = {k: v for k, v in data.items() if k not in FILE_KEYS}
    if "columns" not in body or not body["columns"]:
        raise SerializationError("the spec declares no columns")
    body.setdefault("name", "LoadedFrameSpec")
    return decode(TableSpec, body, TABLESPEC_FIELDS, ctx, "")
