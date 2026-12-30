"""Claims about rows in relation to other rows: foreign keys, which need
their own anti-join rather than a share of the single pass, and a
`Hierarchy`, which is walked.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from polspec import frames
from polspec.validation.report import Finding, FindingCode, RowsWhere

if TYPE_CHECKING:
    from polspec.foreign_key import ForeignKey, PolymorphicKey
    from polspec.hierarchy import Hierarchy

from polspec.validation.constraints._base import (
    MAX_SAMPLES,
    Constraint,
    repeated,
)

# ---------------------------------------------------------------------------
# Foreign keys -- each needs its own join, so they cannot share the pass above
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Orphans:
    """The rows of a frame whose key no parent row holds: a foreign key's
    finding naming its rows, as a value so a report pickles."""

    present: pl.Expr
    parent_keys: pl.LazyFrame
    local: tuple[str, ...]
    keys: tuple[str, ...]

    def __call__(self, frame: pl.LazyFrame) -> pl.LazyFrame:
        renamed = [
            frames.column(c).alias(k)
            for c, k in zip(self.local, self.keys, strict=True)
        ]
        return (
            frame.filter(self.present)
            .with_columns(renamed)
            .join(self.parent_keys, on=list(self.keys), how="anti")
            .drop(list(self.keys))
        )


@dataclass(frozen=True, slots=True)
class Branch:
    """A branch of a `PolymorphicKey`: the key, and the value of its `on`
    column whose rows the branch's `ForeignKey` holds to its target."""

    key: PolymorphicKey
    value: Any

    def rows(self) -> pl.Expr:
        return frames.column(self.key.on) == pl.lit(self.value)

    def label(self) -> str:
        return f"{self.key.on}={self.value!r}"


def foreign_key_findings(
    lf: pl.LazyFrame,
    schema_name: str,
    foreign_keys: Sequence[tuple[ForeignKey, pl.LazyFrame | None]],
    df_col_names: Sequence[str],
    collect_kwargs: dict[str, Any],
    branches: Mapping[str, Branch] | None = None,
) -> list[Finding]:
    """Each foreign key's finding: a referenced column the parent lacks, or
    the rows whose key no parent row holds -- every key's count collected
    at once. A key named in `branches` is a polymorphic key's branch, held
    to its target over its value's rows alone."""
    findings: list[Finding] = []
    pending: list[
        tuple[ForeignKey, pl.LazyFrame | None, pl.LazyFrame, Any, Branch | None]
    ] = []
    unheld: list[tuple[ForeignKey, pl.LazyFrame]] = []
    local_schema = lf.collect_schema()
    branches = branches or {}

    for fk, target_lf in foreign_keys:
        branch = branches.get(fk.name)
        needs = [*fk.columns, *([] if branch is None else [branch.key.on])]
        if not all(c in df_col_names for c in needs):
            continue  # already reported through missing_cols handling
        parent_lf = target_lf if target_lf is not None else lf
        parent_schema = parent_lf.collect_schema()
        missing_ref = [c for c in fk.ref_columns if c not in parent_schema.names()]
        if missing_ref:
            findings.append(_missing_reference(fk, schema_name, missing_ref))
            continue
        stats, orphans_of = _orphans(
            lf, local_schema, fk, parent_lf, parent_schema, branch
        )
        pending.append((fk, target_lf, stats, orphans_of, branch))
        if fk.every_parent:
            unheld.append((fk, _unheld(lf, local_schema, fk, parent_lf)))

    if pending:
        queries = [p[2] for p in pending] + [query for _, query in unheld]
        results = pl.collect_all(queries, **collect_kwargs)
        for (fk, target_lf, _, orphans_of, branch), stats in zip(
            pending, results, strict=False
        ):
            if stats["cnt"][0]:
                findings.append(_orphaned(fk, target_lf, stats, orphans_of, branch))
        for (fk, _), stats in zip(unheld, results[len(pending) :], strict=True):
            if stats["cnt"][0]:
                findings.append(_childless(fk, stats))
    return findings


def _unheld(
    lf: pl.LazyFrame,
    local_schema: pl.Schema,
    fk: ForeignKey,
    parent_lf: pl.LazyFrame,
) -> pl.LazyFrame:
    """The count, of how many, and samples of the parent keys no row of `lf`
    holds. The parent's are read at the local dtype, as `_orphans` reads
    them: one it cannot hold is null there, and so held by none."""
    names = [f"key_{i}" for i in range(len(fk.columns))]
    keys = [f"local_{i}" for i in range(len(fk.columns))]
    offered = (
        parent_lf.select(
            frames.column(c).alias(n)
            for c, n in zip(fk.ref_columns, names, strict=True)
        )
        .drop_nulls()
        .unique(maintain_order=True)
        .with_columns(
            frames.column(n).cast(local_schema[c], strict=False).alias(k)
            for n, k, c in zip(names, keys, fk.columns, strict=True)
        )
    )
    held = lf.select(
        frames.column(c).alias(k) for c, k in zip(fk.columns, keys, strict=True)
    ).unique()
    missing = offered.join(held, on=keys, how="anti", maintain_order="left")
    sampled = frames.column(names[0]) if len(names) == 1 else pl.struct(names)
    return missing.select(
        pl.len().alias("cnt"), sampled.head(MAX_SAMPLES).implode().alias("samples")
    )


def _childless(fk: ForeignKey, stats: pl.DataFrame) -> Finding:
    """The finding of a key that says `every_parent=True` and is not held by
    every one: a verdict on the whole frame, as no row of it is at fault."""
    count = int(stats["cnt"][0])
    samples: list[Any] = stats["samples"][0].to_list()
    if len(fk.columns) > 1:
        samples = [tuple(s.values()) for s in samples]
    return Finding(
        code="childless_parent",
        key=f"fk:{fk.name}:every_parent",
        message=(
            f"ForeignKey '{fk.name}' ({list(fk.columns)} -> "
            f"{fk.references}.{list(fk.ref_columns)}) says every parent has a "
            f"row, but {count} have none. Parents without one: {samples}"
        ),
        columns=tuple(fk.columns),
        samples=tuple(samples),
        details={
            "target": fk.references,
            "ref_columns": list(fk.ref_columns),
            "parents": count,
        },
    )


def _missing_reference(
    fk: ForeignKey, schema_name: str, missing_ref: list[str]
) -> Finding:
    return Finding(
        code="foreign_key",
        key=f"fk:{fk.name}",
        message=(
            f"ForeignKey '{fk.name}' on {schema_name!r} references columns "
            f"{missing_ref} not present in the referenced DataFrame"
        ),
        columns=tuple(fk.columns),
        details={"target": fk.references, "missing_ref_columns": missing_ref},
    )


def _orphans(
    lf: pl.LazyFrame,
    local_schema: pl.Schema,
    fk: ForeignKey,
    parent_lf: pl.LazyFrame,
    parent_schema: pl.Schema,
    branch: Branch | None = None,
) -> tuple[pl.LazyFrame, Orphans]:
    """The count and samples of `lf`'s rows whose key no parent row holds,
    as a query to collect, and the `Orphans` that locates them -- among a
    branch's rows alone, for a polymorphic key's."""
    local_cols, ref_cols = list(fk.columns), list(fk.ref_columns)
    key_expr = (
        frames.column(local_cols[0])
        if len(local_cols) == 1
        else pl.struct(frames.columns(local_cols))
    )
    present = (
        frames.column(local_cols[0]).is_not_null()
        if len(local_cols) == 1
        else pl.all_horizontal([frames.column(c).is_not_null() for c in local_cols])
    )
    if branch is not None:
        present = present & branch.rows()
    # A key may legitimately span dtypes -- a String column referencing
    # an Enum primary key, which declaration allows and generation
    # handles -- and a join across the two would raise instead. Casting
    # the *parent's* keys to the local dtype settles it without touching
    # the frame under validation, so `rows()` returns it as it was. A
    # parent value the local dtype cannot hold becomes null and matches
    # nothing, which is right: the column could never have held it.
    # Both sides join on keys renamed alike: a join takes its keys by
    # name or expression, and a column named as a pattern is neither
    # until it is renamed.
    taken = set(local_schema) | set(parent_schema)
    keys = []
    for _ in local_cols:
        keys.append(frames.fresh("__polspec_key", taken))
        taken.add(keys[-1])
    parent_keys = parent_lf.select(
        [
            (
                frames.column(ref_col).cast(local_schema[local_col], strict=False)
                if parent_schema[ref_col] != local_schema[local_col]
                else frames.column(ref_col)
            ).alias(key)
            for local_col, ref_col, key in zip(local_cols, ref_cols, keys, strict=True)
        ]
    ).unique()

    orphans_of = Orphans(present, parent_keys, tuple(local_cols), tuple(keys))
    read = [*local_cols, *([] if branch is None else [branch.key.on])]
    stats = orphans_of(lf.select(frames.columns(read))).select(
        pl.len().alias("cnt"),
        key_expr.unique(maintain_order=True)
        .head(MAX_SAMPLES)
        .implode()
        .alias("samples"),
    )
    return stats, orphans_of


def _orphaned(
    fk: ForeignKey,
    target_lf: pl.LazyFrame | None,
    stats: pl.DataFrame,
    orphans_of: Orphans,
    branch: Branch | None = None,
) -> Finding:
    count = stats["cnt"][0]
    raw_samples = stats["samples"][0]
    samples = list(raw_samples) if raw_samples is not None else []
    target_label = "self" if target_lf is None else fk.references
    local_cols, ref_cols = list(fk.columns), list(fk.ref_columns)
    if branch is not None:
        return Finding(
            code="foreign_key",
            key=f"fk:{fk.name}",
            message=(
                f"PolymorphicKey '{branch.key.name}' violated: {local_cols[0]} -> "
                f"{target_label}.{ref_cols[0]} ({branch.label()}): {count} "
                f"row(s) missing. Violating samples: {samples}"
            ),
            columns=(local_cols[0], branch.key.on),
            count=int(count),
            samples=tuple(samples),
            details={
                "target": target_label,
                "ref_columns": ref_cols,
                "key": branch.key.name,
                "on": branch.key.on,
                "value": branch.value,
            },
            _locate=orphans_of,
        )
    return Finding(
        code="foreign_key",
        key=f"fk:{fk.name}",
        message=(
            f"ForeignKey '{fk.name}' violated ({local_cols} -> "
            f"{target_label}.{ref_cols}): found {count} row(s) with no "
            f"matching parent record. Violating samples: {samples}"
        ),
        columns=tuple(local_cols),
        count=int(count),
        samples=tuple(samples),
        details={"target": target_label, "ref_columns": ref_cols},
        _locate=orphans_of,
    )


# ---------------------------------------------------------------------------
# Hierarchies -- pointer-chasing, so like foreign keys they run their own joins
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class _SingleParent(Constraint):
    """Every reference points at one parent, which is what makes the walk
    terminate at a single ultimate parent."""

    column: str
    code: FindingCode = "hierarchy_multi_parent"

    def involved(self) -> tuple[str, ...]:
        return (self.column,)

    def message(self, count: int, samples: list, stats: dict[str, list]) -> str:
        return (
            f"Column '{self.column}': the hierarchy gives each reference one "
            f"parent, but {count} row(s) repeat a reference that already has "
            f"one. Repeated samples: {samples}"
        )


@dataclass(kw_only=True)
class _Kind(Constraint):
    """Every child with children of its own is of the `internal` kind."""

    hierarchy: Hierarchy
    code: FindingCode = "hierarchy_kind"

    def involved(self) -> tuple[str, ...]:
        return self.hierarchy.columns

    def message(self, count: int, samples: list, stats: dict[str, list]) -> str:
        h = self.hierarchy
        return (
            f"Column '{h.kind}': a child with children of its own is "
            f"{h.internal!r}, but {count} row(s) whose {h.child} appears in "
            f"{h.parent} are another kind. Samples: {samples}"
        )

    def details(self, stats: dict[str, list]) -> dict[str, Any]:
        h = self.hierarchy
        return {
            "child": h.child,
            "parent": h.parent,
            "kind": h.kind,
            "internal": h.internal,
        }


def hierarchy_constraints(
    hierarchy: Hierarchy, df_col_names: Sequence[str]
) -> list[Constraint]:
    """The part of a hierarchy that fits the single aggregation pass."""
    if hierarchy.child not in df_col_names:
        return []
    column = frames.column(hierarchy.child)
    constraints: list[Constraint] = [
        _SingleParent(
            key=f"{hierarchy.child}__single_parent",
            mask=column.is_not_null() & column.is_duplicated(),
            suspect=repeated([column]),
            sample_expr=column,
            column=hierarchy.child,
        )
    ]
    kind = hierarchy.kind
    if kind is not None and all(c in df_col_names for c in hierarchy.columns):
        # A row pointing at itself is a self-reference, reported as one:
        # it gives its child no child of its own here.
        parent = frames.column(hierarchy.parent)
        parents = parent.filter(parent != column).implode()
        has_children = column.is_in(parents)
        internal = hierarchy.internal
        kinds = frames.column(kind)
        # A textual kind compares as text, so an Enum read back as a String
        # is the same kind.
        if isinstance(internal, str):
            kinds = kinds.cast(pl.String)
        constraints.append(
            _Kind(
                key=f"hierarchy:{kind}__kind",
                mask=has_children & kinds.ne_missing(pl.lit(internal)),
                sample_expr=column,
                hierarchy=hierarchy,
            )
        )
    return constraints


def _step(walk: pl.DataFrame, by: pl.DataFrame) -> pl.DataFrame:
    """`walk` advanced one hop along `by`, dropping a chain as it ends.

    One column pair throughout: `node` is where the walk started and `anc`
    where it has got to.

    Eager, and deliberately so. Advancing a *lazy* frame along itself nests
    that frame's own plan inside itself, so the doubling below would describe a
    query with two-to-the-rounds join nodes and spend half a minute planning a
    walk over fifty thousand rows. Collecting each round keeps the work
    proportional to the rows still walking, which is the point of the
    algorithm.
    """
    return walk.join(
        by.rename({"node": "_next", "anc": "_anc"}),
        left_on="anc",
        right_on="_next",
        how="inner",
    ).select("node", pl.col("_anc").alias("anc"))


def _deeper_than(edges: pl.DataFrame, hops: int) -> pl.Series:
    """The references whose chain of parents is longer than `hops` edges."""
    walk = edges
    for _ in range(hops):
        if walk.is_empty():
            break
        walk = _step(walk, edges)
    return walk["node"].unique()


def _endless(edges: pl.DataFrame, rounds: int) -> pl.Series:
    """The references whose chain never reaches an ultimate parent.

    Pointer doubling: each round carries `anc` twice as far up, so `rounds`
    of them cover a chain of two-to-the-rounds edges. A chain that reaches a
    root drops out along the way, and whatever outlasts any chain the frame
    could hold is exactly what loops -- a reference on a cycle, or one hanging
    below one.
    """
    ptr = edges
    for _ in range(rounds):
        if ptr.is_empty():
            break
        ptr = _step(ptr, ptr)
    return ptr["node"].unique()


def hierarchy_findings(
    lf: pl.LazyFrame,
    schema_name: str,
    hierarchy: Hierarchy,
    df_col_names: Sequence[str],
    collect_kwargs: dict[str, Any],
) -> list[Finding]:
    """Cycles and over-deep chains, each found by a bounded walk.

    Bounded is the point. The data this runs against is data someone generated
    *in order* to contain cycles, so a validator that walks until it reaches a
    root is a validator that hangs on its own test fixtures. Depth costs
    `max_depth` joins; the cycle check costs a logarithmic number, because
    pointer doubling covers a chain of length `n` in `log2(n)` steps.
    """
    child, parent = hierarchy.child, hierarchy.parent
    if not all(c in df_col_names for c in (child, parent)):
        return []  # reported through missing_cols instead

    edges = (
        lf.select(
            frames.column(child).alias("node"), frames.column(parent).alias("anc")
        )
        .filter(pl.col("node").is_not_null() & pl.col("anc").is_not_null())
        .collect(**collect_kwargs)
    )
    if edges.is_empty():
        return []
    rounds = max(1, math.ceil(math.log2(max(edges.height, 2))) + 1)

    endless = _endless(edges, rounds)
    deep = _deeper_than(edges, hierarchy.max_depth)
    # A reference in a cycle also outruns any depth, so it is reported once,
    # as the cycle it is. `implode` because comparing two Series of one dtype
    # with `is_in` is ambiguous and deprecated: the right-hand side has to say
    # it is one collection rather than a column of values to match row-wise.
    over_deep = deep.filter(~deep.is_in(endless.implode()))

    findings: list[Finding] = []
    for values, code, describe in (
        (endless, "hierarchy_cycle", _cycle_message),
        (over_deep, "hierarchy_depth", _depth_message),
    ):
        if values.is_empty():
            continue
        offenders = values.to_list()
        mask = frames.column(child).is_in(offenders)
        count = int(lf.select(mask.sum()).collect(**collect_kwargs).item())
        # The first in the frame's order, so a report reads the same each run.
        named = edges["node"].filter(edges["node"].is_in(values.implode()))
        samples = named.unique(maintain_order=True).head(MAX_SAMPLES).to_list()
        findings.append(
            Finding(
                code=code,  # type: ignore[arg-type]
                key=f"hierarchy:{code}",
                message=describe(schema_name, hierarchy, count, samples),
                columns=(child, parent),
                count=count,
                samples=tuple(samples),
                details={
                    "child": child,
                    "parent": parent,
                    "max_depth": hierarchy.max_depth,
                },
                _locate=RowsWhere(mask),
            )
        )
    return findings


def _cycle_message(
    schema_name: str, hierarchy: Hierarchy, count: int, samples: list
) -> str:
    return (
        f"Hierarchy on {schema_name!r} ({hierarchy.child} -> {hierarchy.parent}): "
        f"{count} row(s) never reach an ultimate parent, because their chain of "
        f"parents forms a loop. Walking them without a visited set will not "
        f"terminate. Samples: {samples}"
    )


def _depth_message(
    schema_name: str, hierarchy: Hierarchy, count: int, samples: list
) -> str:
    return (
        f"Hierarchy on {schema_name!r} ({hierarchy.child} -> {hierarchy.parent}): "
        f"{count} row(s) sit deeper than the declared max_depth of "
        f"{hierarchy.max_depth}. Samples: {samples}"
    )
