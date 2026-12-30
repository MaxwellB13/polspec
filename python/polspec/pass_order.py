"""The order the post-generation passes run in.

The engine fills every column independently; rules and foreign keys then
rewrite some of them. Which pass must run before which follows from what
each one reads and writes -- a rule keyed on a foreign-keyed column has to
see the parent's values, not the freely generated ones it replaced -- and
that ordering is what makes generated data satisfy the same declarations
validation checks it against.

The graph is decided by the spec alone, so a spec whose passes cannot be
ordered is rejected at declaration rather than silently generating data that
fails its own round-trip.

Internal: not part of the public API.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from polspec.errors import SpecError
from polspec.expr import root_names

if TYPE_CHECKING:
    from polspec.foreign_key import ForeignKey, PolymorphicKey
    from polspec.tablespec import TableSpec

# Claims about a column's values that a pass can leave untrue of the columns
# it writes: they describe the engine's draw, and the pass replaced it. Drift
# skips exactly these on exactly those columns. Each pass's set is measured,
# not assumed -- a foreign key keeps its column's null rate, a hierarchy does
# not.
WEIGHTS = "weights"
DISTRIBUTION = "distribution"
VALUES = "values"  # which declared values appear at all
NULL_RATE = "null_probability"
NAN_RATE = "nan_probability"


@dataclass(frozen=True, slots=True)
class Pass:
    """One rewrite of an already-generated frame.

    `key` identifies it (`rules:total`, `fk:fk_customer_id__Customers`),
    `label` names it in an error, and `reads`/`writes` are the columns it
    consumes and replaces. `overrides` are the claims about a written
    column's values the pass can leave untrue of it -- the ones drift does
    not hold that column to.

    A pass may list the same column in both. Reading what it writes is not a
    dependency on *itself* -- it reads that column's pre-pass values -- but it
    is a dependency on whatever else writes that column, which is exactly what
    a composite-key repair needs: it has to see the values the rules and
    foreign keys settled on.
    """

    key: str
    label: str
    writes: frozenset[str]
    reads: frozenset[str] = field(default_factory=frozenset)
    overrides: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "writes", frozenset(self.writes))
        object.__setattr__(self, "reads", frozenset(self.reads))
        object.__setattr__(self, "overrides", frozenset(self.overrides))


def passes_of(spec: TableSpec) -> list[Pass]:
    """Every post-generation pass `spec` implies, in declaration order.

    Column rules come first, then foreign keys, which is only the order they
    are declared in -- `order` decides the order they run in.
    """
    passes: list[Pass] = []
    for name, col in spec.columns.items():
        if not col.rules:
            continue
        reads = {n for rule in col.rules for n in root_names(rule.when)}
        # A rule's values replace the draw, NaN included; nulls are left
        # where they fell, but a rule choosing None writes more of them and
        # one with nullable=False takes them away.
        overrides = {WEIGHTS, DISTRIBUTION, VALUES, NAN_RATE}
        if any(rule.writes_nulls or not rule.nullable for rule in col.rules):
            overrides.add(NULL_RATE)
        passes.append(
            Pass(
                key=f"rules:{name}",
                label=f"the rules on {name!r}",
                writes=frozenset({name}),
                reads=frozenset(reads),
                overrides=frozenset(overrides),
            )
        )
    for name, col in spec.columns.items():
        if col.derive is None:
            continue
        passes.append(
            Pass(
                key=f"derive:{name}",
                label=f"the derivation of {name!r}",
                writes=frozenset({name}),
                reads=frozenset(root_names(col.derive)),
                # Its expression owns the column, nulls included.
                overrides=frozenset(
                    {WEIGHTS, DISTRIBUTION, VALUES, NULL_RATE, NAN_RATE}
                ),
            )
        )
    supplied = {fk.name for fk in hierarchy_keys(spec) if fk is not None}
    for fk in spec.foreign_keys:
        if fk.name in supplied:
            continue  # the hierarchy's pass writes its column from the parent
        # A key against another spec draws from that spec's frame, so it
        # reads nothing here; a self-referencing one reads this frame.
        reads = set(fk.ref_columns) if fk.references == "self" else set()
        passes.append(
            Pass(
                key=f"fk:{fk.name}",
                label=f"the foreign key {fk.name!r}",
                writes=frozenset(fk.columns),
                reads=frozenset(reads),
                # The parent's keys replace the draw; nulls are kept.
                overrides=frozenset({WEIGHTS, DISTRIBUTION, VALUES}),
            )
        )
    tree_key = hierarchy_polymorphic(spec)
    for key in spec.polymorphic_keys:
        if key is tree_key:
            continue  # the hierarchy's pass writes its column, by its kind
        # A key drawing each branch's rows distinct writes its `on` too, in
        # exact shares, to rank them; any other reads the `on` drawn.
        unique = ranks_branches(spec, key)
        passes.append(
            Pass(
                key=f"poly:{key.name}",
                label=f"the polymorphic key {key.name!r}",
                writes=frozenset({key.column, key.on} if unique else {key.column}),
                reads=frozenset() if unique else frozenset({key.on}),
                overrides=frozenset({WEIGHTS, DISTRIBUTION, VALUES}),
            )
        )
    if spec.hierarchy is not None:
        # It writes both columns from one pool of references and reads
        # nothing: whatever the engine put there independently cannot be a
        # hierarchy, so there is nothing to preserve.
        passes.append(
            Pass(
                key="hierarchy",
                label="the hierarchy",
                writes=frozenset(spec.hierarchy.columns),
                # It owns both columns outright, nulls included: a root's
                # parent is null however often the declaration says.
                overrides=frozenset({WEIGHTS, DISTRIBUTION, VALUES, NULL_RATE}),
            )
        )
    for index, group in enumerate(spec.unique_together):
        members = tuple(group)
        if any(spec.columns[m].unique for m in members):
            continue  # one distinct member already makes the combination distinct
        if keyed_apart(spec, members):
            continue  # a polymorphic key draws the pair distinct already
        passes.append(
            Pass(
                key=f"unique_together:{index}",
                label=f"the composite key {list(members)}",
                writes=rewritable_members(spec, members),
                reads=frozenset(members),
                # Resampling repeats away; a null member exempts its row, so
                # the repair leaves more of them than were drawn.
                overrides=frozenset({WEIGHTS, DISTRIBUTION, NULL_RATE}),
            )
        )
    return passes


def hierarchy_keys(spec: TableSpec) -> tuple[ForeignKey | None, ForeignKey | None]:
    """The foreign keys on `spec`'s hierarchy's parent and child columns,
    which supply its references (2.3): the hierarchy's pass writes those
    columns from the keys' parents, and the keys have no pass of their own.
    Either is None when that column has no key."""
    hierarchy = spec.hierarchy
    if hierarchy is None:
        return None, None
    by_column = {fk.columns[0]: fk for fk in spec.foreign_keys if len(fk.columns) == 1}
    return by_column.get(hierarchy.parent), by_column.get(hierarchy.child)


def hierarchy_polymorphic(spec: TableSpec) -> PolymorphicKey | None:
    """The `PolymorphicKey` on `spec`'s hierarchy's child column, keyed by
    its kind, which supplies the hierarchy's references (2.3): the leaves by
    their kind's branch, and the parent side from the internal branch."""
    hierarchy = spec.hierarchy
    if hierarchy is None:
        return None
    for key in spec.polymorphic_keys:
        if key.column == hierarchy.child:
            return key
    return None


def ranks_branches(spec: TableSpec, key: PolymorphicKey) -> bool:
    """Whether `key` draws each branch's rows without replacement: its
    column is unique, or `(on, column)` is a `__unique_together__` group --
    a row known by its kind and key together (2.3). Either way it writes
    `on` itself, in exact shares, to rank each branch's rows."""
    if spec.columns[key.column].unique:
        return True
    pair = {key.on, key.column}
    return any(set(group) == pair for group in spec.unique_together)


def keyed_apart(spec: TableSpec, members: Sequence[str]) -> bool:
    """Whether a `__unique_together__` group is distinct by construction: it
    holds a polymorphic key's `(on, column)`, which the key draws distinct
    (`ranks_branches`), so the group's own pass has nothing to repair."""
    tree_key = hierarchy_polymorphic(spec)
    return any(
        key is not tree_key
        and {key.on, key.column} <= set(members)
        and ranks_branches(spec, key)
        for key in spec.polymorphic_keys
    )


def rewritable_members(spec: TableSpec, members: Sequence[str]) -> frozenset[str]:
    """The columns of a composite key a repair may resample.

    A foreign-keyed column is off limits: replacing its value would break the
    referential integrity the key just established. So is a polymorphic
    key's `on`, which would move a row to a branch its key is not from.
    What is left is what the repair has to work with, and an empty set means
    it has nothing.
    """
    keyed = {column for fk in spec.foreign_keys for column in fk.columns}
    for key in spec.polymorphic_keys:
        keyed |= {key.column, key.on}
    return frozenset(m for m in members if m not in keyed)


def order(passes: list[Pass], spec_name: str) -> list[Pass]:
    """`passes` sorted so every pass runs after the ones it reads from.

    Ties keep declaration order, so the sequence is stable. A cycle -- two
    passes each waiting on what the other writes -- raises `SpecError`,
    because no order satisfies both and generated data would fail its own
    validation whichever way round they ran.
    """
    if len(passes) < 2:
        return list(passes)

    writer_of: dict[str, list[int]] = {}
    for index, p in enumerate(passes):
        for column in p.writes:
            writer_of.setdefault(column, []).append(index)

    # dependencies[i] is every pass i must wait for.
    dependencies = [
        {w for column in p.reads for w in writer_of.get(column, ()) if w != index}
        for index, p in enumerate(passes)
    ]

    ordered: list[Pass] = []
    done: set[int] = set()
    while len(ordered) < len(passes):
        ready = [
            index
            for index in range(len(passes))
            if index not in done and dependencies[index] <= done
        ]
        if not ready:
            stuck = sorted(
                passes[index].label for index in range(len(passes)) if index not in done
            )
            raise SpecError(
                f"Cannot order the generation passes on {spec_name}: "
                f"{', '.join(stuck)} each depend on a column another of them "
                "rewrites, so no order lets them all see their inputs. Break "
                "the cycle by keying one of them on a column that nothing else "
                "rewrites."
            )
        ordered.append(passes[ready[0]])
        done.add(ready[0])
    return ordered


def ordered_passes(spec: TableSpec) -> list[Pass]:
    """`spec`'s post-generation passes, in the order they must run."""
    return order(passes_of(spec), spec.name)
