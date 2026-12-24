"""`Hierarchy` as a pass: the two link columns rewritten as a forest of the
declared shape, and -- when asked -- damaged on purpose with cycles and
self-references for a graph walk to fail against.

Two layouts draw the same shape. The windowed one (the default since 2.1,
`apply_windowed_hierarchy`) draws each row's place in the forest from its
position and the seed alone, so any window of rows is the whole frame's
slice there. The whole one (`apply_hierarchy`, 2.0's) builds the forest
over the whole frame from one generator, and generates 2.0's frame.

Internal: not part of the public API.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import random
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import polars as pl

from polspec import frames
from polspec._ffi import (
    column_plan,
    forest_kinds,
    forest_parents,
    forest_sides,
    forest_window,
    permuted_at,
)
from polspec._ffi import generate_dataframe as _generate_dataframe
from polspec.errors import GenerationError
from polspec.generation.engine import domain_of, generate_random, unique_at
from polspec.generation.seeds import pass_seed
from polspec.hierarchy import Hierarchy

if TYPE_CHECKING:
    from polspec.spec import ColSpec


# How far up from a leaf a cycle reaches before closing. Three hops makes a
# loop long enough that a resolver cannot pass it by testing `child == parent`,
# and short enough to fit inside a shallow `max_depth`.
_CYCLE_HOPS = 3


# Candidate leaves tried per cycle before giving up. Cycles must not overlap,
# or the count returned would not be the count asked for.
_CYCLE_ATTEMPTS = 32


def _effective_branching(hierarchy: Hierarchy, n: int) -> float:
    """The mean children per reference this declaration implies for `n` rows.

    Given directly, or solved for when `roots` was fixed instead: the two
    are tied by `n = roots * (b + b**2 + ... + b**max_depth)`, which rises
    monotonically in `b`, so a bisection settles it.
    """
    if hierarchy.branching is not None:
        return hierarchy.branching
    if hierarchy.roots is None:
        return 3.0
    if hierarchy.max_depth == 1:
        return n / hierarchy.roots
    low, high = 1.0, max(2.0, float(n))
    for _ in range(60):
        mid = (low + high) / 2
        if hierarchy.roots * _geometric_sum(mid, hierarchy.max_depth) < n:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _geometric_sum(branching: float, depth: int) -> float:
    """`b + b**2 + ... + b**depth`, the references one root implies."""
    if math.isclose(branching, 1.0):
        return float(depth)
    return branching * (branching**depth - 1) / (branching - 1)


def _level_sizes(
    hierarchy: Hierarchy, n: int, *, room_for_roots: bool = False
) -> list[int]:
    """How many references sit at each level `1..max_depth`, summing to `n`.

    Sized in a geometric progression so the result looks like a tree rather
    than a caterpillar, then adjusted so every level holds at least one
    reference -- which is what guarantees a chain of exactly `max_depth`.

    `room_for_roots` (the windowed layout) gives level 1 at least `roots`
    references, so every root has a child: with `roots * max_depth > n` the
    progression is flat and level 1 would hold fewer. A frame with too few
    rows for both is refused. *Since 2.2; 2.1 gave such a frame fewer roots
    than declared.*
    """
    depth = hierarchy.max_depth
    if n < depth:
        raise GenerationError(
            f"A hierarchy of max_depth={depth} needs at least {depth} row(s) to "
            f"reach that depth, and {n} were asked for. Generate more rows, or "
            "declare a shallower max_depth."
        )
    if hierarchy.levels is not None:
        sizes = _shared_sizes(hierarchy.levels, n)
    else:
        branching = _effective_branching(hierarchy, n)
        weights = [branching**k for k in range(1, depth + 1)]
        total = sum(weights)
        sizes = [max(1, int(n * w / total)) for w in weights]

        # Rounding and the floor of one leave the total adrift; settle the
        # difference at the widest level, where one reference either way is
        # least visible in the shape.
        while sum(sizes) > n:
            widest = sizes.index(max(sizes))
            if sizes[widest] == 1:
                break  # every level is minimal; `n >= depth` guarantees this fits
            sizes[widest] -= 1
        if sum(sizes) < n:
            sizes[sizes.index(max(sizes))] += n - sum(sizes)
    roots = hierarchy.roots
    if room_for_roots and roots is not None and sizes[0] < roots:
        if n < roots + depth - 1:
            raise GenerationError(
                f"A hierarchy of roots={roots} and max_depth={depth} needs at "
                f"least {roots + depth - 1} row(s): a child for each root, and "
                f"a chain {depth} deep. {n} were asked for. Generate more rows, "
                "or declare fewer roots."
            )
        # Take the shortfall from the widest of the other levels, one at a
        # time, so the rest keeps as near the progression as it can.
        while sizes[0] < roots:
            widest = max(range(1, depth), key=lambda k: sizes[k])
            sizes[widest] -= 1
            sizes[0] += 1
    return sizes


def exact_counts(shares: Sequence[float], total: int) -> list[int]:
    """`total` split in proportion to `shares`, exactly: each its floor,
    and what the floors leave one each to the largest remainders, the
    earlier first on a tie."""
    whole = sum(shares)
    raw = [total * share / whole for share in shares]
    counts = [math.floor(r) for r in raw]
    by_remainder = sorted(range(len(raw)), key=lambda i: (counts[i] - raw[i], i))
    for i in by_remainder[: total - sum(counts)]:
        counts[i] += 1
    return counts


def _shared_sizes(shares: Sequence[float], n: int) -> list[int]:
    """`levels`' sizes: `n` rows in exact shares, each level at least one
    row -- what a level lifted to one takes from the widest of the others."""
    sizes = [max(1, count) for count in exact_counts(shares, n)]
    while sum(sizes) > n:
        sizes[sizes.index(max(sizes))] -= 1
    return sizes


def _internal_counts(
    hierarchy: Hierarchy, n: int, sizes: list[int], roots: int
) -> list[int]:
    """How many of each level's first slots have children, but the last
    level's, which has none: `ceil(size of the level below / branching)`,
    and no more than the level holds. `branching` is the declared one, or
    -- with `roots` fixed instead -- level 1's children per root."""
    if hierarchy.branching is not None:
        branching = hierarchy.branching
    elif hierarchy.roots is not None:
        branching = max(1.0, sizes[0] / roots)
    else:
        branching = 3.0
    return [
        max(1, min(sizes[k - 1], math.ceil(sizes[k] / branching)))
        for k in range(1, len(sizes))
    ]


def _root_count(hierarchy: Hierarchy, n: int, level_sizes: list[int]) -> int:
    """How many ultimate parents the shape implies."""
    if hierarchy.roots is not None:
        return hierarchy.roots
    branching = _effective_branching(hierarchy, n)
    return max(1, round(level_sizes[0] / branching))


def _reference_pool(spec: ColSpec, name: str, count: int, seed: int) -> pl.Series:
    """`count` distinct references, drawn from the child column's declaration.

    The column's own dtype, `string_length` and `choices` decide what a
    reference looks like, so a spec that pins its references to a list of real
    identifiers gets those. Anything describing how often a value *recurs* is
    dropped: these are drawn without replacement, so each appears once.
    """
    pool_spec = dataclasses.replace(
        spec,
        unique=True,
        nullable=False,
        null_probability=0.0,
        _weights=None,
        distribution=None,
        distribution_params=None,
        rules=(),
        validators=(),
    )
    return generate_random({name: pool_spec}, count, seed)[name]


def _random_indices(domain_size: int, count: int, seed: int) -> pl.Series:
    """`count` indices into a domain of `domain_size`, drawn with replacement.

    Through the same engine path a `ColRule` uses to pick from `choices`, so
    one million parents are chosen in Rust rather than in a Python loop.
    """
    plan = column_plan("__idx", "index", n_categories=domain_size)
    return _generate_dataframe([plan], count, seed)["__idx"]


def _cycle_edits(
    levels: list[pl.Series],
    parent_index: list[pl.Series],
    offsets: list[int],
    count: int,
    rng: random.Random,
) -> tuple[list[int], list, set[int]]:
    """Which rows to repoint, and at what, to close `count` chains into loops.

    Picks a leaf, walks up a few hops to an ancestor, and points that
    ancestor's parent back down at the leaf. Everything between the two is
    then a loop, with the ancestor's remaining subtree hanging off it -- a
    resolver that fails to notice will circle forever.

    A cycle crosses levels, so it cannot be expressed in the index-per-level
    form the tree is built in: the walk up is done on indices, and the edit
    comes back as a row position and the value to write there.

    Ancestors are kept distinct, so no two loops share an edge and the caller
    gets exactly the number it asked for. The third value is every row on a
    loop, which a self-reference must leave alone.
    """
    depth = len(parent_index)
    if depth < 2:
        raise GenerationError(
            "cycles= needs a hierarchy of max_depth 2 or more: at max_depth 1 "
            "every row already points straight at an ultimate parent, and the "
            "only loop available is a self-reference. Use self_references=."
        )
    # An ancestor needs a row of its own to repoint, so it cannot be a root:
    # keep it at level 1 or below.
    hops = min(_CYCLE_HOPS, depth - 1)
    ancestor_level = depth - hops
    leaves = levels[depth]

    claimed: set[int] = set()
    rows: list[int] = []
    values: list = []
    on_loops: set[int] = set()
    for _ in range(count * _CYCLE_ATTEMPTS):
        if len(rows) == count:
            break
        leaf = rng.randrange(len(leaves))
        node = leaf
        # Block `j` of the edge frame holds the children of level `j + 1`.
        path = [offsets[depth - 1] + leaf]
        for level in range(depth - 1, ancestor_level - 1, -1):
            node = int(parent_index[level][node])
            path.append(offsets[level - 1] + node)
        if node in claimed:
            continue
        claimed.add(node)
        on_loops.update(path)
        # Block `j` of the edge frame holds the children of level `j + 1`, so
        # the ancestor's own row sits in the block one above its level.
        rows.append(offsets[ancestor_level - 1] + node)
        values.append(leaves[leaf])

    if len(rows) < count:
        raise GenerationError(
            f"Could not build {count} non-overlapping cycle(s): only "
            f"{len(rows)} found a chain of their own. Generate more rows, or "
            "ask for fewer cycles."
        )
    return rows, values, on_loops


def apply_hierarchy(
    df: pl.DataFrame,
    columns: dict[str, ColSpec],
    hierarchy: Hierarchy,
    seed: int | None,
    *,
    cycles: int = 0,
    self_references: int = 0,
) -> pl.DataFrame:
    """Rewrites the child and parent columns as a forest of the declared depth.

    Both columns are overwritten outright: whatever the engine generated for
    them independently cannot be a hierarchy, and the references have to come
    from one pool for the two columns to join at all.
    """
    n = df.height
    if n == 0:
        return df

    rng = random.Random(seed)
    child, parent = hierarchy.child, hierarchy.parent

    sizes = _level_sizes(hierarchy, n)
    n_roots = _root_count(hierarchy, n, sizes)
    pool = _reference_pool(columns[child], child, n_roots + n, rng.randrange(2**63))

    # Level 0 is the ultimate parents; levels 1.. are everything with a row.
    levels: list[pl.Series] = [pool.slice(0, n_roots)]
    offset = n_roots
    for size in sizes:
        levels.append(pool.slice(offset, size))
        offset += size

    # A parent per reference, as an index into the level above.
    parent_index = [
        _random_indices(len(levels[k - 1]), len(levels[k]), rng.randrange(2**63))
        for k in range(1, len(levels))
    ]

    edges = pl.concat(
        [
            pl.DataFrame(
                {
                    child: levels[k + 1],
                    parent: levels[k].gather(parent_index[k]),
                }
            )
            for k in range(len(parent_index))
        ]
    )

    if cycles:
        # Row positions are block offsets into the frame as just concatenated,
        # so the edits land before anything reorders it.
        offsets: list[int] = []
        running = 0
        for size in sizes:
            offsets.append(running)
            running += size
        rows, values, on_loops = _cycle_edits(
            levels, parent_index, offsets, cycles, rng
        )
        edges = edges.with_columns(
            frames.plain(edges[parent])
            .scatter(pl.Series(rows, dtype=pl.UInt32), pl.Series(values))
            .alias(parent)
        )
    else:
        on_loops = set()

    # Nothing downstream should be able to depend on the frame arriving
    # grouped by level.
    shuffle_seed = rng.randrange(2**32)
    edges = edges.with_columns(
        pl.int_range(0, pl.len(), dtype=pl.UInt32).alias("__before")
    ).sample(n=edges.height, shuffle=True, seed=shuffle_seed)
    on_loop = edges["__before"].is_in(
        pl.Series(sorted(on_loops), dtype=pl.UInt32).implode()
    )
    edges = edges.drop("__before")

    if self_references:
        if self_references > edges.height - len(on_loops):
            raise GenerationError(
                f"Asked for {self_references} self-reference(s) in a hierarchy "
                f"of {edges.height} row(s)"
                + (f", {len(on_loops)} of them on cycles." if on_loops else ".")
            )
        # The frame has just been shuffled, so the leading rows are an
        # arbitrary sample of it. A row on a loop is passed over: pointing it
        # at itself would open that loop. *Since 2.2; before, a
        # self-reference could break a cycle, leaving fewer than asked for.*
        rows = (
            pl.int_range(0, edges.height, dtype=pl.UInt32, eager=True)
            .filter(~on_loop)
            .head(self_references)
        )
        edges = edges.with_columns(
            frames.plain(edges[parent])
            .scatter(rows, frames.plain(edges[child]).gather(rows))
            .alias(parent)
        )

    return df.with_columns(edges[child].alias(child), edges[parent].alias(parent))


# ---------------------------------------------------------------------------
# The windowed layout
# ---------------------------------------------------------------------------
#
# Slots `0..n-1` number the forest's edges level by level, as the whole
# layout's frame stacks them before its shuffle; references `0..roots+n-1`
# number the ultimate parents and then one reference per slot. Every choice
# is a function of the seed and a position, so a window computes its own
# rows and nothing else:
#
# - the level sizes depend on `n` and the declaration alone (`_level_sizes`);
# - row `i` holds slot `perm(i)`, `perm` a keyed permutation of the slots;
# - a slot's parent is a uniform pick, keyed by the slot, in the level above;
# - a reference's value is the child column's unique draw at its index.


def _windowed_pool_spec(spec: ColSpec) -> ColSpec:
    """The child column as its references are drawn: `_reference_pool`'s
    spec, and no NaN either, since each reference is read at its index."""
    return dataclasses.replace(
        spec,
        unique=True,
        nullable=False,
        null_probability=0.0,
        nan_probability=0.0,
        _weights=None,
        distribution=None,
        distribution_params=None,
        rules=(),
        validators=(),
    )


@dataclasses.dataclass(frozen=True)
class Supplied:
    """A foreign key supplying a hierarchy's references: its name, for an
    error, and the distinct keys its parent offers, in the order they
    first occur (`parent_keys_of`). `label` names it in an error when it
    is not a foreign key of its own -- a polymorphic key's branch (2.3)."""

    name: str
    values: pl.Series
    label: str | None = None

    @property
    def called(self) -> str:
        return self.label if self.label is not None else f"ForeignKey {self.name!r}"


class _Layout:
    """The forest's levels over `n` slots, and the keyed choices on them.
    `positional` fixes which slots have children (2.3): asked for by
    `levels` or `kind`, or by a key on either link column."""

    def __init__(
        self, hierarchy: Hierarchy, n: int, seed: int, *, positional: bool = False
    ) -> None:
        self.sizes = _level_sizes(hierarchy, n, room_for_roots=True)
        self.roots = _root_count(hierarchy, n, self.sizes)
        self.starts = [0]
        for size in self.sizes[:-1]:
            self.starts.append(self.starts[-1] + size)
        self._ends = pl.Series(
            [start + size for start, size in zip(self.starts, self.sizes, strict=True)],
            dtype=pl.UInt64,
        )
        # Each level's count of slots with children, but the last's: fixed
        # by position (2.3) when the declaration asks, and empty for 2.2's
        # layout, where a slot past level 1 picks anywhere above.
        self.internal = (
            _internal_counts(hierarchy, n, self.sizes, self.roots)
            if positional or hierarchy.positional
            else []
        )
        self.n = n
        self.rows_key = pass_seed(seed, "rows")
        self.parent_key = pass_seed(seed, "parents")

    def parent_refs(self, slots: pl.Series) -> pl.Series:
        """Each slot's parent, as a reference index: a root's for a slot at
        level 1 -- the first `roots` of them one root each, so every root
        has a child -- and a reference one level up otherwise, picked with
        replacement by the slot and the seed alone; among the level's
        internal slots, the first of the level below one each, when they
        are fixed."""
        return forest_parents(
            self.parent_key, slots, self.sizes, self.roots, self.internal
        )

    def window(self, start: int, m: int) -> pl.Series:
        """Rows `[start, start + m)`: each row's child reference index, then
        each row's parent -- `roots` plus its slot, and `parent_refs` of
        that slot -- as one run of `2 * m`."""
        return forest_window(
            self.rows_key,
            self.parent_key,
            self.sizes,
            self.roots,
            self.internal,
            start,
            m,
        )


@dataclasses.dataclass(frozen=True)
class _KindPlan:
    """A kind column's values, the exact count of each over the slots
    without children, and which value is `internal`."""

    domain: pl.Series
    counts: list[int]
    internal: int


def _kind_plan(layout: _Layout, hierarchy: Hierarchy, spec: ColSpec) -> _KindPlan:
    domain = domain_of(spec)
    if domain is None:  # the spec refuses a kind column without one
        raise GenerationError(f"Hierarchy.kind {hierarchy.kind!r} has no values")
    weights = spec.weights
    if weights is None or len(weights) != domain.len():
        weights = (1.0,) * domain.len()
    leaves = layout.n - sum(layout.internal)
    return _KindPlan(
        domain,
        exact_counts(weights, leaves),
        domain.to_list().index(hierarchy.internal),
    )


def _kinds(layout: _Layout, plan: _KindPlan, slots: pl.Series, seed: int) -> pl.Series:
    """Each slot's kind: `internal` for one with children, and for any
    other the kind column's values in exact shares of its weights over all
    the frame's slots without children, one's from its rank among them
    through a keyed permutation -- so a window takes the kinds the whole
    frame gives its slots."""
    index = forest_kinds(
        pass_seed(seed, "kind"),
        slots,
        layout.sizes,
        layout.internal,
        plan.counts,
        plan.internal,
    )
    return plan.domain.gather(index)


def _keyed(
    supplied: Supplied, needed: int, seed: int, ranks: pl.Series, what: str
) -> pl.Series:
    """`supplied`'s keys at `ranks`, dense ranks among `needed`: a keyed
    permutation of all the parent's keys, so distinct ranks take distinct
    keys, and a window the keys the whole frame takes there. A parent with
    fewer than `needed` keys is refused, whichever window asks."""
    have = supplied.values.len()
    if have < needed:
        raise GenerationError(
            f"{supplied.called} supplies the hierarchy's {what} "
            f"{needed:,} distinct keys in all, and its parent offers {have:,}. "
            "Generate more parent rows, or fewer of these."
        )
    if ranks.len() * 2 < needed:
        return supplied.values.gather(permuted_at(have, seed, ranks))
    # More ranks than half the keys needed, as a whole frame asks for: map
    # every rank once and gather -- a parent's rank repeats once a child.
    every = pl.int_range(0, needed, dtype=pl.UInt64, eager=True)
    return supplied.values.gather(permuted_at(have, seed, every)).gather(ranks)


def _windowed_cycle_edits(
    layout: _Layout, count: int, seed: int
) -> tuple[dict[int, int], set[int]]:
    """`_cycle_edits` on the windowed layout: which slots to repoint, and at
    which reference, to close `count` chains into loops.

    A function of the seed alone, so every window computes the same set and
    applies the edits that land in its rows. The candidates are leaves in a
    keyed order; each walks up the same hops `_cycle_edits` walks, and the
    first `count` with an ancestor of their own are kept. The second value
    is every slot on a loop, which a self-reference must leave alone.
    """
    depth = len(layout.sizes)
    if depth < 2:
        raise GenerationError(
            "cycles= needs a hierarchy of max_depth 2 or more: at max_depth 1 "
            "every row already points straight at an ultimate parent, and the "
            "only loop available is a self-reference. Use self_references=."
        )
    hops = min(_CYCLE_HOPS, depth - 1)
    n_leaves = layout.sizes[-1]
    attempts = min(n_leaves, count * _CYCLE_ATTEMPTS)
    order = pl.int_range(0, attempts, dtype=pl.UInt64, eager=True)
    leaves = permuted_at(n_leaves, pass_seed(seed, "cycles"), order) + layout.starts[-1]
    node = leaves
    path = [leaves]
    for _ in range(hops):
        # An ancestor is at level 1 or below, so every hop lands on a slot.
        node = layout.parent_refs(node) - layout.roots
        path.append(node)
    claimed: dict[int, int] = {}
    on_loops: set[int] = set()
    for walk in zip(*(p.to_list() for p in path), strict=True):
        leaf, ancestor = walk[0], walk[-1]
        if ancestor not in claimed:
            claimed[ancestor] = layout.roots + leaf
            on_loops.update(walk)
            if len(claimed) == count:
                return claimed, on_loops
    raise GenerationError(
        f"Could not build {count} non-overlapping cycle(s): only "
        f"{len(claimed)} found a chain of their own. Generate more rows, or "
        "ask for fewer cycles."
    )


@functools.lru_cache(maxsize=32)
def _damage_for(
    hierarchy: Hierarchy,
    n: int,
    seed: int,
    cycles: int,
    self_references: int,
    positional: bool,
) -> tuple[dict[int, int], frozenset[int]]:
    """The windowed damage of one frame, computed once however many windows
    ask -- both are functions of these alone, and a stream asks for them in
    every batch: `_windowed_cycle_edits`, and the rows that point at
    themselves.

    Those rows are the frame's first, as the whole layout's leading rows
    after its shuffle are, passing over any whose slot is on a loop:
    pointing it at itself would open that loop. *Since 2.2; 2.1 could
    break a cycle so, leaving fewer than asked for.*
    """
    layout = _Layout(hierarchy, n, seed, positional=positional)
    if cycles:
        edits, on_loops = _windowed_cycle_edits(layout, cycles, seed)
    else:
        edits, on_loops = {}, set()
    if not self_references:
        return edits, frozenset()
    if self_references > n - len(on_loops):
        raise GenerationError(
            f"Asked for {self_references} self-reference(s) in a hierarchy "
            f"of {n} row(s)"
            + (f", {len(on_loops)} of them on cycles." if on_loops else ".")
        )
    # Each slot on a loop passes over at most one row, so the first
    # `self_references + len(on_loops)` rows hold enough.
    rows = pl.int_range(0, self_references + len(on_loops), dtype=pl.UInt64, eager=True)
    if on_loops:
        slots = permuted_at(n, layout.rows_key, rows)
        rows = rows.filter(
            ~slots.is_in(pl.Series(sorted(on_loops), dtype=pl.UInt64).implode())
        )
    return edits, frozenset(rows.head(self_references).to_list())


def _references(
    name: str, pool: ColSpec, seed: int, indices: pl.Series, size: int
) -> pl.Series:
    """The pool's references at `indices`, of a pool of `size`: `unique_at`
    -- or, when the indices outnumber half the pool, the pool drawn whole
    in order and gathered, the same values at a fraction of the cost. Not
    for strings, whose gather costs more than the draws it saves."""
    if indices.len() * 2 < size or pool.dtype in (pl.String, pl.Binary):
        return unique_at(name, pool, seed, indices)
    whole = generate_random({name: pool}, size, seed)[name]
    return whole.gather(indices)


def _leaf_references(
    child: str,
    pool: ColSpec,
    pool_seed: int,
    on_leaf: pl.Series,
    base: int,
    size: int,
    plan: _KindPlan | None,
    branch_keys: Mapping[Any, Supplied],
    keys_seed: int,
    dtype: pl.DataType,
) -> pl.Series:
    """The leaves' references at `on_leaf`, their ranks among the leaves:
    the child column's declaration at `base` past them -- or, with a
    polymorphic key on the child column (2.3), a kind's leaves from its
    branch's target, by their rank among that kind's, through a keyed
    permutation of its keys. A kind whose branch supplies nothing falls
    back to the declaration."""
    if not branch_keys or plan is None:
        return _references(child, pool, pool_seed, on_leaf + base, size).cast(dtype)
    # `forest_sides` ranks a leaf by its kind's draw, the internal kind's
    # run passed over: the other kinds' runs, end to end.
    kinds = plan.domain.to_list()
    others = [i for i in range(len(kinds)) if i != plan.internal]
    counts = [plan.counts[i] for i in others]
    ends, running = [], 0
    for count in counts:
        running += count
        ends.append(running)
    ends_s = pl.Series(ends, dtype=pl.UInt64)
    bucket = ends_s.search_sorted(on_leaf, side="right")
    ranks = on_leaf - (ends_s - pl.Series(counts, dtype=pl.UInt64)).gather(bucket)
    out = pl.repeat(None, on_leaf.len(), dtype=dtype, eager=True)
    keyed = [at for at, i in enumerate(others) if kinds[i] in branch_keys]
    loose = ~bucket.is_in(pl.Series(keyed, dtype=bucket.dtype).implode())
    if loose.any():
        drawn = _references(child, pool, pool_seed, on_leaf.filter(loose) + base, size)
        out = out.scatter(loose.arg_true(), drawn.cast(dtype))
    for at in keyed:
        value = kinds[others[at]]
        supplied = branch_keys[value]
        have = supplied.values.len()
        if have < counts[at]:
            raise GenerationError(
                f"{supplied.called} supplies the hierarchy's {counts[at]:,} "
                f"nodes of kind {value!r} without children, distinct keys in "
                f"all, and its table offers {have:,}. Generate more of its "
                "rows, or fewer of these."
            )
        hit = bucket == at
        if not hit.any():
            continue
        seed = pass_seed(keys_seed, f"branch:{value!r}")
        picks = permuted_at(have, seed, ranks.filter(hit))
        values = frames.plain(supplied.values.gather(picks)).cast(dtype)
        out = out.scatter(hit.arg_true(), values)
    return out


def apply_windowed_hierarchy(
    df: pl.DataFrame,
    columns: dict[str, ColSpec],
    hierarchy: Hierarchy,
    seed: int,
    *,
    frame_rows: int,
    row_offset: int = 0,
    cycles: int = 0,
    self_references: int = 0,
    keyed: bool = False,
    parent_keys: Supplied | None = None,
    child_keys: Supplied | None = None,
    branch_keys: Mapping[Any, Supplied] | None = None,
) -> pl.DataFrame:
    """Rewrites the child and parent columns of rows `[row_offset, row_offset
    + df.height)` as the forest of the declared depth that a frame of
    `frame_rows` rows holds there.

    `keyed` is a foreign key on either link column, which fixes the layout
    by position as `levels` and `kind` do; `parent_keys` and `child_keys`
    are those keys' parents, when given (2.3). A child key's parent
    supplies every reference -- a parent key, if any, points at the same
    column. A parent key's alone supplies the roots and the nodes with
    column, and the other leaves
    are drawn from the child column's declaration.

    `branch_keys` are a polymorphic key's on the child column, by kind
    (2.3): each kind's leaves come from its branch's target, and the parent
    side from `parent_keys` -- the parent key's, or the internal kind's
    branch's -- or, with neither, the declaration.

    Each row's place in the forest -- its slot, its parent, both references
    -- is drawn from its position and `seed` alone, so any window is the
    whole frame's slice, and the shape is `apply_hierarchy`'s: the same
    level sizes, a parent picked uniformly in the level above, one chain of
    exactly `max_depth`. Damage is a function of the seed too, so every
    window applies the part of it that lands in its rows.
    """
    m = df.height
    if m == 0:
        return df
    n = frame_rows
    child, parent = hierarchy.child, hierarchy.parent
    positional = keyed or hierarchy.positional
    layout = _Layout(hierarchy, n, seed, positional=positional)
    pool = _windowed_pool_spec(columns[child])
    pool_seed = pass_seed(seed, "pool")
    plan = (
        None
        if hierarchy.kind is None
        else _kind_plan(layout, hierarchy, columns[hierarchy.kind])
    )
    branch_keys = branch_keys or {}
    if branch_keys and (cycles or self_references):
        raise GenerationError(
            "cycles= and self_references= point a parent at a node without "
            f"children, and a polymorphic key on {child!r} draws such a node "
            "from the table its kind names, not the parent's. Generate "
            "without the damage."
        )
    if child_keys is None and parent_keys is not None and (cycles or self_references):
        raise GenerationError(
            "cycles= and self_references= point a parent at a node without "
            f"children, which ForeignKey {parent_keys.name!r} cannot supply: its "
            "parent holds the nodes with children, and the other nodes are drawn "
            f"from the declaration of {child!r}. Key {child!r} to the same column "
            "as well, or generate without the damage."
        )
    parent_side = layout.roots + sum(layout.internal)
    if plan is not None:
        parent_side += plan.counts[plan.internal]
    # The whole frame's references must fit the child column's space, not
    # only this window's: the last one is drawn first, so the refusal is the
    # same whichever window asks.
    from_column = 0 if child_keys is not None else layout.roots + n
    if child_keys is None and parent_keys is not None:
        from_column -= parent_side
    if from_column:
        last = pl.Series([from_column - 1], dtype=pl.UInt64)
        unique_at(child, pool, pool_seed, last)

    indices = layout.window(row_offset, m)

    if cycles or self_references:
        rows = pl.int_range(row_offset, row_offset + m, dtype=pl.UInt64, eager=True)
        children, parents = indices.slice(0, m), indices.slice(m, m)
        slots = children - layout.roots
        edits, pointed = _damage_for(
            hierarchy, n, seed, cycles, self_references, positional
        )
        if edits:
            keys = pl.Series(list(edits), dtype=pl.UInt64)
            hit = slots.is_in(keys.implode())
            if hit.any():
                values = pl.Series(list(edits.values()), dtype=pl.UInt64)
                repointed = slots.filter(hit).replace_strict(keys, values)
                parents = parents.scatter(hit.arg_true(), repointed)
        if pointed:
            hit = rows.is_in(pl.Series(sorted(pointed), dtype=pl.UInt64).implode())
            if hit.any():
                parents = parents.scatter(hit.arg_true(), children.filter(hit))
        indices = pl.concat([children, parents])

    keys_seed = pass_seed(seed, "keys")
    if child_keys is not None:
        refs = _keyed(
            child_keys,
            layout.roots + n,
            keys_seed,
            indices,
            f"references -- {layout.roots:,} roots and a node a row --",
        )
        refs = frames.plain(refs).cast(df.schema[child])
    elif parent_keys is not None or branch_keys:
        on_parent, on_leaf, order = forest_sides(
            pass_seed(seed, "kind"),
            indices,
            layout.sizes,
            layout.roots,
            layout.internal,
            [] if plan is None else plan.counts,
            0 if plan is None else plan.internal,
        )
        empty = "" if plan is None else f", {plan.counts[plan.internal]:,} empty"
        if parent_keys is not None:
            parents = _keyed(
                parent_keys,
                parent_side,
                keys_seed,
                on_parent,
                f"parents -- {layout.roots:,} roots, {sum(layout.internal):,} "
                f"nodes with children{empty} --",
            )
            base = 0
        else:
            # The declaration's first `parent_side` references, and the
            # leaves it draws after them.
            parents = _references(child, pool, pool_seed, on_parent, from_column)
            base = parent_side
        parents = frames.plain(parents).cast(df.schema[child])
        leaves = _leaf_references(
            child,
            pool,
            pool_seed,
            on_leaf,
            base,
            from_column,
            plan,
            branch_keys,
            keys_seed,
            df.schema[child],
        )
        refs = pl.concat([parents, leaves.alias(parents.name)]).gather(order)
    else:
        refs = _references(child, pool, pool_seed, indices, layout.roots + n)
    written = [refs.slice(0, m).alias(child), refs.slice(m, m).alias(parent)]
    if plan is not None:
        slots = indices.slice(0, m) - layout.roots
        written.append(_kinds(layout, plan, slots, seed).alias(str(hierarchy.kind)))
    return df.with_columns(written)
