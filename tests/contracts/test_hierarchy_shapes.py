"""A hierarchy's shape, over declarations nobody wrote down.

`features/test_hierarchy.py` holds the forest to its promises for a few
fixed declarations. This holds it to them for any: Hypothesis draws a
`Hierarchy` -- its depth, its branching or its roots, its layout, a string
or an integer reference -- a row count and a seed, and every frame must

- validate, with one parent per reference and a chain exactly `max_depth`
  long, none longer;
- hold exactly `roots` ultimate parents under the windowed layout (at most
  that many under the whole one, which picks them with replacement);
- stream as its whole frame, under the windowed layout, at any batch size;
- hold exactly the damage asked for, whole and streamed;
- with `levels` or `kind` (2.3), give each kind its exact share of the
  children without children, and every child with children `internal`;
- with a key on its parent column, or on both (2.3), take its parents --
  or all its references -- from the key's parent, and need no more of its
  keys than it says;
- with a polymorphic key on its child column (2.3), take each kind's
  leaves from that kind's table, and its parents from the internal kind's.

*Since 2.2; 2.1's windowed layout was checked on fixed declarations only.*
"""

from __future__ import annotations

import dataclasses
import os
import re

import polars as pl
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from polspec import (
    ColSpec,
    ForeignKey,
    GenerationError,
    Hierarchy,
    PolymorphicKey,
    TableSpec,
    generate,
    generate_batches,
    inspect,
    validate,
)

# A deep run's count for every property, as `test_properties.py` reads it.
DEEP_EXAMPLES = int(os.environ.get("POLSPEC_DEEP_EXAMPLES", "0"))


def _examples(usual: int) -> int:
    return DEEP_EXAMPLES or usual


SETTINGS = settings(
    max_examples=_examples(100),
    print_blob=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
_SEEDS = st.integers(0, 2**32)


@st.composite
def hierarchies(draw: st.DrawFn, layout: str | None = None) -> TableSpec:
    depth = draw(st.integers(1, 8))
    shape = draw(
        st.one_of(
            st.just({}),
            st.builds(lambda b: {"branching": b}, st.floats(1.0, 12.0)),
            st.builds(lambda r: {"roots": r}, st.integers(1, 60)),
        )
    )
    dtype = draw(st.sampled_from([pl.String, pl.Int64]))
    layout = layout or draw(st.sampled_from(["windowed", "whole"]))
    positional: dict = {}
    if layout == "windowed":
        # 2.3: shares per level, a kind column, both or neither.
        if draw(st.booleans()):
            raw = draw(st.lists(st.floats(0.05, 1.0), min_size=depth, max_size=depth))
            positional["levels"] = [r / sum(raw) for r in raw]
        if draw(st.booleans()):
            positional.update(kind="sort", internal="dir")
    hierarchy = Hierarchy(
        child="ref",
        parent="up",
        max_depth=depth,
        layout=layout,
        **shape,
        **positional,
    )
    weights = draw(st.lists(st.floats(0.0, 1.0), min_size=3, max_size=3))
    assume(sum(weights) > 0)
    return TableSpec(
        "Drawn",
        {
            "ref": ColSpec(dtype),
            "up": ColSpec(dtype),
            "tag": ColSpec(pl.Int16, nullable=True),
            "sort": ColSpec(
                pl.Enum(SORTS), choices=dict(zip(SORTS, weights, strict=True))
            ),
        },
        hierarchy=hierarchy,
    )


SORTS = ["dir", "file", "link"]


def _rows(spec: TableSpec) -> st.SearchStrategy[int]:
    """At least `max_depth` rows, which a hierarchy needs to reach its depth."""
    assert spec.hierarchy is not None
    return st.integers(spec.hierarchy.max_depth, 600)


def _too_few_for_roots(spec: TableSpec, n: int) -> bool:
    """Whether the windowed layout refuses `n` rows: a child for each root
    and a chain `max_depth` deep need `roots + max_depth - 1`."""
    h = spec.hierarchy
    assert h is not None
    return (
        h.layout == "windowed" and h.roots is not None and n < h.roots + h.max_depth - 1
    )


def _parents(frame: pl.DataFrame) -> dict:
    return dict(zip(frame["ref"].to_list(), frame["up"].to_list(), strict=True))


def _depth(parent_of: dict, ref, limit: int) -> int:
    hops = 0
    while ref in parent_of:
        ref, hops = parent_of[ref], hops + 1
        if hops > limit:
            return -1
    return hops


def _on_loops(parent_of: dict) -> set:
    """Every reference on a loop, not merely below one."""
    on_loop: set = set()
    for start in parent_of:
        seen: list = []
        node = start
        while node in parent_of and len(seen) <= len(parent_of):
            if node in seen:
                on_loop.update(seen[seen.index(node) :])
                break
            seen.append(node)
            node = parent_of[node]
    return on_loop


def _streamed(spec: TableSpec, n: int, seed: int, batch_size: int, **damage):
    parts = list(generate_batches(spec, n, batch_size=batch_size, seed=seed, **damage))
    return pl.concat(parts)


@SETTINGS
@given(data=st.data(), seed=_SEEDS)
def test_a_drawn_hierarchy_has_its_declared_shape(data, seed):
    spec = data.draw(hierarchies())
    hierarchy = spec.hierarchy
    assert hierarchy is not None
    n = data.draw(_rows(spec))
    if _too_few_for_roots(spec, n):
        with pytest.raises(GenerationError, match="declare fewer roots"):
            generate(spec, n, seed=seed)
        return
    frame = generate(spec, n, seed=seed)

    assert frame.height == n
    assert frame["ref"].n_unique() == n  # one parent per reference
    parent_of = _parents(frame)
    depths = [_depth(parent_of, ref, hierarchy.max_depth) for ref in parent_of]
    assert max(depths) == hierarchy.max_depth
    assert min(depths) >= 1

    roots = {p for p in frame["up"].to_list() if p not in parent_of}
    if hierarchy.roots is not None:
        if hierarchy.layout == "windowed":
            assert len(roots) == hierarchy.roots
        else:
            assert len(roots) <= hierarchy.roots
    if hierarchy.kind is not None:
        _assert_kinds_in_exact_shares(spec, frame)
    validate(spec, frame)


def _assert_kinds_in_exact_shares(spec: TableSpec, frame: pl.DataFrame) -> None:
    """Every child with children is `internal`; the others take each kind
    within one of its weight's share of them."""
    has_children = frame["ref"].is_in(frame["up"].implode())
    assert (frame.filter(has_children)["sort"] == "dir").all()
    leaves = frame.filter(~has_children)["sort"]
    weights = spec.columns["sort"].weights
    assert weights is not None
    for value, weight in zip(SORTS, weights, strict=True):
        share = leaves.len() * weight / sum(weights)
        assert abs((leaves == value).sum() - share) < 1, (value, share)


@SETTINGS
@given(data=st.data(), seed=_SEEDS, batch_size=st.integers(1, 200))
def test_a_drawn_windowed_hierarchy_streams_as_its_whole_frame(data, seed, batch_size):
    spec = data.draw(hierarchies(layout="windowed"))
    n = data.draw(_rows(spec))
    assume(not _too_few_for_roots(spec, n))
    whole = generate(spec, n, seed=seed)
    assert _streamed(spec, n, seed, batch_size).equals(whole)


@settings(SETTINGS, max_examples=_examples(80))
@given(
    data=st.data(),
    seed=_SEEDS,
    cycles=st.integers(0, 6),
    self_references=st.integers(0, 6),
    batch_size=st.integers(1, 200),
)
def test_a_drawn_hierarchy_holds_exactly_the_damage_asked_for(
    data, seed, cycles, self_references, batch_size
):
    spec = data.draw(hierarchies(layout="windowed"))
    hierarchy = spec.hierarchy
    assert hierarchy is not None
    assume(cycles == 0 or hierarchy.max_depth >= 2)
    n = data.draw(_rows(spec))
    assume(not _too_few_for_roots(spec, n))
    damage = {"cycles": cycles, "self_references": self_references}
    try:
        frame = generate(spec, n, seed=seed, **damage)
    except GenerationError as error:
        # Too few chains, or rows, for that much damage: a refusal that says
        # so, not a frame holding less than was asked for.
        assert "Could not build" in str(error) or "self-reference" in str(error)
        return

    assert frame.height == n
    selfs = frame.filter(pl.col("ref") == pl.col("up")).height
    assert selfs == self_references
    # A loop is min(3, max_depth - 1) hops closed into a ring; the self
    # references are loops of one.
    ring = min(3, hierarchy.max_depth - 1) + 1
    assert len(_on_loops(_parents(frame))) == cycles * ring + self_references
    if cycles or self_references:
        assert not inspect(spec, frame).passed
    else:
        validate(spec, frame)
    assert _streamed(spec, n, seed, batch_size, **damage).equals(frame)


# ---------------------------------------------------------------------------
# A hierarchy over another table (2.3): keys on its link columns
# ---------------------------------------------------------------------------

# The keyed table's keys sit apart from what the reference column draws by
# itself -- a pattern for a string, a range for an integer -- so a leaf
# drawn from the declaration is never mistaken for one of them.
_KEYS = {
    pl.String: ColSpec(pl.String, unique=True, pattern=r"K[0-9]{6}"),
    pl.Int64: ColSpec(pl.Int64, unique=True, bounds=(10**9, 2 * 10**9)),
}


@st.composite
def keyed_hierarchies(draw: st.DrawFn) -> tuple[TableSpec, str]:
    """A windowed hierarchy whose parent column -- or both columns -- is
    keyed to a table `Node`, and which of the two it is."""
    spec = draw(hierarchies(layout="windowed"))
    keyed = draw(st.sampled_from(["parent", "both"]))
    dtype = spec.columns["ref"].dtype
    node = TableSpec("Node", {"key": _KEYS[dtype]})
    keys = [ForeignKey("up", references=node, ref_columns="key")]
    if keyed == "both":
        keys.append(ForeignKey("ref", references=node, ref_columns="key"))
    return dataclasses.replace(spec, foreign_keys=tuple(keys)), keyed


@settings(SETTINGS, max_examples=_examples(80))
@given(
    data=st.data(),
    seed=_SEEDS,
    spare=st.integers(0, 40),
    batch_size=st.integers(1, 200),
)
def test_a_keyed_hierarchy_takes_its_references_from_the_key(
    data, seed, spare, batch_size
):
    """Every parent is a key of the parent table -- and, keyed both ways,
    every child too; the shape is the unkeyed one's; the keys are drawn
    without replacement, so a parent of exactly the keys needed is enough;
    and the frame streams as itself."""
    spec, keyed = data.draw(keyed_hierarchies())
    hierarchy = spec.hierarchy
    assert hierarchy is not None
    n = data.draw(_rows(spec))
    assume(not _too_few_for_roots(spec, n))
    # Too few keys is refused, naming how many; that many is then enough.
    with pytest.raises(GenerationError, match="distinct keys in all") as refused:
        generate(spec, n, seed=seed, references={"Node": _nodes(spec, 0)})
    counted = re.search(r"([\d,]+) distinct keys in all", str(refused.value))
    assert counted is not None
    needed = int(counted.group(1).replace(",", ""))
    nodes = _nodes(spec, needed + spare)
    references = {"Node": nodes}
    frame = generate(spec, n, seed=seed, references=references)

    assert frame.height == n
    assert frame["ref"].n_unique() == n
    keys = nodes["key"].implode()
    assert frame["up"].is_in(keys).all()
    has_children = frame["ref"].is_in(frame["up"].implode())
    if keyed == "both":
        assert frame["ref"].is_in(keys).all()
    else:
        assert frame.filter(has_children)["ref"].is_in(keys).all()
        if hierarchy.kind is not None:
            # A leaf of the internal kind is a parent-side key as well.
            internal = frame.filter(pl.col("sort") == "dir")
            assert internal["ref"].is_in(keys).all()
            assert not frame.filter(pl.col("sort") != "dir")["ref"].is_in(keys).any()
    parent_of = _parents(frame)
    depths = [_depth(parent_of, ref, hierarchy.max_depth) for ref in parent_of]
    assert max(depths) == hierarchy.max_depth
    if hierarchy.kind is not None:
        _assert_kinds_in_exact_shares(spec, frame)
    validate(spec, frame, references=references)
    streamed = generate_batches(
        spec, n, batch_size=batch_size, seed=seed, references=references
    )
    assert pl.concat(list(streamed)).equals(frame)


def _nodes(spec: TableSpec, rows: int) -> pl.DataFrame:
    """`rows` keys of the dtype `spec`'s references are."""
    dtype = spec.columns["ref"].dtype
    return generate(TableSpec("Node", {"key": _KEYS[dtype]}), rows, seed=rows)


# A polymorphic key on the child column, by the kind: a table a kind, each
# apart from the others and from what the column draws by itself.
_TABLES = {
    pl.String: {
        "Dir": ColSpec(pl.String, unique=True, pattern=r"K[0-9]{6}"),
        "File": ColSpec(pl.String, unique=True, pattern=r"M[0-9]{6}"),
        "Link": ColSpec(pl.String, unique=True, pattern=r"N[0-9]{6}"),
    },
    pl.Int64: {
        name: ColSpec(pl.Int64, unique=True, bounds=(low, low + 10**8))
        for name, low in (("Dir", 10**9), ("File", 3 * 10**9), ("Link", 5 * 10**9))
    },
}


@settings(SETTINGS, max_examples=_examples(80))
@given(
    data=st.data(),
    seed=_SEEDS,
    link=st.booleans(),
    parent_key=st.booleans(),
    batch_size=st.integers(1, 200),
)
def test_a_polymorphic_child_key_takes_each_kinds_leaves_from_its_table(
    data, seed, link, parent_key, batch_size
):
    """Each kind's nodes are its table's keys -- a link's the column's own
    when links are not modelled -- every parent a directory, the kinds in
    their exact shares, and the frame streams as itself."""
    drawn = data.draw(hierarchies(layout="windowed"))
    hierarchy = dataclasses.replace(drawn.hierarchy, kind="sort", internal="dir")
    dtype = drawn.columns["ref"].dtype
    n = data.draw(_rows(drawn))
    assume(
        not (
            hierarchy.roots is not None
            and n < hierarchy.roots + hierarchy.max_depth - 1
        )
    )
    tables = {
        name: generate(TableSpec(name, {"key": column}), 2 * n + 80, seed=len(name))
        for name, column in _TABLES[dtype].items()
    }
    targets = {
        "dir": ("Dir", "key"),
        "file": ("File", "key"),
        "link": ("Link", "key") if link else None,
    }
    keys: list = [PolymorphicKey("ref", on="sort", targets=targets)]
    if parent_key:
        keys.append(ForeignKey("up", references="Dir", ref_columns="key"))
    spec = TableSpec(
        "Drawn", dict(drawn.columns), hierarchy=hierarchy, foreign_keys=keys
    )
    frame = generate(spec, n, seed=seed, references=tables)

    assert frame["ref"].n_unique() == n
    assert frame["up"].drop_nulls().is_in(tables["Dir"]["key"].implode()).all()
    for kind, table in (("dir", "Dir"), ("file", "File"), ("link", "Link")):
        refs = frame.filter(pl.col("sort") == kind)["ref"]
        held = refs.is_in(tables[table]["key"].implode())
        assert held.all() if kind != "link" or link else not held.any(), kind
    _assert_kinds_in_exact_shares(spec, frame)
    validate(spec, frame, references=tables)
    streamed = generate_batches(
        spec, n, batch_size=batch_size, seed=seed, references=tables
    )
    assert pl.concat(list(streamed)).equals(frame)
