"""`Hierarchy`: a link table whose shape is declared rather than left to chance.

A self-referencing `ForeignKey` fills a column with values that exist and
promises nothing about the result -- see the boundary tests in
`test_roundtrip.py`. `Hierarchy` promises the shape: one parent per reference,
a bounded depth, and no cycles unless the caller asks for some.

The tests below check both halves of that. The forest is what generation is
for, and the faults are what the fixtures are for: a resolver that walks
parents without a visited set does not fail on a cycle, it runs forever, so
there has to be a way to build one on purpose.
"""

import itertools

import polars as pl
import pytest
from polspec import (
    ColRule,
    ColSpec,
    ForeignKey,
    FrameSpec,
    GenerationError,
    Hierarchy,
    SpecError,
    col,
)

ROWS = 5_000
SEED = 11
DEPTH = 5


class Links(FrameSpec):
    PARENT_REF = ColSpec(pl.String)
    CHILD_REF = ColSpec(pl.String)
    __hierarchy__ = Hierarchy(child="CHILD_REF", parent="PARENT_REF", max_depth=DEPTH)


def parent_map(df: pl.DataFrame) -> dict:
    return dict(
        zip(
            df["CHILD_REF"].to_list(),
            df["PARENT_REF"].to_list(),
            strict=True,
        )
    )


def depth_of(parent_of: dict, start, limit: int = 200) -> int:
    """Hops from `start` to its ultimate parent, or -1 if it never gets there."""
    node, hops = start, 0
    while node in parent_of:
        node = parent_of[node]
        hops += 1
        if hops > limit:
            return -1
    return hops


def cycle_nodes(parent_of: dict) -> set:
    """Every reference that sits on a loop (not merely below one)."""
    on_loop: set = set()
    for start in parent_of:
        seen: list = []
        node = start
        while node in parent_of:
            if node in seen:
                on_loop.update(seen[seen.index(node) :])
                break
            seen.append(node)
            node = parent_of[node]
            if len(seen) > 200:
                break
    return on_loop


# ---------------------------------------------------------------------------
# The forest
# ---------------------------------------------------------------------------


def test_every_reference_has_exactly_one_parent():
    """What makes "the ultimate parent" a single value rather than a set."""
    df = Links.generate(ROWS, seed=SEED)
    assert df.height == ROWS
    assert df["CHILD_REF"].n_unique() == ROWS


def test_every_chain_terminates_at_an_ultimate_parent():
    """No dangling reference, and nothing that walks forever."""
    df = Links.generate(ROWS, seed=SEED)
    parent_of = parent_map(df)
    children = set(df["CHILD_REF"].to_list())
    roots = {p for p in df["PARENT_REF"].to_list() if p not in children}

    assert roots, "there must be at least one ultimate parent"
    assert not roots & children, "an ultimate parent has no parent of its own"
    # -1 is `depth_of` giving up, which is what a loop or a dangling parent
    # would look like from here.
    assert all(depth_of(parent_of, c) > 0 for c in children)


def test_depth_reaches_max_depth_and_never_exceeds_it():
    """A ceiling nothing reaches would stop testing the boundary silently."""
    parent_of = parent_map(Links.generate(ROWS, seed=SEED))
    depths = [depth_of(parent_of, c) for c in parent_of]
    assert max(depths) == DEPTH
    assert min(depths) >= 1


def test_the_frame_is_not_ordered_by_depth():
    """Nothing downstream should be able to lean on the build order."""
    df = Links.generate(ROWS, seed=SEED)
    parent_of = parent_map(df)
    depths = [depth_of(parent_of, c) for c in df["CHILD_REF"].to_list()]
    assert depths != sorted(depths)


def test_a_clean_hierarchy_validates():
    df = Links.generate(ROWS, seed=SEED)
    assert Links.inspect(df).passed
    Links.validate(df)


def test_the_same_seed_gives_the_same_frame():
    a = Links.generate(ROWS, seed=SEED)
    b = Links.generate(ROWS, seed=SEED)
    assert a.equals(b)
    assert not a.equals(Links.generate(ROWS, seed=SEED + 1))


def test_roots_pins_the_number_of_ultimate_parents():
    class Pinned(FrameSpec):
        up = ColSpec(pl.String)
        down = ColSpec(pl.String)
        __hierarchy__ = Hierarchy(child="down", parent="up", max_depth=3, roots=7)

    df = Pinned.generate(2_000, seed=SEED)
    children = set(df["down"].to_list())
    roots = {p for p in df["up"].to_list() if p not in children}
    assert len(roots) == 7


def test_max_depth_of_one_is_a_flat_table():
    class Flat(FrameSpec):
        up = ColSpec(pl.String)
        down = ColSpec(pl.String)
        __hierarchy__ = Hierarchy(child="down", parent="up", max_depth=1)

    parent_of = parent_map(
        Flat.generate(500, seed=SEED).rename({"down": "CHILD_REF", "up": "PARENT_REF"})
    )
    assert {depth_of(parent_of, c) for c in parent_of} == {1}


def test_zero_rows():
    assert Links.generate(0, seed=SEED).height == 0


def test_too_few_rows_to_reach_the_depth_is_refused():
    with pytest.raises(GenerationError, match="at least 5 row"):
        Links.generate(3, seed=SEED)


# ---------------------------------------------------------------------------
# Faults, which are the point of the fixtures
# ---------------------------------------------------------------------------


def test_cycles_makes_exactly_the_number_asked_for():
    clean = parent_map(Links.generate(ROWS, seed=SEED))
    assert cycle_nodes(clean) == set()

    broken = parent_map(Links.generate(ROWS, seed=SEED, cycles=4))
    loops = cycle_nodes(broken)
    # Four loops, none sharing a reference with another.
    assert len(loops) == 4 * 4


def test_self_references_makes_exactly_the_number_asked_for():
    df = Links.generate(ROWS, seed=SEED, self_references=6)
    same = df.filter(pl.col("CHILD_REF") == pl.col("PARENT_REF"))
    assert same.height == 6


def test_faults_keep_the_row_count():
    assert Links.generate(ROWS, seed=SEED, cycles=3, self_references=2).height == ROWS


def test_validate_reports_injected_cycles():
    df = Links.generate(ROWS, seed=SEED, cycles=3)
    report = Links.inspect(df)
    assert not report.passed
    finding = report.by_code("hierarchy_cycle")[0]
    # Every row that never reaches an ultimate parent, which includes the rows
    # hanging below a loop -- they do not terminate either.
    assert finding.count >= 3 * 4
    assert report.rows(finding).collect().height == finding.count


def test_validate_reports_injected_self_references():
    df = Links.generate(ROWS, seed=SEED, self_references=5)
    report = Links.inspect(df)
    assert not report.passed
    assert report.by_code("hierarchy_cycle")


def test_faults_need_a_hierarchy_to_damage():
    class Plain(FrameSpec):
        a = ColSpec(pl.String)

    with pytest.raises(SpecError, match="declares no __hierarchy__"):
        Plain.generate(10, seed=SEED, cycles=1)


def test_cycles_need_room_to_close():
    class Flat(FrameSpec):
        up = ColSpec(pl.String)
        down = ColSpec(pl.String)
        __hierarchy__ = Hierarchy(child="down", parent="up", max_depth=1)

    with pytest.raises(GenerationError, match="max_depth 2 or more"):
        Flat.generate(500, seed=SEED, cycles=1)


def test_negative_faults_are_refused():
    with pytest.raises(ValueError, match=">= 0"):
        Links.generate(100, seed=SEED, cycles=-1)


# ---------------------------------------------------------------------------
# Validation of data polspec did not generate
# ---------------------------------------------------------------------------


class Chain(FrameSpec):
    PARENT = ColSpec(pl.String)
    CHILD = ColSpec(pl.String)
    __hierarchy__ = Hierarchy(child="CHILD", parent="PARENT", max_depth=3)


def test_a_chain_deeper_than_declared_is_reported():
    nodes = [f"n{i}" for i in range(7)]
    deep = pl.DataFrame({"PARENT": nodes[:-1], "CHILD": nodes[1:]})
    report = Chain.inspect(deep)
    finding = report.by_code("hierarchy_depth")[0]
    assert finding.count == 3  # the rows at depth 4, 5 and 6
    assert not report.by_code("hierarchy_cycle")


def test_a_reference_with_two_parents_is_reported():
    multi = pl.DataFrame({"PARENT": ["a", "b"], "CHILD": ["c", "c"]})
    report = Chain.inspect(multi)
    assert report.by_code("hierarchy_multi_parent")[0].count == 2


def test_validating_a_cycle_terminates():
    """The load-bearing one.

    These fixtures exist to be walked by code that might loop forever on them,
    and a validator that walked until it reached a root would be the first
    such casualty. Both checks are bounded, so this returns rather than hangs
    -- a test that fails by timing out rather than by asserting.
    """
    cyclic = pl.DataFrame({"PARENT": ["b", "c", "a"], "CHILD": ["a", "b", "c"]})
    report = Chain.inspect(cyclic)
    assert report.by_code("hierarchy_cycle")[0].count == 3


def test_a_shallow_frame_produces_no_findings():
    ok = pl.DataFrame({"PARENT": ["r", "r", "a"], "CHILD": ["a", "b", "c"]})
    assert Chain.inspect(ok).passed


def test_the_check_can_be_switched_off():
    cyclic = pl.DataFrame({"PARENT": ["b", "c", "a"], "CHILD": ["a", "b", "c"]})
    assert Chain.inspect(cyclic, hierarchy=False).passed


# ---------------------------------------------------------------------------
# Declaration-time refusals
# ---------------------------------------------------------------------------


def test_one_column_cannot_be_both_ends():
    with pytest.raises(SpecError, match="two columns"):
        Hierarchy(child="a", parent="a")


def test_branching_and_roots_are_mutually_exclusive():
    with pytest.raises(SpecError, match="not both"):
        Hierarchy(child="a", parent="b", branching=2.0, roots=5)


def test_max_depth_must_be_positive():
    with pytest.raises(SpecError, match="at least 1"):
        Hierarchy(child="a", parent="b", max_depth=0)


def test_unknown_columns_are_refused():
    with pytest.raises(SpecError, match="unknown column 'nope'"):

        class Bad(FrameSpec):
            a = ColSpec(pl.String)
            __hierarchy__ = Hierarchy(child="nope", parent="a")


def test_incompatible_dtypes_are_refused():
    with pytest.raises(SpecError, match="dtype-compatible"):

        class Bad(FrameSpec):
            up = ColSpec(pl.Int64)
            down = ColSpec(pl.String)
            __hierarchy__ = Hierarchy(child="down", parent="up")


def test_a_rule_on_a_link_column_is_refused():
    """Both write the column, and whichever ran second would undo the other."""
    with pytest.raises(SpecError, match="carries rules and is part of the hierarchy"):

        class Bad(FrameSpec):
            up = ColSpec(pl.String)
            down = ColSpec(
                pl.String,
                choices=["x", "y"],
                rules=(ColRule(when=col("up") == "a", choices=["x"]),),
            )
            __hierarchy__ = Hierarchy(child="down", parent="up")


def test_a_key_into_the_specs_own_rows_on_a_link_column_is_refused():
    with pytest.raises(SpecError, match="this spec's own rows"):

        class Bad(FrameSpec):
            up = ColSpec(pl.String)
            down = ColSpec(pl.String)
            __hierarchy__ = Hierarchy(child="down", parent="up")
            __foreign_keys__ = [ForeignKey("down", references="self", ref_columns="up")]


def test_a_unique_parent_column_is_refused():
    """A reference with two children appears in the parent column twice."""
    with pytest.raises(SpecError, match="more than one child"):

        class Bad(FrameSpec):
            up = ColSpec(pl.String, unique=True)
            down = ColSpec(pl.String)
            __hierarchy__ = Hierarchy(child="down", parent="up")


# ---------------------------------------------------------------------------
# It is a property of the whole frame, so the streaming verbs refuse it
# ---------------------------------------------------------------------------


class WholeLinks(Links):
    __hierarchy__ = Hierarchy(
        child="CHILD_REF", parent="PARENT_REF", max_depth=5, layout="whole"
    )


class IntLinks(FrameSpec):
    node = ColSpec(pl.Int64, unique=True)
    up = ColSpec(pl.Int64, nullable=True)
    __hierarchy__ = Hierarchy(child="node", parent="up", max_depth=5)


@pytest.mark.parametrize("spec", [Links, IntLinks], ids=["strings", "integers"])
@pytest.mark.parametrize("batch_size", [1, 77, 1_000, 2_600, 5_000])
def test_a_hierarchy_streams_as_its_whole_frame(spec, batch_size):
    """2.1: the windowed layout, the default, draws each row's place in the
    forest from its position alone, so every batch is `generate()`'s rows --
    whether a batch reads its references one by one or, holding more than
    half the frame, gathers them from the whole pool (2.3)."""
    whole = spec.generate(5_000, seed=SEED)
    batches = spec.generate_batches(5_000, batch_size=batch_size, seed=SEED)
    assert pl.concat(list(batches)).equals(whole)
    assert spec.scan(5_000, seed=SEED, batch_size=batch_size).collect().equals(whole)


def test_a_sunk_hierarchy_is_its_whole_frame(tmp_path):
    whole = Links.generate(3_000, seed=SEED)
    Links.sink_parquet(tmp_path / "out.parquet", 3_000, seed=SEED, batch_size=700)
    assert pl.read_parquet(tmp_path / "out.parquet").equals(whole)


def test_a_projected_scan_holds_the_column_the_frame_holds():
    whole = Links.generate(2_000, seed=SEED)
    parents = Links.scan(2_000, seed=SEED, batch_size=300).select("PARENT_REF")
    assert parents.collect().to_series().equals(whole["PARENT_REF"])


def test_the_whole_layout_is_refused_by_every_stream(tmp_path):
    """`layout="whole"` is 2.0's builder, over the whole frame at once."""
    with pytest.raises(SpecError, match="layout='whole', which generate_batches"):
        list(WholeLinks.generate_batches(100, batch_size=10, seed=SEED))
    with pytest.raises(SpecError, match="layout='whole', which a sink"):
        WholeLinks.sink_parquet(tmp_path / "out.parquet", 100, seed=SEED)
    with pytest.raises(SpecError, match="layout='whole', which scan"):
        WholeLinks.scan(100, seed=SEED)


@pytest.mark.parametrize(("depth", "roots", "n"), [(2, 60, 100), (8, 20, 40)])
def test_roots_are_exact_when_the_levels_would_be_flat(depth, roots, n):
    """2.2: with `roots * max_depth > n` the levels are flat, and 2.1 gave
    level 1 fewer references than roots -- so fewer roots had a child, and
    fewer were in the data. Level 1 now holds every root's child."""

    class Few(FrameSpec):
        up = ColSpec(pl.String)
        down = ColSpec(pl.String)
        __hierarchy__ = Hierarchy(
            child="down", parent="up", max_depth=depth, roots=roots
        )

    frame = Few.generate(n, seed=SEED)
    children = set(frame["down"].to_list())
    assert len({p for p in frame["up"].to_list() if p not in children}) == roots
    Few.validate(frame)


def test_too_few_rows_for_every_root_is_refused():
    class Crowded(FrameSpec):
        up = ColSpec(pl.String)
        down = ColSpec(pl.String)
        __hierarchy__ = Hierarchy(child="down", parent="up", max_depth=3, roots=10)

    with pytest.raises(GenerationError, match="needs at least 12 row"):
        Crowded.generate(11, seed=SEED)
    assert Crowded.generate(12, seed=SEED).height == 12


@pytest.mark.parametrize("layout", ["windowed", "whole"])
def test_a_self_reference_never_opens_a_cycle(layout):
    """2.2: a self-reference could land on a row of a cycle, pointing it at
    itself and opening that loop, so the frame held fewer cycles than asked
    for. Both damages are now exact together."""

    class Shallow(FrameSpec):
        PARENT_REF = ColSpec(pl.String)
        CHILD_REF = ColSpec(pl.String)
        __hierarchy__ = Hierarchy(
            child="CHILD_REF", parent="PARENT_REF", max_depth=2, layout=layout
        )

    for seed in range(40):
        parent_of = parent_map(
            Shallow.generate(60, seed=seed, cycles=8, self_references=6)
        )
        assert sum(c == p for c, p in parent_of.items()) == 6
        assert len(cycle_nodes(parent_of)) == 8 * 2 + 6


@pytest.mark.parametrize("layout", ["windowed", "whole"])
def test_both_layouts_draw_the_declared_shape(layout):
    """The same level sizes and roots, a chain of exactly `max_depth` and none
    longer, one parent per child, every parent a reference or a root."""

    class Tree(FrameSpec):
        ref = ColSpec(pl.Int64)
        up = ColSpec(pl.Int64)
        __hierarchy__ = Hierarchy(
            child="ref", parent="up", max_depth=4, roots=25, layout=layout
        )

    frame = Tree.generate(4_000, seed=SEED)
    assert frame["ref"].n_unique() == 4_000
    parent_of = dict(zip(frame["ref"].to_list(), frame["up"].to_list(), strict=True))
    roots = {p for p in frame["up"].to_list() if p not in parent_of}
    # The windowed layout gives every root a child, so exactly `roots` are
    # in the data; 2.0's whole layout picks roots with replacement, and a
    # root no reference picked is not there at all.
    if layout == "windowed":
        assert len(roots) == 25
    else:
        assert len(roots) <= 25

    def depth(ref):
        hops = 0
        while ref in parent_of:
            ref, hops = parent_of[ref], hops + 1
        return hops

    assert max(depth(r) for r in parent_of) == 4
    Tree.validate(frame)


def test_both_layouts_put_as_many_references_at_each_depth():
    """The level sizes come from `n` and the declaration alone, so the two
    layouts' forests hold the same number of references at every depth --
    the branching declared, laid out the same way."""

    def depths(layout):
        class Wide(FrameSpec):
            ref = ColSpec(pl.String)
            up = ColSpec(pl.String)
            __hierarchy__ = Hierarchy(
                child="ref", parent="up", max_depth=3, branching=4.0, layout=layout
            )

        frame = Wide.generate(20_000, seed=SEED)
        parent_of = dict(
            zip(frame["ref"].to_list(), frame["up"].to_list(), strict=True)
        )
        counts: dict[int, int] = {}
        for ref in parent_of:
            hops, node = 0, ref
            while node in parent_of:
                node, hops = parent_of[node], hops + 1
            counts[hops] = counts.get(hops, 0) + 1
        return counts

    assert depths("windowed") == depths("whole")


@pytest.mark.parametrize("batch_size", [1, 77, 1_000])
def test_damage_streams_as_the_whole_damaged_frame(batch_size):
    """2.1: `cycles=` and `self_references=` on every streaming verb. The
    edits are drawn from the seed alone, so each batch holds the damage the
    whole frame holds there, and the counts are exact however it is split."""
    broken = Links.generate(ROWS, seed=SEED, cycles=4, self_references=3)
    batches = Links.generate_batches(
        ROWS, batch_size=batch_size, seed=SEED, cycles=4, self_references=3
    )
    streamed = pl.concat(list(batches))
    assert streamed.equals(broken)
    lf = Links.scan(ROWS, seed=SEED, batch_size=batch_size, cycles=4, self_references=3)
    assert lf.collect().equals(broken)
    # Four loops of four, and each self-reference a loop of one.
    assert len(cycle_nodes(parent_map(streamed))) == 4 * 4 + 3
    same = streamed.filter(pl.col("CHILD_REF") == pl.col("PARENT_REF"))
    assert same.height == 3


def test_a_sunk_damaged_hierarchy_is_reported_by_validation(tmp_path):
    path = tmp_path / "broken.parquet"
    Links.sink_parquet(path, ROWS, seed=SEED, batch_size=500, cycles=3)
    frame = pl.read_parquet(path)
    assert frame.equals(Links.generate(ROWS, seed=SEED, cycles=3))
    report = Links.inspect(frame)
    assert report.by_code("hierarchy_cycle")[0].count >= 3 * 4


def test_streaming_damage_needs_a_hierarchy_to_damage():
    class Plain(FrameSpec):
        a = ColSpec(pl.Int64)

    with pytest.raises(SpecError, match="declares no __hierarchy__"):
        list(Plain.generate_batches(10, batch_size=5, seed=SEED, cycles=1))
    with pytest.raises(SpecError, match="declares no __hierarchy__"):
        Plain.scan(10, seed=SEED, self_references=1)


@pytest.mark.parametrize("rows", [1, 5, 4_097])
def test_a_scans_head_is_the_whole_frames_first_rows(rows):
    """A `head` reads fewer rows than the frame holds; the forest is laid out
    over all of them, so its first rows are `generate()`'s."""
    whole = Links.generate(10_000, seed=SEED)
    assert Links.scan(10_000, seed=SEED).head(rows).collect().equals(whole.head(rows))


# ---------------------------------------------------------------------------
# Structural operations carry it, or drop it deliberately
# ---------------------------------------------------------------------------


def test_rename_rewrites_the_declaration():
    renamed = Links.spec.rename({"CHILD_REF": "child_ref"})
    assert renamed.hierarchy.child == "child_ref"
    assert renamed.hierarchy.parent == "PARENT_REF"
    assert FrameSpec.from_spec(renamed).generate(200, seed=SEED).height == 200


def test_dropping_a_link_column_drops_the_hierarchy():
    """A hierarchy over a column that no longer exists is not a hierarchy."""
    assert Links.spec.drop("CHILD_REF").hierarchy is None


def test_selecting_both_columns_keeps_it():
    kept = Links.spec.select("PARENT_REF", "CHILD_REF")
    assert kept.hierarchy == Links.spec.hierarchy


def test_yaml_round_trip(tmp_path):
    path = tmp_path / "links.yaml"
    Links.to_yaml(path)
    assert FrameSpec.from_yaml(path).spec.hierarchy == Links.spec.hierarchy


# ---------------------------------------------------------------------------
# Which children have children, fixed by position: levels= and kind= (2.3)
# ---------------------------------------------------------------------------


class Store(FrameSpec):
    """A file store: folders hold documents, images and other folders."""

    folder_id = ColSpec(pl.String)
    item_kind = ColSpec(
        pl.Enum(["document", "image", "folder"]),
        choices={"document": 0.80, "image": 0.18, "folder": 0.02},
    )
    item_id = ColSpec(pl.String, unique=True)
    __hierarchy__ = Hierarchy(
        child="item_id",
        parent="folder_id",
        max_depth=4,
        kind="item_kind",
        internal="folder",
        levels=[0.90, 0.07, 0.02, 0.01],
    )


STORE_ROWS = 10_000


def _has_children(df: pl.DataFrame, child: str, parent: str) -> pl.Series:
    return df[child].is_in(df[parent].implode())


def _depth_counts(df: pl.DataFrame, child: str, parent: str) -> list[int]:
    parent_of = dict(zip(df[child].to_list(), df[parent].to_list(), strict=True))
    depths = pl.Series("depth", [depth_of(parent_of, ref) for ref in parent_of])
    return depths.value_counts().sort("depth")["count"].to_list()


def test_levels_set_the_rows_at_each_depth_exactly():
    df = Store.generate(STORE_ROWS, seed=SEED)
    assert _depth_counts(df, "item_id", "folder_id") == [9_000, 700, 200, 100]


def test_the_children_with_children_are_fixed_by_branching():
    """Each level's first `ceil(size below / branching)` slots have a child,
    and no other slot does: 700, 200 and 100 rows below at the default
    branching of 3 make 234 + 67 + 34 children with children, and the 9,000
    rows of level 1 sit under 3,000 roots."""
    df = Store.generate(STORE_ROWS, seed=SEED)
    assert _has_children(df, "item_id", "folder_id").sum() == 234 + 67 + 34
    roots = set(df["folder_id"]) - set(df["item_id"])
    assert len(roots) == 3_000


def test_every_child_with_children_is_internal():
    df = Store.generate(STORE_ROWS, seed=SEED)
    internal = df.filter(_has_children(df, "item_id", "folder_id"))
    assert (internal["item_kind"] == "folder").all()
    Store.validate(df)


def test_the_other_children_take_the_kinds_in_exact_shares():
    """9,665 children without children, in shares of 0.80, 0.18 and 0.02 --
    7,732, 1,739.7 and 193.3, the one row the floors leave going to the
    largest remainder -- and every folder with children besides."""
    df = Store.generate(STORE_ROWS, seed=SEED)
    counts = dict(df["item_kind"].value_counts().iter_rows())
    assert counts == {"document": 7_732, "image": 1_740, "folder": 193 + 335}


def test_a_child_with_children_of_another_kind_is_reported():
    df = Store.generate(STORE_ROWS, seed=SEED)
    has_children = _has_children(df, "item_id", "folder_id")
    damaged = df.with_columns(
        pl.when(has_children)
        .then(pl.lit("image"))
        .otherwise(pl.col("item_kind"))
        .cast(df["item_kind"].dtype)
        .alias("item_kind")
    )
    report = Store.inspect(damaged)
    (finding,) = report.by_code("hierarchy_kind")
    assert finding.count == has_children.sum()
    assert finding.columns == ("item_id", "folder_id", "item_kind")
    assert report.rows(finding).collect().height == finding.count


def test_a_kind_read_back_as_text_is_the_same_kind():
    df = Store.generate(STORE_ROWS, seed=SEED)
    assert Store.inspect(df.with_columns(pl.col("item_kind").cast(pl.String))).passed


def test_a_self_reference_is_not_a_kind_finding():
    """A row pointing at itself is reported as the self-reference it is,
    not as a document with a child."""
    df = Store.generate(STORE_ROWS, seed=SEED, self_references=4)
    report = Store.inspect(df)
    assert report.by_code("hierarchy_cycle")
    assert not report.by_code("hierarchy_kind")


@pytest.mark.parametrize("batch_size", [1, 77, 2_600, 10_000])
def test_a_positional_hierarchy_streams_as_its_whole_frame(batch_size):
    whole = Store.generate(STORE_ROWS, seed=SEED, cycles=2, self_references=3)
    batches = Store.generate_batches(
        STORE_ROWS, batch_size=batch_size, seed=SEED, cycles=2, self_references=3
    )
    assert pl.concat(list(batches)).equals(whole)


def test_levels_alone_fix_the_layout_without_a_kind():
    class Tree(FrameSpec):
        node = ColSpec(pl.Int64, unique=True)
        up = ColSpec(pl.Int64)
        __hierarchy__ = Hierarchy(
            child="node",
            parent="up",
            max_depth=3,
            branching=2.0,
            levels=[0.5, 0.3, 0.2],
        )

    df = Tree.generate(1_000, seed=SEED)
    assert _depth_counts(df, "node", "up") == [500, 300, 200]
    # ceil(300 / 2) + ceil(200 / 2) children with children, under 250 roots.
    assert _has_children(df, "node", "up").sum() == 150 + 100
    assert len(set(df["up"]) - set(df["node"])) == 250
    Tree.validate(df)


def test_roots_beside_levels_are_exact():
    class Tree(FrameSpec):
        node = ColSpec(pl.Int64, unique=True)
        up = ColSpec(pl.Int64)
        __hierarchy__ = Hierarchy(
            child="node", parent="up", max_depth=2, roots=40, levels=[0.8, 0.2]
        )

    df = Tree.generate(1_000, seed=SEED)
    assert len(set(df["up"]) - set(df["node"])) == 40
    # Level 1's 800 children over 40 roots is 20 a root: 200 / 20 below.
    assert _has_children(df, "node", "up").sum() == 10


def test_a_spec_without_levels_or_kind_keeps_its_layout():
    """2.2's layout, and so its seeded frame, for every hierarchy that does
    not ask for the new one -- `contracts/seeded.json` holds the digests."""
    assert not Links.spec.hierarchy.positional
    assert Store.spec.hierarchy.positional


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"levels": [0.5, 0.5]}, "gives 2 share"),
        ({"levels": [0.5, 0.3, 0.1]}, "sums to 0.9"),
        ({"levels": [1.0, 0.0, 0.0]}, "above zero"),
        ({"levels": "abc"}, "list of shares"),
        ({"kind": "sort"}, "needs internal="),
        ({"internal": "dir"}, "no kind= column"),
        ({"kind": "up", "internal": "dir"}, "one of the link columns"),
        ({"layout": "whole", "levels": [0.5, 0.3, 0.2]}, "layout='whole'"),
    ],
)
def test_a_malformed_declaration_is_refused(changes, message):
    with pytest.raises(SpecError, match=message):
        Hierarchy(child="down", parent="up", max_depth=3, **changes)


def _store_with(**kind_column) -> None:
    class Bad(FrameSpec):
        up = ColSpec(pl.String)
        down = ColSpec(pl.String)
        sort = ColSpec(pl.String, **kind_column)
        __hierarchy__ = Hierarchy(
            child="down", parent="up", kind="sort", internal="dir"
        )


@pytest.mark.parametrize(
    ("kind_column", "message"),
    [
        ({}, "no finite set of values"),
        ({"choices": ["file", "link"]}, "not one of kind column"),
        ({"choices": ["dir", "file"], "unique": True}, "unique=True"),
        (
            {
                "choices": ["dir", "file"],
                "rules": (ColRule(when=col("up") == "a", choices=["file"]),),
            },
            "carries rules and is part of the hierarchy",
        ),
    ],
)
def test_a_kind_column_the_hierarchy_cannot_write_is_refused(kind_column, message):
    with pytest.raises(SpecError, match=message):
        _store_with(**kind_column)


def test_an_unknown_kind_column_is_refused():
    with pytest.raises(SpecError, match=r"Hierarchy\.kind references unknown column"):

        class Bad(FrameSpec):
            up = ColSpec(pl.String)
            down = ColSpec(pl.String)
            __hierarchy__ = Hierarchy(
                child="down", parent="up", kind="sort", internal="dir"
            )


def test_a_kind_column_cannot_be_pinned():
    with pytest.raises(GenerationError, match="item_kind"):
        Store.generate(100, seed=SEED, fixed={"item_kind": "image"})


def test_rename_and_drop_carry_the_kind():
    renamed = Store.spec.rename({"item_kind": "sort"})
    assert renamed.hierarchy.kind == "sort"
    assert FrameSpec.from_spec(renamed).generate(200, seed=SEED).height == 200
    dropped = Store.spec.drop("item_kind").hierarchy
    assert dropped.kind is None
    assert dropped.internal is None
    assert dropped.levels == Store.spec.hierarchy.levels


def test_a_positional_hierarchy_survives_a_file_and_python(tmp_path):
    path = tmp_path / "store.yaml"
    Store.to_yaml(path)
    assert FrameSpec.from_yaml(path).spec.hierarchy == Store.spec.hierarchy
    source = Store.to_python()
    assert "levels=[0.9, 0.07, 0.02, 0.01]" in source
    assert "kind='item_kind', internal='folder'" in source


# ---------------------------------------------------------------------------
# A hierarchy over other tables: keys supply its references (2.3)
# ---------------------------------------------------------------------------


class Folder(FrameSpec):
    folder_id = ColSpec(pl.String, unique=True, pattern=r"F[0-9]{7}")


class FiledStore(FrameSpec):
    """`Store`, every folder one of `Folder`'s."""

    folder_id = ColSpec(pl.String)
    item_kind = ColSpec(
        pl.Enum(["document", "image", "folder"]),
        choices={"document": 0.80, "image": 0.18, "folder": 0.02},
    )
    item_id = ColSpec(pl.String, unique=True)
    __hierarchy__ = Store.spec.hierarchy
    __foreign_keys__ = [ForeignKey("folder_id", references=Folder)]


# 3,000 roots, 234 + 67 + 34 folders with children and 193 empty ones.
FOLDERS_NEEDED = 3_528


@pytest.fixture(scope="module")
def folders() -> dict[str, pl.DataFrame]:
    return {"Folder": Folder.generate(5_000, seed=SEED)}


def test_a_parent_key_supplies_every_folder(folders):
    df = FiledStore.generate(STORE_ROWS, seed=SEED, references=folders)
    keys = folders["Folder"]["folder_id"].implode()
    assert df["folder_id"].is_in(keys).all()
    FiledStore.validate(df, references=folders)


def test_the_folders_are_the_parents_keys_and_the_rest_the_columns(folders):
    """A folder -- with children or without -- is one of `Folder`'s keys,
    and no document or image is: those come from `item_id`'s own
    declaration."""
    df = FiledStore.generate(STORE_ROWS, seed=SEED, references=folders)
    in_folder = df["item_id"].is_in(folders["Folder"]["folder_id"].implode())
    assert (in_folder == (df["item_kind"] == "folder")).all()
    assert _has_children(df, "item_id", "folder_id").sum() == 234 + 67 + 34


def test_a_keyed_hierarchy_keeps_its_shape_and_kinds(folders):
    df = FiledStore.generate(STORE_ROWS, seed=SEED, references=folders)
    unkeyed = Store.generate(STORE_ROWS, seed=SEED)
    assert _depth_counts(df, "item_id", "folder_id") == [9_000, 700, 200, 100]
    assert df["item_kind"].equals(unkeyed["item_kind"])


def test_a_parent_of_exactly_the_keys_needed_is_enough(folders):
    """The keys are drawn without replacement, and the refusal names how
    many: one short is refused, that many is not."""
    parent = folders["Folder"]
    exact = {"Folder": parent.head(FOLDERS_NEEDED)}
    FiledStore.validate(
        FiledStore.generate(STORE_ROWS, seed=SEED, references=exact), references=exact
    )
    short = {"Folder": parent.head(FOLDERS_NEEDED - 1)}
    with pytest.raises(GenerationError, match="3,528 distinct keys in all"):
        FiledStore.generate(STORE_ROWS, seed=SEED, references=short)


@pytest.mark.parametrize("batch_size", [1, 77, 2_600])
def test_a_keyed_hierarchy_streams_as_its_whole_frame(folders, batch_size):
    whole = FiledStore.generate(STORE_ROWS, seed=SEED, references=folders)
    batches = FiledStore.generate_batches(
        STORE_ROWS, batch_size=batch_size, seed=SEED, references=folders
    )
    assert pl.concat(list(batches)).equals(whole)
    scanned = FiledStore.scan(STORE_ROWS, seed=SEED, references=folders)
    assert scanned.collect().equals(whole)


def test_a_registry_generates_the_parent_first(folders):
    from polspec import Registry

    registry = Registry(Folder, FiledStore)
    frames = registry.generate_all({Folder: 4_000, FiledStore: STORE_ROWS}, seed=SEED)
    registry.validate_all(frames)


def test_without_its_parent_a_key_is_left_to_validation():
    """As an ordinary key is: the folders come from the column's own
    declaration, and validation says the parent was not given."""
    df = FiledStore.generate(STORE_ROWS, seed=SEED)
    (finding,) = FiledStore.inspect(df).findings
    assert finding.code == "foreign_key_unresolved"


def test_damage_beside_a_parent_key_alone_is_refused(folders):
    """A cycle or a self-reference points a parent at a document, which no
    folder key can be."""
    for damage in ({"cycles": 1}, {"self_references": 1}):
        with pytest.raises(GenerationError, match="cannot supply"):
            FiledStore.generate(STORE_ROWS, seed=SEED, references=folders, **damage)


class Node(FrameSpec):
    node_id = ColSpec(pl.Int64, unique=True)


class Edge(FrameSpec):
    """Every reference, root or child, one of `Node`'s."""

    child = ColSpec(pl.Int64, unique=True)
    parent = ColSpec(pl.Int64)
    __hierarchy__ = Hierarchy(child="child", parent="parent", max_depth=3)
    __foreign_keys__ = [
        ForeignKey("child", references=Node, ref_columns="node_id"),
        ForeignKey("parent", references=Node, ref_columns="node_id"),
    ]


@pytest.fixture(scope="module")
def nodes() -> dict[str, pl.DataFrame]:
    return {"Node": Node.generate(8_000, seed=SEED)}


def test_both_columns_keyed_to_one_table_take_every_reference_from_it(nodes):
    df = Edge.generate(5_000, seed=SEED, references=nodes)
    keys = nodes["Node"]["node_id"].implode()
    assert df["child"].is_in(keys).all()
    assert df["parent"].is_in(keys).all()
    Edge.validate(df, references=nodes)


def test_a_key_fixes_which_nodes_have_children():
    """A key asks for the positional layout, as `levels` and `kind` do:
    each level's first `ceil(size below / 3)` nodes -- or all of them, if
    the level holds fewer -- have a child each."""
    df = Edge.generate(5_000, seed=SEED)
    counts = _depth_counts(df, "child", "parent")
    expected = sum(
        min(above, -(-below // 3)) for above, below in itertools.pairwise(counts)
    )
    assert _has_children(df, "child", "parent").sum() == expected


def test_damage_beside_a_child_key_holds_both_keys(nodes):
    """Keyed both ways every reference is a node, so a cycle or a
    self-reference still points at one."""
    damage = {"cycles": 2, "self_references": 3}
    df = Edge.generate(5_000, seed=SEED, references=nodes, **damage)
    report = Edge.inspect(df, references=nodes)
    assert {f.code for f in report.findings} == {"hierarchy_cycle"}
    batches = Edge.generate_batches(
        5_000, batch_size=999, seed=SEED, references=nodes, **damage
    )
    assert pl.concat(list(batches)).equals(df)


def test_a_parent_too_small_for_every_reference_is_refused(nodes):
    with pytest.raises(GenerationError, match="its parent offers 8,000"):
        Edge.generate(9_000, seed=SEED, references=nodes)


def _keyed_tree(*keys: ForeignKey, **hierarchy) -> None:
    class Bad(FrameSpec):
        up = ColSpec(pl.Int64)
        down = ColSpec(pl.Int64, unique=True)
        sort = ColSpec(pl.Int64, choices=[1, 2])
        __hierarchy__ = Hierarchy(child="down", parent="up", **hierarchy)
        __foreign_keys__ = list(keys)


class Pair(FrameSpec):
    a = ColSpec(pl.Int64, unique=True)
    b = ColSpec(pl.Int64, choices=[1, 2])


@pytest.mark.parametrize(
    ("keys", "hierarchy", "message"),
    [
        (
            [ForeignKey(["up", "sort"], references=Pair, ref_columns=["a", "b"])],
            {},
            "more than one column",
        ),
        (
            [ForeignKey("sort", references=Pair, ref_columns="b")],
            {"kind": "sort", "internal": 1},
            "kind column",
        ),
        (
            [ForeignKey("up", references=Node, ref_columns="node_id")],
            {"layout": "whole"},
            "layout='whole'",
        ),
        (
            [
                ForeignKey("up", references=Node, ref_columns="node_id"),
                ForeignKey("up", references=Pair, ref_columns="a"),
            ],
            {},
            "keys it already",
        ),
        (
            [
                ForeignKey("up", references=Node, ref_columns="node_id"),
                ForeignKey("down", references=Pair, ref_columns="a"),
            ],
            {},
            "keyed to two tables",
        ),
    ],
)
def test_a_key_the_hierarchy_cannot_draw_from_is_refused(keys, hierarchy, message):
    with pytest.raises(SpecError, match=message):
        _keyed_tree(*keys, **hierarchy)


def test_a_keyed_hierarchy_survives_a_file(tmp_path):
    path = tmp_path / "store.yaml"
    FiledStore.to_yaml(path)
    back = FrameSpec.from_yaml(path).spec
    assert back.hierarchy == FiledStore.spec.hierarchy
    assert back.foreign_keys == FiledStore.spec.foreign_keys
