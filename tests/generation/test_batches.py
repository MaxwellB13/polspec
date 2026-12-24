"""Batching: `generate_batches` as windows onto one frame, and the file sinks
that write a scan out.
"""

import datetime as dt
import warnings

import polars as pl
import pytest
from polspec import (
    Bound,
    Check,
    ColRule,
    ColSpec,
    ForeignKey,
    FrameSpec,
    TableSpec,
    col,
    generate,
    generate_batches,
    scan,
    sink_parquet,
)


class StreamDataSource(FrameSpec):
    id = ColSpec(dtype=pl.Int64, bounds=Bound(1, 1_000_000), nullable=False)
    category = ColSpec(
        dtype=pl.Enum(["alpha", "beta", "gamma"]),
        nullable=False,
    )
    score = ColSpec(
        dtype=pl.Float64,
        bounds=Bound(0.0, 100.0),
        nullable=True,
        rules=(
            ColRule(
                when=col("category") == "alpha",
                choices=[99.5],
            ),
        ),
    )
    comment = ColSpec(dtype=pl.String, nullable=True)
    active = ColSpec(dtype=pl.Boolean, nullable=False)


def test_scan_is_the_lazy_verb():
    lf = StreamDataSource.scan(200, seed=42)
    assert isinstance(lf, pl.LazyFrame)
    assert lf.collect_schema() == StreamDataSource.schema()

    df = lf.collect()
    assert isinstance(df, pl.DataFrame)
    assert df.height == 200
    assert df.schema == StreamDataSource.schema()

    # Verify rules applied
    alpha_scores = df.filter(pl.col("category") == "alpha")["score"].drop_nulls()
    assert (alpha_scores == 99.5).all()


def test_generate_batches_random():
    batches = list(StreamDataSource.generate_batches(550, batch_size=200, seed=123))
    assert len(batches) == 3
    assert [b.height for b in batches] == [200, 200, 150]

    for batch in batches:
        assert batch.schema == StreamDataSource.schema()
        alpha_scores = batch.filter(pl.col("category") == "alpha")["score"].drop_nulls()
        assert (alpha_scores == 99.5).all()

    combined = pl.concat(batches)
    assert combined.height == 550


def test_generate_batches_cartesian():
    batches = list(
        StreamDataSource.generate_batches(
            300, batch_size=100, method="cartesian", seed=42
        )
    )
    assert len(batches) >= 1
    total_rows = sum(b.height for b in batches)
    assert total_rows >= 300

    for batch in batches:
        assert batch.schema == StreamDataSource.schema()


def test_generate_batches_deterministic():
    batches_1 = list(StreamDataSource.generate_batches(500, batch_size=150, seed=999))
    batches_2 = list(StreamDataSource.generate_batches(500, batch_size=150, seed=999))
    assert len(batches_1) == len(batches_2)
    for b1, b2 in zip(batches_1, batches_2, strict=True):
        assert b1.equals(b2)


def test_generate_batches_empty_and_invalid():
    assert list(StreamDataSource.generate_batches(0, batch_size=100)) == []

    with pytest.raises(ValueError, match="n must be >= 0"):
        list(StreamDataSource.generate_batches(-1, batch_size=100))

    with pytest.raises(ValueError, match="batch_size must be > 0"):
        list(StreamDataSource.generate_batches(100, batch_size=0))


def test_sink_parquet(tmp_path):
    parquet_path = tmp_path / "output.parquet"
    StreamDataSource.sink_parquet(
        parquet_path,
        n=750,
        batch_size=250,
        compression="zstd",
        seed=42,
    )

    assert parquet_path.exists()
    df = pl.read_parquet(parquet_path)
    assert df.height == 750
    assert df.schema == StreamDataSource.schema()

    # Rule check
    alpha_scores = df.filter(pl.col("category") == "alpha")["score"].drop_nulls()
    assert (alpha_scores == 99.5).all()


def test_sink_parquet_empty(tmp_path):
    parquet_path = tmp_path / "empty.parquet"
    StreamDataSource.sink_parquet(parquet_path, n=0)

    assert parquet_path.exists()
    df = pl.read_parquet(parquet_path)
    assert df.height == 0
    assert df.schema == StreamDataSource.schema()


def test_sink_csv(tmp_path):
    csv_path = tmp_path / "output.csv"
    StreamDataSource.sink_csv(
        csv_path,
        n=600,
        batch_size=200,
        seed=42,
    )

    assert csv_path.exists()
    df = pl.read_csv(csv_path, schema=StreamDataSource.schema())
    assert df.height == 600
    assert df.schema == StreamDataSource.schema()


def test_sink_csv_no_header_and_empty(tmp_path):
    csv_path = tmp_path / "no_header.csv"
    StreamDataSource.sink_csv(
        csv_path,
        n=100,
        batch_size=50,
        include_header=False,
        seed=42,
    )
    assert csv_path.exists()
    lines = csv_path.read_text().strip().split("\n")
    assert len(lines) == 100

    empty_csv = tmp_path / "empty.csv"
    StreamDataSource.sink_csv(empty_csv, n=0, include_header=True)
    assert empty_csv.exists()
    empty_lines = empty_csv.read_text().strip().split("\n")
    assert len(empty_lines) == 1  # only header line


def test_sink_ipc(tmp_path):
    ipc_path = tmp_path / "output.feather"
    StreamDataSource.sink_ipc(
        ipc_path,
        n=800,
        batch_size=250,
        compression="zstd",
        seed=42,
    )

    assert ipc_path.exists()
    df = pl.read_ipc(ipc_path)
    assert df.height == 800
    assert df.schema == StreamDataSource.schema()


def test_sink_ipc_empty(tmp_path):
    ipc_path = tmp_path / "empty.feather"
    StreamDataSource.sink_ipc(ipc_path, n=0)

    assert ipc_path.exists()
    df = pl.read_ipc(ipc_path)
    assert df.height == 0
    assert df.schema == StreamDataSource.schema()


def test_sink_ndjson(tmp_path):
    ndjson_path = tmp_path / "output.ndjson"
    StreamDataSource.sink_ndjson(
        ndjson_path,
        n=500,
        batch_size=150,
        seed=42,
    )

    assert ndjson_path.exists()
    df = pl.read_ndjson(ndjson_path, schema=StreamDataSource.schema())
    assert df.height == 500
    assert df.schema == StreamDataSource.schema()


def test_sink_nested_directory_creation(tmp_path):
    nested_path = tmp_path / "subdir1" / "subdir2" / "test.parquet"
    StreamDataSource.sink_parquet(nested_path, n=50, batch_size=25, seed=1)
    assert nested_path.exists()
    df = pl.read_parquet(nested_path)
    assert df.height == 50


def test_a_lazy_parent_is_collected_once_not_once_per_batch():
    """Resolving references belongs above the batch loop, not inside it.

    Each batch is its own `generate()` call, and reference resolution used to
    sit inside that call -- so a `LazyFrame` parent was collected once per
    batch. On a scan-backed parent that is the whole file re-read, however
    many batches there are.
    """

    class Parent(FrameSpec):
        id = ColSpec(pl.Int64, bounds=(1, 1_000), unique=True)

    class Child(FrameSpec):
        id = ColSpec(pl.Int64, bounds=(1, 1_000))
        __foreign_keys__ = [ForeignKey("id", references=Parent)]

    parent = Parent.generate(200, seed=1)
    collected = 0

    def counting(frame: pl.DataFrame) -> pl.DataFrame:
        nonlocal collected
        collected += 1
        return frame

    lazy_parent = parent.lazy().map_batches(counting)

    batches = list(
        Child.generate_batches(
            500, batch_size=50, seed=2, references={Parent: lazy_parent}
        )
    )
    assert len(batches) == 10
    assert collected == 1

    # And the frames are the same whichever form the parent arrived in.
    eager = list(
        Child.generate_batches(500, batch_size=50, seed=2, references={Parent: parent})
    )
    assert all(a.equals(b) for a, b in zip(batches, eager, strict=True))


# ---------------------------------------------------------------------------
# A batch is a window onto one frame
# ---------------------------------------------------------------------------


class PlainSource(FrameSpec):
    """Columns no pass rewrites, one per engine kind, so the whole frame and
    its batches can be compared row for row."""

    i = ColSpec(pl.Int64, bounds=(0, 1000), nullable=True, null_probability=0.2)
    f = ColSpec(pl.Float64)
    s = ColSpec(pl.String, string_length=(3, 12))
    e = ColSpec(pl.Enum(["a", "b", "c"]))
    d = ColSpec(pl.Date)
    m = ColSpec(pl.String, format="email")
    b = ColSpec(pl.Boolean)
    tags = ColSpec(pl.List(pl.Int64), list_length=(0, 3))


@pytest.mark.parametrize("batch_size", [997, 10_000, 65_536, 100_000, 131_072, 300_000])
def test_batches_are_windows_onto_the_whole_frame(batch_size):
    """`pl.concat(generate_batches(n, batch_size=b, seed=s))` equals
    `generate(n, seed=s)` for every `b`, for a column no pass rewrites:
    the engine numbers its chunks from the batch's offset. A List column is
    a window too: its lengths, and its elements from where the batch's
    first row's start.
    """
    n = 300_000
    whole = PlainSource.generate(n, seed=5)
    parts = pl.concat(
        list(PlainSource.generate_batches(n, batch_size=batch_size, seed=5))
    )
    assert parts.equals(whole)


def test_a_wide_frame_in_batches_is_still_the_whole_frame():
    """A frame this wide holds a chunk of rows in tens of megabytes, so a
    stream of it draws one chunk at a time: these windows straddle chunks,
    and one is drawn across two draws. Each is still the whole frame's
    rows."""
    wide = TableSpec(
        "Wide", {f"c{i}": ColSpec(pl.Float64, bounds=(0, 1)) for i in range(100)}
    )
    n = 140_000
    whole = generate(wide, n, seed=7)
    for batch_size in (50_000, 65_537):
        parts = pl.concat(
            list(generate_batches(wide, n, batch_size=batch_size, seed=7))
        )
        assert parts.equals(whole)


def test_a_batch_keeps_its_columns_order_and_names_beside_a_list():
    """A list column is drawn per window and the rest a block at a time; the
    batch is put back together in declaration order, under every name --
    the empty one, which Polars renames, included."""
    spec = TableSpec(
        "Named",
        {
            "z": ColSpec(pl.Int64),
            "tags": ColSpec(pl.List(pl.Int64)),
            "": ColSpec(pl.Float64),
        },
    )
    whole = generate(spec, 2_500, seed=3)
    for batch in generate_batches(spec, 2_500, batch_size=1_000, seed=3):
        assert batch.columns == ["z", "tags", ""]
    parts = pl.concat(list(generate_batches(spec, 2_500, batch_size=1_000, seed=3)))
    assert parts.select("z", "").equals(whole.select("z", ""))


def test_what_is_drawn_per_batch_is_deterministic_but_not_the_whole_frames():
    """Rules, foreign keys and composite keys are passes over a batch, so a
    batch's draws for them are its own -- the same every run, and distinct
    from the next batch's."""
    n = 2_000
    runs = [
        pl.concat(list(StreamDataSource.generate_batches(n, batch_size=500, seed=3)))
        for _ in range(2)
    ]
    assert runs[0].equals(runs[1])
    whole = StreamDataSource.generate(n, seed=3)
    assert (
        runs[0]
        .select("id", "category", "active")
        .equals(whole.select("id", "category", "active"))
    )
    ruled = pl.concat(
        list(StreamDataSource.generate_batches(n, batch_size=500, seed=3))
    )
    first, second = ruled.slice(0, 500), ruled.slice(500, 500)
    assert not first["score"].equals(second["score"])


@pytest.mark.parametrize(
    "dtype",
    [
        pl.List(pl.Int64),
        pl.Array(pl.Int64, 3),
        pl.List(pl.Struct({"a": pl.Int64, "b": pl.String})),
        pl.List(pl.List(pl.Int64)),
    ],
    ids=str,
)
def test_no_batch_repeats_anothers_elements(dtype):
    """A nested column's batches are windows onto the whole frame, so none
    repeats another: every batch once drew its elements from the first
    batch's seed, and a stream repeated its opening rows' elements over and
    over. Nested inside a list, an inner list's lengths are its own, not the
    outer's."""
    fixed = {} if isinstance(dtype, pl.Array) else {"list_length": (3, 3)}
    spec = TableSpec("Nested", {"xs": ColSpec(dtype, **fixed)})
    batches = list(generate_batches(spec, 40, batch_size=10, seed=1))
    elements = [b["xs"].to_list() for b in batches]
    assert all(
        elements[i] != elements[j]
        for i in range(len(elements))
        for j in range(i + 1, len(elements))
    )
    assert pl.concat(batches).equals(generate(spec, 40, seed=1))
    rerun = list(generate_batches(spec, 40, batch_size=10, seed=1))
    assert all(a.equals(b) for a, b in zip(batches, rerun, strict=True))


def test_a_batch_seed_no_longer_depends_on_how_many_came_before():
    n, b = 200_000, 65_536
    batches = list(PlainSource.generate_batches(n, batch_size=b, seed=8))
    third = PlainSource.generate(n, seed=8).slice(2 * b, b)
    assert batches[2].select("i", "f", "s").equals(third.select("i", "f", "s"))


def test_lazy_is_gone_and_generate_says_nothing():
    """`generate(lazy=True)` was a keyword that had to be explained as not
    what it said: it built the whole frame and called `.lazy()` on it.
    Deprecated in 0.8.0, removed here; `scan()` is the lazy verb."""
    with pytest.raises(TypeError, match="lazy"):
        StreamDataSource.generate(10, lazy=True, seed=1)  # type: ignore[call-arg]
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        StreamDataSource.generate(10, seed=1)
        StreamDataSource.generate(10, seed=1).lazy()
        StreamDataSource.scan(10, seed=1)


def test_a_sink_is_a_scan_written_out(tmp_path):
    """The sinks are `scan(...)` handed to the matching polars sink, so what
    a sink writes is what collecting the scan gives."""
    path = tmp_path / "rows.parquet"
    StreamDataSource.sink_parquet(path, 5_000, seed=9, batch_size=1_000)
    assert pl.read_parquet(path).equals(
        StreamDataSource.scan(5_000, seed=9, batch_size=1_000).collect()
    )


# ---------------------------------------------------------------------------
# A unique column is a permutation of its value space, so a batch is a window
# ---------------------------------------------------------------------------


PERMUTED = {
    "i64": ColSpec(pl.Int64, unique=True),
    "u16": ColSpec(pl.UInt16, bounds=(0, 60_000), unique=True),
    "f64": ColSpec(pl.Float64, bounds=(0.0, 1.0), unique=True),
    "f32": ColSpec(pl.Float32, unique=True),
    "choice": ColSpec(pl.Int64, choices=list(range(0, 400_000, 2)), unique=True),
    "day": ColSpec(
        pl.Date, bounds=(dt.date(1900, 1, 1), dt.date(2100, 1, 1)), unique=True
    ),
    "price": ColSpec(pl.Decimal(12, 2), unique=True),
    "half": ColSpec(pl.Float16, unique=True),  # all 63,487 finite halves
    "wide": ColSpec(pl.Int128, unique=True),
    "sparse": ColSpec(pl.Int32, unique=True, nullable=True, null_probability=0.3),
    "text": ColSpec(pl.String, unique=True),
    "short": ColSpec(pl.String, string_length=(3, 3), unique=True),  # 62^3 = 238,328
    "email": ColSpec(pl.String, format="email", unique=True),
    "uuid": ColSpec(pl.String, format="uuid4", unique=True),
    "blob": ColSpec(pl.Binary, unique=True),
    "cat": ColSpec(pl.Categorical, unique=True),
}


@pytest.mark.parametrize("batch_size", [997, 25_000, 65_536])
def test_a_unique_column_is_a_window_onto_the_whole_frame(batch_size):
    """Every unique kind -- numbers, dates, choices, strings and formats:
    batched, the frame is the one `generate` makes, and unique over all of it
    -- not batch by batch, as unique columns were before 0.10."""
    spec = TableSpec("Unique", dict(PERMUTED))
    n = 60_000
    whole = generate(spec, n, seed=4)
    batched = pl.concat(list(generate_batches(spec, n, batch_size=batch_size, seed=4)))
    assert batched.equals(whole)
    for name in PERMUTED:
        present = whole[name].drop_nulls()
        assert present.n_unique() == len(present), name


def test_a_scan_and_a_sink_hold_the_whole_frames_unique_values(tmp_path):
    """Warnings are errors in this suite, so this also asserts nothing is
    said: there is no longer anything to warn about."""
    spec = TableSpec("Unique", {"key": PERMUTED["i64"], "code": PERMUTED["text"]})
    whole = generate(spec, 30, seed=1)
    assert scan(spec, 30, seed=1, batch_size=10).collect().equals(whole)
    path = tmp_path / "k.parquet"
    sink_parquet(spec, path, 30, batch_size=10, seed=1)
    assert pl.read_parquet(path).equals(whole)


@pytest.mark.parametrize("verb", ["generate", "generate_batches", "scan"])
def test_every_verb_collects_a_lazy_parent_once(verb):
    """However many keys read it, windows read them and rounds a check takes,
    and only for the columns the keys name; a table no key names is not
    collected at all."""
    parent = TableSpec(
        "Parent",
        {
            "id": ColSpec(pl.Int64, bounds=(1, 1_000), unique=True),
            "code": ColSpec(pl.Int64, bounds=(1, 50)),
            "note": ColSpec(pl.String),
        },
    )
    spec = TableSpec(
        "Child",
        {
            "parent_id": ColSpec(pl.Int64),
            "code": ColSpec(pl.Int64),
            "x": ColSpec(pl.Float64, bounds=(0, 1)),
        },
        foreign_keys=[
            ForeignKey("parent_id", references=parent, ref_columns="id"),
            ForeignKey("code", references=parent, ref_columns="code"),
        ],
        checks=[Check(pl.col("x") > 0.5, name="upper_half")],
    )
    frame = generate(parent, 200, seed=1)
    seen: list[str] = []

    def lazy(name: str) -> pl.LazyFrame:
        def source(columns, predicate, n_rows, batch_size):
            seen.append(name)
            assert columns is not None
            assert "note" not in columns
            yield frame.select(columns)

        return pl.io.plugins.register_io_source(source, schema=frame.schema)

    references = {parent: lazy("Parent"), "Unrelated": lazy("Unrelated")}
    if verb == "generate":
        out = generate(spec, 500, seed=2, references=references)
    elif verb == "generate_batches":
        batches = generate_batches(
            spec, 500, batch_size=60, seed=2, references=references
        )
        out = pl.concat(list(batches))
    else:
        out = scan(spec, 500, seed=2, batch_size=60, references=references).collect()

    assert out.height == 500
    assert seen == ["Parent"]
    assert out["parent_id"].is_in(frame["id"].implode()).all()
