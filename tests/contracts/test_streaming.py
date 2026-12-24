"""The round-trip property through the streaming verbs.

`test_roundtrip.py` holds `generate()` to its own `validate()`. The frames
`generate_batches()`, `scan()` and the sinks produce are made window by
window, which is a different path -- and one that went unchecked long enough
for a nested column to repeat its first batch's elements in every batch
after it, and for a projected cartesian scan to change its values. So every
case in the shared catalogue (`cases.py`) is streamed here too, and held to
what the streaming verbs promise:

- what is streamed validates against its spec;
- a column no pass rewrites holds, window by window, what `generate()` puts
  there -- a nested column included, its elements as well as its lengths --
  and so does a column rules or a foreign key into another table rewrite;
- no batch repeats another where the whole frame's rows at those places
  differ;
- a scan is the batches, and projecting one cannot change a column's values,
  under either method.
"""

from __future__ import annotations

import itertools

import polars as pl
import pytest
from cases import COLUMN_CASES, KEPT, PER_BATCH, STREAMED, STREAMED_PARENT, TABLE_CASES
from polspec import (
    ColRule,
    ColSpec,
    ForeignKey,
    Hierarchy,
    PolymorphicKey,
    TableSpec,
    col,
    generate,
    generate_batches,
    inspect,
    scan,
    validate,
)

ROWS, BATCH, SEED = 300, 97, 11


def _batches(spec: TableSpec, references=None) -> list[pl.DataFrame]:
    return list(
        generate_batches(spec, ROWS, batch_size=BATCH, seed=SEED, references=references)
    )


def _assert_no_batch_repeats_another(
    parts: list[pl.DataFrame], whole: pl.DataFrame
) -> None:
    """Two full batches are equal only where the whole frame is equal at the
    same rows -- a column that can only ever hold one value repeats by
    right, and one drawn fresh per batch must not."""
    full = [b for b in parts if b.height == BATCH]
    for i, j in itertools.combinations(range(len(full)), 2):
        same_rows = whole.slice(i * BATCH, BATCH).equals(whole.slice(j * BATCH, BATCH))
        if not same_rows:
            assert not full[i].equals(full[j]), (i, j)


# ---------------------------------------------------------------------------
# Every column case
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(COLUMN_CASES))
def test_every_column_streams(case):
    spec = TableSpec(f"Stream_{case}", {"c": COLUMN_CASES[case]})
    parts = _batches(spec)
    streamed = pl.concat(parts)
    whole = generate(spec, ROWS, seed=SEED)

    assert streamed.height == ROWS
    assert streamed.schema == spec.schema()
    streamed.to_dicts()  # every value materialises
    validate(spec, streamed)

    assert streamed.equals(whole)
    _assert_no_batch_repeats_another(parts, whole)

    rerun = pl.concat(_batches(spec))
    assert rerun.equals(streamed)
    assert scan(spec, ROWS, seed=SEED, batch_size=BATCH).collect().equals(streamed)


# ---------------------------------------------------------------------------
# Every table case in the catalogue
# ---------------------------------------------------------------------------

_STREAMED_REFERENCES = {"P": generate(STREAMED_PARENT, 500, seed=19)}

# Each batchable table case of the seeded catalogue, with what it needs:
# the references, and whether a spec's checks are kept.
_TABLES = {
    **{
        name: (spec, None, None)
        for name, spec in TABLE_CASES.items()
        if name not in PER_BATCH
    },
    "checks_kept": (KEPT, None, True),
    "streamed": (STREAMED, _STREAMED_REFERENCES, None),
}


@pytest.mark.parametrize("batch_size", [1, 77, 1_000])
@pytest.mark.parametrize("name", sorted(_TABLES))
def test_every_table_case_streams_as_its_whole_frame(name, batch_size):
    """The exit criterion of 2.0: for every case in the catalogue, ruled,
    keyed, derived and checked ones included, the batches concatenate to
    `generate`'s frame, at any batch size."""
    spec, references, checks = _TABLES[name]
    rows = 2_500
    whole = generate(spec, rows, seed=SEED, references=references, checks=checks)
    streamed = generate_batches(
        spec,
        rows,
        batch_size=batch_size,
        seed=SEED,
        references=references,
        checks=checks,
    )
    assert pl.concat(list(streamed)).equals(whole)


# ---------------------------------------------------------------------------
# Specs whose passes rewrite columns: rules, keys, composite keys
# ---------------------------------------------------------------------------

_PARENT = TableSpec("Parent", {"k": ColSpec(pl.Int64, bounds=(100, 200))})
_COMPOSITE_PARENT = TableSpec(
    "CompositeParent",
    {
        "k1": ColSpec(pl.Int64, bounds=(1, 20)),
        "k2": ColSpec(pl.String, choices=["a", "b"]),
    },
)
_UNIQUE_PARENT = TableSpec(
    "UniqueParent", {"id": ColSpec(pl.Int64, bounds=(1, 10_000), unique=True)}
)

STREAM_SPECS: dict[str, tuple[TableSpec, dict | None]] = {
    "rules": (
        TableSpec(
            "Rules",
            {
                "g": ColSpec(pl.Enum(["x", "y", "z"])),
                "v": ColSpec(
                    pl.String,
                    choices=["a", "b", "c"],
                    rules=[
                        ColRule(when=col("g") == "x", choices=["a"]),
                        ColRule(when=col("g").is_in(["y", "z"]), choices=["b"]),
                    ],
                ),
                "tags": ColSpec(pl.List(pl.Int64), list_length=(1, 3)),
            },
        ),
        None,
    ),
    "drawing_rules": (
        TableSpec(
            "DrawingRules",
            {
                "g": ColSpec(pl.Enum(["x", "y", "z"])),
                "v": ColSpec(
                    pl.Int64,
                    bounds=(0, 100),
                    rules=[
                        ColRule(when=col("g") == "x", choices=[1, 2, 3, 4]),
                        ColRule(
                            when=col("g") == "y",
                            choices={10: 0.7, 20: 0.2, 30: 0.1},
                        ),
                    ],
                ),
            },
        ),
        None,
    ),
    "chained_rules": (
        TableSpec(
            "ChainedRules",
            {
                "a": ColSpec(pl.Enum(["x", "y"])),
                "b": ColSpec(
                    pl.Enum(["x", "y"]),
                    rules=[ColRule(when=col("a") == "x", choices=["y"])],
                ),
                "c": ColSpec(
                    pl.Enum(["x", "y"]),
                    rules=[ColRule(when=col("b") == "y", choices=["x"])],
                ),
            },
        ),
        None,
    ),
    "unique_together": (
        TableSpec(
            "UniqueTogether",
            {
                "a": ColSpec(pl.Enum(["x", "y"])),
                "b": ColSpec(pl.Int64, bounds=(1, 10_000)),
            },
            unique_together=[["a", "b"]],
        ),
        None,
    ),
    "self_reference": (
        TableSpec(
            "SelfRef",
            {
                "id": ColSpec(pl.Int64, bounds=(1, 50)),
                "mgr": ColSpec(pl.Int64, bounds=(1, 50), nullable=True),
            },
            foreign_keys=[ForeignKey("mgr", references="self", ref_columns="id")],
        ),
        None,
    ),
    "chained_keys": (
        TableSpec(
            "ChainedKeys",
            {
                "a": ColSpec(pl.Int64, bounds=(100, 200)),
                "b": ColSpec(pl.Int64, bounds=(100, 200)),
            },
            foreign_keys=[
                ForeignKey("a", references=_PARENT, ref_columns="k", name="fk_a"),
                ForeignKey("b", references="self", ref_columns="a", name="fk_b"),
            ],
        ),
        {"Parent": generate(_PARENT, 200, seed=1)},
    ),
    "composite_key": (
        TableSpec(
            "CompositeChild",
            {
                "f1": ColSpec(pl.Int64, bounds=(1, 20)),
                "f2": ColSpec(pl.String, choices=["a", "b"]),
            },
            foreign_keys=[
                ForeignKey(
                    ["f1", "f2"],
                    references=_COMPOSITE_PARENT,
                    ref_columns=["k1", "k2"],
                )
            ],
        ),
        {"CompositeParent": generate(_COMPOSITE_PARENT, 200, seed=1)},
    ),
    "unique_key": (
        TableSpec(
            "UniqueChild",
            {
                "id": ColSpec(pl.Int64, bounds=(1, 10_000), unique=True),
                "flag": ColSpec(pl.Boolean),
            },
            foreign_keys=[
                ForeignKey("id", references=_UNIQUE_PARENT, ref_columns="id")
            ],
        ),
        {"UniqueParent": generate(_UNIQUE_PARENT, 1_000, seed=1)},
    ),
}


@pytest.mark.parametrize("name", sorted(STREAM_SPECS))
def test_every_batch_of_a_rewritten_spec_validates(name):
    """Each batch satisfies every claim; the stream as a whole satisfies all
    but a composite key's, which is distinct within a batch only."""
    spec, references = STREAM_SPECS[name]
    parts = _batches(spec, references)
    for batch in parts:
        validate(spec, batch, references=references)
    streamed = pl.concat(parts)
    assert streamed.height == ROWS
    report = inspect(spec, streamed, references=references)
    assert {f.code for f in report} <= {"unique_together"}
    assert pl.concat(_batches(spec, references)).equals(streamed)
    _assert_no_batch_repeats_another(parts, generate(spec, ROWS, seed=SEED))


# The specs whose every pass is a window: rules, foreign keys into another
# table, and a composite key (`__unique_together__`) whose members all have a
# finite or bounded space. A key into the spec's own rows is drawn per batch,
# and so is a composite key one of whose members a foreign key fills.
WINDOW_SPECS = (
    "rules",
    "drawing_rules",
    "chained_rules",
    "composite_key",
    "unique_key",
    "unique_together",
)


@pytest.mark.parametrize("name", WINDOW_SPECS)
def test_a_stream_of_window_passes_is_the_whole_frame(name):
    """Rules and foreign keys are drawn as windows onto the whole frame, so a
    stream of a spec holding only them is `generate()`'s frame, row for row,
    at any batch size, and so is a scan."""
    spec, references = STREAM_SPECS[name]
    whole = generate(spec, ROWS, seed=SEED, references=references)
    assert pl.concat(_batches(spec, references)).equals(whole)
    for batch_size in (1, 50, 299):
        streamed = generate_batches(
            spec, ROWS, batch_size=batch_size, seed=SEED, references=references
        )
        assert pl.concat(list(streamed)).equals(whole), batch_size
    lf = scan(spec, ROWS, seed=SEED, batch_size=BATCH, references=references)
    assert lf.collect().equals(whole)


@pytest.mark.parametrize("method", ["random", "cartesian"])
@pytest.mark.parametrize("name", sorted(STREAM_SPECS))
def test_projecting_a_scan_cannot_change_what_a_column_holds(name, method):
    spec, references = STREAM_SPECS[name]
    lf = scan(
        spec,
        ROWS,
        seed=SEED,
        batch_size=BATCH,
        method=method,
        references=references,
    )
    whole = lf.collect()
    for size in range(1, len(spec.columns) + 1):
        for subset in itertools.combinations(spec.columns, size):
            projected = lf.select(subset).collect()
            assert projected.equals(whole.select(subset)), subset


def _chunked(series: pl.Series, sizes: list[int]) -> pl.Series:
    """`series` in chunks of `sizes` rows, each a Series of its own -- as a
    batch is -- rather than a slice of one buffer."""
    values, parts, start = series.to_list(), [], 0
    for size in sizes:
        parts.append(pl.Series(series.name, values[start : start + size], series.dtype))
        start += size
    return pl.concat(parts, rechunk=False)


def test_a_frame_concatenated_from_batches_validates_however_it_is_chunked():
    """Polars 2.0.0's streaming engine -- the default for a lazy query --
    panics on validation's aggregation over a list column of this frame, its
    columns chunked differently as 2.0.0's `concat` of batches leaves them.
    Found by the batched property on 2.0.0, about one draw in 25,000;
    validation runs on the in-memory engine."""
    spec = TableSpec(
        "Drawn",
        {
            "c0": ColSpec(
                pl.List(pl.Enum(["LhCB", "UX", "lfaz", "dMixyX", "f"])),
                nullable=True,
                null_probability=0.15793906434049723,
                list_length=(2, 3),
                choices={
                    "LhCB": 1 / 3,
                    "UX": 4.857979561927767,
                    "lfaz": 3.2679425436102743,
                    "dMixyX": 1.9,
                    "f": 1 / 3,
                },
            ),
            "c2": ColSpec(
                pl.Boolean,
                nullable=True,
                null_probability=3.8116806693526224e-15,
                choices={False: 6.713186804849229, True: 8.318356618249505},
            ),
        },
    )
    whole = pl.concat(list(generate_batches(spec, 28, batch_size=1, seed=95))).rechunk()
    # The chunk boundaries Polars 2.0.0's `concat` left; 1.x keeps columns
    # aligned there, so they are laid out by hand for every version.
    layout = {
        "c0": [1] * 8 + [2] + [1] * 18,
        "c2": [1, 1, 1, 4, 1, 1, 1, 4, 1, 2] + [1] * 9 + [2],
    }
    frame = pl.DataFrame(
        [_chunked(whole[name], sizes) for name, sizes in layout.items()]
    )
    assert [frame[name].chunk_lengths() for name in layout] == list(layout.values())
    report = inspect(spec, frame)
    assert not report
    assert report.passing_rows().collect().height == 28
    validate(spec, frame)


def test_a_list_of_categories_arriving_beside_a_null_column_validates():
    """The same Polars 2.0.0 panic on a two-row, single-chunk frame: a list
    of categories with declared choices beside a column of nulls -- found by
    the arrival property, where rechunking does not help."""
    spec = TableSpec(
        "D",
        {
            "c1": ColSpec(pl.Boolean, nullable=True, null_probability=0.9),
            "c2": ColSpec(
                pl.List(pl.Categorical),
                nullable=True,
                list_length=(0, 2),
                choices=["oGodMQ", "C", "easHk", "NpyYi"],
            ),
        },
    )
    frame = pl.DataFrame(
        {"c1": [None, None], "c2": [["easHk", "NpyYi"], []]},
        schema={"c1": pl.Boolean, "c2": pl.List(pl.Categorical)},
    )
    assert not inspect(spec, frame)
    validate(spec, frame)


# A cartesian stream opens with the coverage set and is padded window by
# window. What spans the frame -- a hierarchy, a key drawn distinct, a key
# into the spec's own rows -- is laid out over all of it, not over the first
# batch and then again over the rest.
_BOOKS = TableSpec("Books", {"id": ColSpec(pl.Int64, bounds=(1, 9_999), unique=True)})
_FILMS = TableSpec(
    "Films", {"id": ColSpec(pl.Int64, bounds=(10_000, 19_999), unique=True)}
)
_SHELVES = {
    _BOOKS: generate(_BOOKS, 1_000, seed=1),
    _FILMS: generate(_FILMS, 1_000, seed=2),
}
_SPANNING = {
    "hierarchy": TableSpec(
        "Parts",
        {
            "part": ColSpec(pl.Int64, bounds=(1, 10**6)),
            "whole": ColSpec(pl.Int64, bounds=(1, 10**6), nullable=True),
            "state": ColSpec(pl.Enum(["new", "used"])),
        },
        hierarchy=Hierarchy(child="part", parent="whole", max_depth=4),
    ),
    "unique_polymorphic_key": TableSpec(
        "Stock",
        {
            "kind": ColSpec(pl.Enum(["book", "film"])),
            "item": ColSpec(pl.Int64, unique=True),
            "state": ColSpec(pl.Enum(["new", "used"])),
        },
        foreign_keys=[
            PolymorphicKey(
                "item",
                on="kind",
                targets={"book": (_BOOKS, "id"), "film": (_FILMS, "id")},
            )
        ],
    ),
    "self_key": TableSpec(
        "Staff",
        {
            "id": ColSpec(pl.Int64, unique=True),
            "manager": ColSpec(pl.Int64, nullable=True),
            "state": ColSpec(pl.Enum(["new", "used"])),
        },
        foreign_keys=[ForeignKey("manager", references="self", ref_columns="id")],
    ),
}


@pytest.mark.parametrize("name", list(_SPANNING))
def test_a_cartesian_stream_validates_where_a_claim_spans_the_frame(name):
    spec = _SPANNING[name]
    parts = list(
        generate_batches(
            spec,
            ROWS,
            batch_size=BATCH,
            seed=SEED,
            references=_SHELVES,
            method="cartesian",
        )
    )
    assert len(parts) > 2
    assert not inspect(spec, pl.concat(parts), references=_SHELVES)


@pytest.mark.parametrize("name", list(_SPANNING))
def test_a_cartesian_frame_larger_than_asked_for_validates(name):
    """Two rows asked for, and a coverage set that needs more: what spans
    the frame is laid out over the rows there are."""
    spec = _SPANNING[name]
    frame = generate(spec, 2, seed=SEED, references=_SHELVES, method="cartesian")
    assert frame.height > 2
    assert not inspect(spec, frame, references=_SHELVES)


@pytest.mark.parametrize("name", list(_SPANNING))
def test_a_cartesian_scans_head_is_the_head_of_the_whole_scan(name):
    lazy = scan(
        _SPANNING[name],
        ROWS,
        seed=SEED,
        batch_size=BATCH,
        references=_SHELVES,
        method="cartesian",
    )
    assert lazy.head(5).collect().equals(lazy.collect().head(5))
