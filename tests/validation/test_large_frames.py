"""A large frame, which is asked its claims a slice at a time: a violation
is found wherever it sits, and a finding holds what it would in one pass.
"""

import datetime as dt
import math

import polars as pl
import pytest
from polspec import (
    Check,
    ColRule,
    ColSpec,
    FrameSpec,
    Hierarchy,
    TableSpec,
    col,
    generate,
    inspect,
)

ROWS = 40_000  # enough to be read in more than one slice

SPEC = TableSpec(
    "Large",
    {
        "id": ColSpec(pl.Int64, bounds=(0, 10**9), unique=True),
        "code": ColSpec(pl.String, string_length=(12, 12), unique=True),
        "kind": ColSpec(pl.Enum(["a", "b"])),
        "qty": ColSpec(pl.Int64, bounds=(1, 9)),
        "price": ColSpec(pl.Float64, bounds=(0, 100)),
        "total": ColSpec(pl.Float64, derive=col("qty") * col("price")),
        "email": ColSpec(pl.String, format="email"),
        "ref": ColSpec(pl.String, pattern=r"^[A-Z]{2}[0-9]{3}$"),
        "tier": ColSpec(
            pl.String,
            choices=["x", "y"],
            rules=[ColRule(when=col("kind") == "a", choices=["x"])],
        ),
        "day": ColSpec(pl.Date, bounds=(dt.date(2026, 1, 1), dt.date(2026, 12, 31))),
        "tags": ColSpec(pl.List(pl.Int64), bounds=(0, 9)),
    },
    checks=[
        Check(col("qty") < 10, name="by_row"),
        Check(pl.col("id") <= pl.col("id").first() + 10**9, name="by_frame"),
    ],
)


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    return generate(SPEC, ROWS, seed=5)


def test_a_frame_that_passes_has_no_findings(frame):
    assert inspect(SPEC, frame).passed


_SPOILT = {
    "nullability": ("day", None),
    "bounds": ("price", -1.0),
    "nan": ("price", math.nan),
    "format": ("email", "nobody"),
    "pattern": ("ref", "zz"),
    "choices": ("tier", "w"),
    "string_length": ("code", "short"),
    "derived": ("total", -3.5),
    "check": ("qty", 11),
}


@pytest.mark.parametrize("row", [0, ROWS // 2 - 1, ROWS // 2, ROWS - 1])
@pytest.mark.parametrize("code", _SPOILT)
def test_one_bad_value_is_found_wherever_it_sits(frame, code, row):
    column, value = _SPOILT[code]
    spoilt = frame.with_columns(
        pl.when(pl.int_range(pl.len()) == row)
        .then(pl.lit(value, dtype=frame.schema[column]))
        .otherwise(pl.col(column))
        .alias(column)
    )
    report = inspect(SPEC, spoilt)
    (finding,) = (f for f in report if f.code == code)
    assert finding.count == 1
    assert finding.share == 1 / ROWS
    assert report.rows(finding).collect().equals(spoilt.slice(row, 1))


@pytest.mark.parametrize("column", ["id", "code"])
def test_a_repeat_a_whole_frame_apart_is_found(frame, column):
    ends = pl.concat([frame, frame.head(1)])
    (finding,) = (f for f in inspect(SPEC, ends) if f.columns == (column,))
    assert (finding.code, finding.count) == ("unique", 2)
    assert finding.samples == (frame[column][0],)


def test_a_composite_repeat_is_found_and_nulls_are_exempt():
    spec = TableSpec(
        "Pairs",
        {"a": ColSpec(pl.Int64), "b": ColSpec(pl.String, nullable=True)},
        unique_together=[("a", "b")],
    )
    pairs = pl.DataFrame({"a": range(ROWS), "b": ["x"] * ROWS})
    assert inspect(spec, pairs).passed
    nulls = pl.DataFrame(
        {"a": [1] * ROWS, "b": [None] * ROWS}, schema_overrides={"b": pl.String}
    )
    assert inspect(spec, nulls).passed
    (finding,) = inspect(spec, pl.concat([pairs, pairs.tail(1)]))
    assert (finding.code, finding.count) == ("unique_together", 2)


def test_lazy_and_in_memory_frames_have_the_same_findings(frame):
    spoilt = frame.with_columns(
        qty=pl.col("qty") * 3, email=pl.lit("x"), code=pl.lit("same")
    )
    eager, lazy = inspect(SPEC, spoilt), inspect(SPEC, spoilt.lazy())
    assert [str(f) for f in eager] == [str(f) for f in lazy]
    assert [(f.count, f.samples) for f in eager] == [(f.count, f.samples) for f in lazy]


# A NaN is only a NaN's equal, an infinity its own, a null a null's; and no
# tolerance is relative to any of them.
_VALUES = [None, 0.0, 1.0, 1 + 1e-12, 1 + 1e-6, math.nan, math.inf, -math.inf, 1e308]


def _agrees(expected, found) -> bool:
    if expected is None or found is None:
        return expected is found
    if math.isnan(expected) or math.isnan(found):
        return math.isnan(expected) and math.isnan(found)
    if math.isinf(expected) or math.isinf(found):
        return expected == found
    return math.isclose(expected, found, rel_tol=1e-9)


@pytest.mark.parametrize("found", _VALUES)
@pytest.mark.parametrize("expected", _VALUES)
def test_a_derived_float_is_near_only_what_is_finite(expected, found):
    spec = TableSpec(
        "D",
        {
            "a": ColSpec(pl.Float64, nullable=True, nan_probability=0.5),
            "b": ColSpec(pl.Float64, derive=col("a") * 1.0, nullable=True),
        },
    )
    pair = pl.DataFrame(
        {"a": [expected], "b": [found]}, schema={"a": pl.Float64, "b": pl.Float64}
    )
    assert inspect(spec, pair).passed is _agrees(expected, found)


def test_specs_that_compare_equal_word_their_own_findings():
    whole = TableSpec("T", {"v": ColSpec(pl.Float64, bounds=(0, 1))})
    real = TableSpec("T", {"v": ColSpec(pl.Float64, bounds=(0.0, 1.0))})
    bad = pl.DataFrame({"v": [2.0]})
    before = str(inspect(real, bad))
    inspect(whole, bad)
    assert str(inspect(real, bad)) == before


def test_a_hierarchys_samples_are_the_same_every_run():
    class Tree(FrameSpec):
        child = ColSpec(pl.String)
        parent = ColSpec(pl.String, nullable=True)
        __hierarchy__ = Hierarchy(child="child", parent="parent", max_depth=4)

    looped = Tree.generate(200, seed=1, cycles=1)
    (first, *rest) = [inspect(Tree, looped).findings for _ in range(5)]
    assert all(findings == first for findings in rest)
    (cycle,) = (f for f in first if f.code == "hierarchy_cycle")
    order = looped["child"].to_list()
    places = [order.index(sample) for sample in cycle.samples]
    assert places == sorted(places)
