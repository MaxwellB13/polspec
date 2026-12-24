"""Drift that knows how many rows it saw.

A rate, a set of frequencies or a distribution is reported as moved only
when the move is both significant at the sample size and at least its
tolerance. Two properties hold that together: a spec's own seeded output
never drifts from it, at any size; and a real move, large enough to matter
over enough rows to see it, always does. The statistics are pure Python, and
held to SciPy here.
"""

from __future__ import annotations

import datetime as dt
import math
import random

import numpy as np
import polars as pl
import pytest
from cases import COLUMN_CASES
from polspec import (
    ColRule,
    ColSpec,
    DriftOptions,
    ForeignKey,
    FrameSpec,
    GenerationError,
    Hierarchy,
    TableSpec,
    col,
    drift,
    generate,
    profile,
)

scipy_stats = pytest.importorskip("scipy.stats")


# ---------------------------------------------------------------------------
# The statistics, against SciPy: each finding's p-value, as `drift` reports it
# ---------------------------------------------------------------------------

# Every move reported, however small and however likely by chance, so each
# finding's p-value can be read: no tolerance, and a significance that only
# a p-value of 1 fails.
_EVERY_MOVE = DriftOptions(
    significance=1 - 1e-12,
    null_rate_tolerance=0.0,
    frequency_tolerance=0.0,
    distribution_tolerance=0.0,
)

# The rows of the reference sample a distribution is compared against.
_REFERENCE_ROWS = 50_000


def _reported(spec: TableSpec, frame: pl.DataFrame, code: str):
    found = [
        f for f in drift(spec, frame, options=_EVERY_MOVE).findings if f.code == code
    ]
    return found[0] if found else None


def test_a_null_rates_p_value_is_scipys_binomtest():
    rng = random.Random(0)
    compared = 0
    for _ in range(300):
        n = rng.choice([1, 5, 20, 50, 300, 5_000, 50_000])
        p = rng.choice([0.001, 0.01, 0.1, 0.3, 0.5, 0.9, 0.999])
        spread = 3 * math.sqrt(n * p * (1 - p)) + 2
        k = max(0, min(n, round(rng.gauss(n * p, spread))))
        spec = TableSpec(
            "T", {"c": ColSpec(pl.Int64, nullable=True, null_probability=p)}
        )
        frame = pl.DataFrame(
            {"c": pl.Series([None] * k + [1] * (n - k), dtype=pl.Int64)}
        )
        expected = scipy_stats.binomtest(k, n, p).pvalue
        finding = _reported(spec, frame, "null_rate_moved")
        if finding is None:
            # Exactly the declared rate, or a p-value of 1: nothing moved.
            assert k / n == p or expected == pytest.approx(1.0)
            continue
        assert finding.details["p_value"] == pytest.approx(
            expected, rel=1e-6, abs=1e-12
        )
        compared += 1
    assert compared > 200


def test_a_frequency_moves_p_value_is_scipys_chisquare():
    rng = random.Random(1)
    compared = 0
    for _ in range(200):
        k = rng.randint(2, 8)
        weights = [rng.random() + 0.01 for _ in range(k)]
        shares = [w / sum(weights) for w in weights]
        n = rng.choice([10, 100, 10_000])
        categories = [f"v{i}" for i in range(k)]
        drawn = rng.choices(categories, shares, k=n)
        counts = [drawn.count(c) for c in categories]
        spec = TableSpec(
            "T",
            {
                "c": ColSpec(
                    pl.Enum, choices=dict(zip(categories, weights, strict=True))
                )
            },
        )
        frame = pl.DataFrame({"c": pl.Series(drawn, dtype=pl.Enum(categories))})
        expected = scipy_stats.chisquare(counts, [s * n for s in shares]).pvalue
        finding = _reported(spec, frame, "frequencies_moved")
        if finding is None:
            assert expected == pytest.approx(1.0, abs=1e-9)
            continue
        assert finding.details["p_value"] == pytest.approx(
            expected, rel=1e-9, abs=1e-12
        )
        compared += 1
    assert compared > 150


def test_a_distribution_moves_p_value_is_the_kolmogorov_survival_function():
    """Against a reference sample of 50,000 drawn from the declaration."""
    rng = np.random.default_rng(2)
    spec = TableSpec(
        "T",
        {
            "c": ColSpec(
                pl.Float64,
                bounds=(-10, 10),
                distribution="normal",
                distribution_params={"mean": 0.0, "std": 1.0},
            )
        },
    )
    compared = 0
    for _ in range(60):
        n = int(rng.choice([50, 500, 5_000]))
        shift = float(rng.uniform(0.0, 0.4))
        frame = pl.DataFrame({"c": rng.normal(shift, 1.0, n)})
        finding = _reported(spec, frame, "distribution_moved")
        if finding is None:
            continue
        distance, count = finding.details["distance"], finding.details["count"]
        z = math.sqrt(count * _REFERENCE_ROWS / (count + _REFERENCE_ROWS)) * distance
        assert finding.details["p_value"] == pytest.approx(
            scipy_stats.kstwobign.sf(z), abs=1e-6
        )
        compared += 1
    assert compared > 40


def test_nothing_moves_in_an_empty_frame_or_at_exactly_the_declared_rate():
    spec = TableSpec(
        "T",
        {
            "rate": ColSpec(pl.Int64, nullable=True, null_probability=0.5),
            "tier": ColSpec(pl.Enum, choices={"a": 1, "b": 1}),
        },
    )
    exact = pl.DataFrame(
        {
            "rate": pl.Series([None, 1] * 50, dtype=pl.Int64),
            "tier": pl.Series(["a", "b"] * 50, dtype=pl.Enum(["a", "b"])),
        }
    )
    assert drift(spec, exact, options=_EVERY_MOVE).findings == ()
    assert drift(spec, exact.clear(), options=_EVERY_MOVE).findings == ()


# ---------------------------------------------------------------------------
# A spec's own output never drifts from it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [50, 5_000])
@pytest.mark.parametrize("case", list(COLUMN_CASES))
def test_a_spec_does_not_drift_from_its_own_output(case, rows):
    """Fifty rows used to be enough for a false alarm: a null rate of 22%
    against a declared 30%, or a category of weight 1% never drawn."""
    spec = TableSpec("Own", {"c": COLUMN_CASES[case]})
    try:
        frame = generate(spec, rows, seed=17)
    except GenerationError as refused:
        pytest.skip(f"a unique column this small: {refused}")
    report = drift(spec, frame)
    assert report.unchanged, report.findings


_REWRITTEN = {
    "rules": TableSpec(
        "R",
        {
            "k": ColSpec(pl.Enum(["a", "b", "c"]), choices={"a": 5, "b": 3, "c": 2}),
            "v": ColSpec(
                pl.Int64,
                choices={1: 1, 2: 1, 3: 1},
                rules=[ColRule(when=col("k") == "a", choices=[1])],
            ),
        },
    ),
    "foreign_key": TableSpec(
        "N",
        {
            "ref": ColSpec(pl.String, unique=True, string_length=(8, 8)),
            "parent": ColSpec(pl.String, nullable=True, null_probability=0.2),
        },
        foreign_keys=[ForeignKey("parent", references="self", ref_columns="ref")],
    ),
    "hierarchy": TableSpec(
        "H",
        {"child": ColSpec(pl.String), "parent": ColSpec(pl.String)},
        hierarchy=Hierarchy(child="child", parent="parent", max_depth=4),
    ),
    # Each claim a pass overrides, declared on the column it writes.
    "hierarchy_nulls": TableSpec(
        "HN",
        {
            "child": ColSpec(pl.String),
            "parent": ColSpec(pl.String, nullable=True, null_probability=0.5),
        },
        hierarchy=Hierarchy(child="child", parent="parent", max_depth=4),
    ),
    "rules_nan": TableSpec(
        "RN",
        {
            "k": ColSpec(pl.Enum(["a", "b"])),
            "f": ColSpec(
                pl.Float64,
                choices=[0.5, 1.5],
                nan_probability=0.3,
                rules=[ColRule(when=col("k") == "a", choices=[0.5])],
            ),
        },
    ),
    "rules_nulls": TableSpec(
        "RNu",
        {
            "k": ColSpec(pl.Enum(["a", "b"])),
            "v": ColSpec(
                pl.Int64,
                bounds=(1, 9),
                nullable=True,
                null_probability=0.1,
                rules=[ColRule(when=col("k") == "a", choices=[None])],
            ),
        },
    ),
    "unique_together_nulls": TableSpec(
        "UN",
        {
            "a": ColSpec(
                pl.Float64, bounds=(0, 1), nullable=True, null_probability=0.3
            ),
            "b": ColSpec(pl.Enum(["x", "y"])),
        },
        unique_together=[("a", "b")],
    ),
    "unique_together": TableSpec(
        "U",
        {
            "a": ColSpec(
                pl.Int32,
                bounds=(0, 200_000),
                distribution="normal",
                distribution_params={"mean": 100_000, "std": 30_000},
            ),
            "b": ColSpec(pl.Enum(["x", "y"]), choices={"x": 3, "y": 1}),
        },
        unique_together=[("a", "b")],
    ),
}


@pytest.mark.parametrize("rows", [50, 5_000])
@pytest.mark.parametrize("name", list(_REWRITTEN))
def test_a_column_a_pass_rewrites_is_not_held_to_its_weights(name, rows):
    """A rule narrows `v` to 1 wherever `k` is "a", so `v`'s frequencies are
    not its weights -- and the same holds of a key a foreign key fills, a
    hierarchy's links, a composite key's repaired rows."""
    spec = _REWRITTEN[name]
    report = drift(spec, generate(spec, rows, seed=23))
    assert report.unchanged, report.findings


_WIDE = TableSpec(
    "Wide",
    {
        "status": ColSpec(
            pl.Enum(["NEW", "PAID", "SHIPPED"]),
            choices={"NEW": 0.7, "PAID": 0.2, "SHIPPED": 0.1},
        ),
        "flag": ColSpec(pl.Boolean, choices={False: 0.8, True: 0.2}),
        "amount": ColSpec(
            pl.Float64,
            bounds=(0, 1_000),
            distribution="lognormal",
            distribution_params={"mean": 3, "std": 0.8},
            nullable=True,
            null_probability=0.1,
            nan_probability=0.02,
        ),
        "age": ColSpec(
            pl.Int64,
            bounds=(18, 90),
            distribution="normal",
            distribution_params={"mean": 40, "std": 12},
        ),
        "day": ColSpec(
            pl.Date,
            bounds=(dt.date(2020, 1, 1), dt.date(2024, 1, 1)),
            distribution="normal",
            distribution_params={"mean": 19_000, "std": 200},
        ),
        "tags": ColSpec(
            pl.List(pl.Float64), element_null_probability=0.1, list_length=(1, 3)
        ),
    },
)


@pytest.mark.parametrize("rows", [50, 5_000, 5_000_000])
def test_a_wide_spec_does_not_drift_from_its_own_output_at_any_size(rows):
    """At five million rows every difference is significant; the tolerance
    is what keeps a rounding error from being a finding."""
    report = drift(_WIDE, generate(_WIDE, rows, seed=99))
    assert report.unchanged, report.findings


# ---------------------------------------------------------------------------
# A real move is reported, with what moved
# ---------------------------------------------------------------------------


def _shifted(rows: int) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    frame = generate(_WIDE, rows, seed=5)
    return frame.with_columns(
        status=pl.Series(
            rng.choice(["NEW", "PAID", "SHIPPED"], rows, p=[0.5, 0.3, 0.2])
        ).cast(_WIDE["status"].dtype),
        flag=pl.Series(rng.random(rows) < 0.4),
        amount=pl.Series(rng.uniform(0, 1_000, rows)),
        age=pl.Series(
            np.clip(rng.normal(50, 12, rows).round(), 18, 90).astype(np.int64)
        ),
    )


def test_moved_frequencies_and_distributions_are_reported():
    report = drift(_WIDE, _shifted(5_000))
    found = {(f.columns[0], f.code) for f in report.findings}
    assert found == {
        ("status", "frequencies_moved"),
        ("flag", "frequencies_moved"),
        ("amount", "null_rate_moved"),  # the uniform replacement holds no nulls
        ("amount", "distribution_moved"),
        ("age", "distribution_moved"),
    }
    assert all(not f.breaking for f in report.findings)
    (status,) = [f for f in report.findings if f.key == "status__frequencies"]
    assert status.details["declared"] == {
        "NEW": pytest.approx(0.7),
        "PAID": pytest.approx(0.2),
        "SHIPPED": pytest.approx(0.1),
    }
    assert status.details["observed"]["NEW"] == pytest.approx(0.5, abs=0.02)
    assert status.details["distance"] == pytest.approx(0.2, abs=0.02)
    assert status.details["p_value"] < 1e-100
    assert "'NEW' 50." in status.message and "(declared 70.0%)" in status.message
    (age,) = [f for f in report.findings if f.key == "age__distribution"]
    assert age.details["distribution"] == "normal"
    assert age.details["distance"] > 0.25


def test_the_same_moves_over_fifty_rows_are_less_evidence():
    """Every column above moved; over fifty rows, only the plainest moves
    are unlikely enough to be more than chance -- each finding still clears
    the significance it was held to."""
    small = drift(_WIDE, _shifted(50))
    large = drift(_WIDE, _shifted(5_000))
    assert len(small.findings) < len(large.findings)
    assert all(f.details["p_value"] < 0.001 for f in small.findings)


def test_a_small_move_over_many_rows_is_within_tolerance():
    """Significant at a million rows, but a point off the declared 70%: not
    worth reporting until the tolerance says so."""
    rows = 1_000_000
    rng = np.random.default_rng(1)
    spec = TableSpec(
        "T", {"s": ColSpec(pl.Enum(["a", "b"]), choices={"a": 0.7, "b": 0.3})}
    )
    frame = pl.DataFrame(
        {"s": pl.Series(rng.choice(["a", "b"], rows, p=[0.69, 0.31]))}
    ).cast({"s": spec["s"].dtype})
    assert drift(spec, frame).unchanged
    (finding,) = drift(spec, frame, frequency_tolerance=0.005).findings
    assert finding.code == "frequencies_moved"


def test_significance_and_tolerances_are_options():
    frame = _shifted(5_000)
    assert drift(_WIDE, frame, distribution_tolerance=0.9).findings
    assert not any(
        f.code == "distribution_moved"
        for f in drift(_WIDE, frame, distribution_tolerance=0.95).findings
    )
    lax = drift(_WIDE, _shifted(50), significance=0.5)
    assert len(lax.findings) >= len(drift(_WIDE, _shifted(50)).findings)


@pytest.mark.parametrize(
    "option, value",
    [
        ("significance", 0.0),
        ("significance", 1.0),
        ("frequency_tolerance", 1.5),
        ("distribution_tolerance", -0.1),
    ],
)
def test_an_option_outside_its_range_is_refused(option, value):
    with pytest.raises(ValueError, match=option):
        DriftOptions(**{option: value})


def test_a_distribution_on_list_elements_is_drawn_and_compared_as_elements():
    spec = TableSpec(
        "T",
        {
            "xs": ColSpec(
                pl.List(pl.Float64),
                bounds=(0, 1),
                distribution="beta",
                distribution_params={"alpha": 2, "beta": 5},
                list_length=(2, 4),
            )
        },
    )
    own = generate(spec, 5_000, seed=3)
    assert drift(spec, own).unchanged
    flat = own.with_columns(pl.col("xs").list.eval(pl.element() * 0 + 0.9))
    (finding,) = drift(spec, flat).findings
    assert finding.code == "distribution_moved"


def test_a_value_a_rule_leaves_out_of_every_row_is_not_unseen():
    """The rule gives every row 1, so 2 and 3 never appear in the spec's own
    output -- which used to be `cardinality_moved`, weighed as though each
    were drawn a third of the time."""
    spec = TableSpec(
        "R",
        {
            "k": ColSpec(pl.Int64, bounds=(0, 9)),
            "v": ColSpec(
                pl.Int64,
                choices=[1, 2, 3],
                rules=[ColRule(when=col("k") >= 0, choices=[1])],
            ),
        },
    )
    assert drift(spec, generate(spec, 5_000, seed=1)).unchanged


def test_a_distribution_over_values_of_the_wrong_dtype_is_left_to_dtype():
    spec = TableSpec(
        "T",
        {
            "x": ColSpec(
                pl.Float64,
                bounds=(0, 1),
                distribution="beta",
                distribution_params={"alpha": 2, "beta": 2},
            )
        },
    )
    frame = pl.DataFrame({"x": ["0.5", "0.2"]})
    assert [f.code for f in drift(spec, frame).findings] == ["dtype_changed"]


def test_a_file_that_validates_has_not_drifted_on_dtype():
    """What a CSV hands back -- a String for an Enum, a Datetime for a
    Date -- validates as it is, so it is no finding unless dtypes are held
    strictly."""
    frame = generate(_WIDE, 2_000, seed=8).with_columns(
        pl.col("status").cast(pl.String), pl.col("day").cast(pl.Datetime)
    )
    assert drift(_WIDE, frame).unchanged
    strict = drift(_WIDE, frame, strict_dtypes=True)
    assert sorted(f.key for f in strict.findings) == ["day__dtype", "status__dtype"]


def test_a_foreign_keys_null_rate_is_still_watched():
    """A foreign key keeps the null rate it was declared with, so a moved
    one is real -- missing references -- and still reported."""
    spec = TableSpec(
        "F",
        {
            "id": ColSpec(pl.Int64, unique=True, bounds=(0, 10**6)),
            "ref": ColSpec(pl.Int64, nullable=True, null_probability=0.1),
        },
        foreign_keys=[ForeignKey("ref", references="self", ref_columns="id")],
    )
    own = generate(spec, 5_000, seed=4)
    assert drift(spec, own).unchanged
    holed = own.with_columns(
        ref=pl.when(pl.int_range(pl.len()) % 2 == 0).then(None).otherwise(pl.col("ref"))
    )
    assert [f.code for f in drift(spec, holed).findings] == ["null_rate_moved"]


_COUNTRIES = [
    "GB", "FR", "DE", "ES", "IT", "NL", "BE", "PT", "IE", "SE", "NO", "DK", "FI",
    "PL", "CZ", "AT", "CH", "HU", "GR", "RO", "BG", "HR", "SI", "SK", "US",
]  # fmt: skip


def test_a_finite_formats_codes_are_not_values_that_should_appear():
    """`format="iso_country"` claims a valid code, not every code: a format
    promises syntax, not existence. 0.14.0 counted the 249 codes a file did
    not hold as declared values never seen."""
    spec = TableSpec("C", {"c": ColSpec(pl.String, format="iso_country")})
    frame = pl.DataFrame({"c": np.random.default_rng(0).choice(_COUNTRIES, 20_000)})
    assert drift(spec, frame).unchanged


def test_a_finite_formats_extra_values_are_declared_values():
    spec = TableSpec(
        "C",
        {"c": ColSpec(pl.String, format="iso_country", extra_values={"UK (ISO)": 0.2})},
    )
    frame = pl.DataFrame({"c": np.random.default_rng(0).choice(_COUNTRIES, 5_000)})
    (finding,) = drift(spec, frame).findings
    assert finding.code == "cardinality_moved"
    assert finding.details == {"unseen": ["UK (ISO)"], "declared": 1, "observed": 0}


def test_choices_and_categories_still_report_what_never_appears():
    spec = TableSpec(
        "C",
        {
            "e": ColSpec(pl.Enum(["a", "b", "c"])),
            "s": ColSpec(pl.String, choices=["x", "y"]),
        },
    )
    frame = pl.DataFrame(
        {"e": pl.Series(["a"] * 2_000).cast(spec["e"].dtype), "s": ["x"] * 2_000}
    )
    assert sorted(f.key for f in drift(spec, frame).findings) == [
        "e__unseen",
        "s__unseen",
    ]


def _source(rows: int) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    amount = rng.lognormal(3, 0.8, rows)
    amount[rng.random(rows) < 0.03] = np.nan
    return pl.DataFrame(
        {
            "id": np.arange(rows),
            "amount": amount,
            "age": np.clip(rng.normal(40, 12, rows).round(), 18, 90).astype(np.int64),
            "status": rng.choice(["NEW", "PAID", "SHIPPED"], rows, p=[0.7, 0.2, 0.1]),
            "flag": rng.random(rows) < 0.2,
            "email": [f"user{i}@example.com" for i in rng.integers(0, 5_000, rows)],
            "country": rng.choice(_COUNTRIES, rows),
            "currency": rng.choice(["GBP", "EUR", "USD"] * 7 + ["CHF"], rows),
            "day": [
                dt.date(2024, 1, 1) + dt.timedelta(days=int(d))
                for d in rng.integers(0, 365, rows)
            ],
            "note": [
                None if r < 0.1 else f"note {int(r * 1e6)}" for r in rng.random(rows)
            ],
        }
    )


@pytest.mark.parametrize("rows", [500, 20_000])
def test_a_source_does_not_drift_from_its_own_profile(rows):
    """The other half of the promise: data a spec was profiled from is data
    the spec describes. A country column used to break it, its 249 unseen
    codes reported."""
    source = _source(rows)
    for spec in (profile(source), FrameSpec.from_dataframe(source).spec):
        assert drift(spec, source).unchanged, drift(spec, source).findings
