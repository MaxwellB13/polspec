"""`ColRule`: conditional values applied as a vectorised pass after generation.

Covers what a rule may declare, which rows it touches, the `col()`
predicates `when` accepts, and that rules behave the same under
`method="cartesian"`.
"""

import datetime as dt
from decimal import Decimal

import polars as pl
import pytest
from polspec import (
    Bound,
    ColRule,
    ColSpec,
    FrameSpec,
    SpecError,
    TableSpec,
    col,
    from_dict,
    generate,
    generate_batches,
    inspect,
    to_dict,
)

# ---------------------------------------------------------------------------
# single rules
# ---------------------------------------------------------------------------


class RuledSource(FrameSpec):
    enum_1 = ColSpec(dtype=pl.Enum(["A", "B", "C"]), nullable=False)
    enum_2 = ColSpec(
        dtype=pl.Enum(["X", "Y", "Z"]),
        nullable=False,
        rules=(ColRule(when=col("enum_1").is_in(["A", "B"]), choices=["X", "Y"]),),
    )


def test_rule_restricts_matching_rows():
    df = RuledSource.generate(2_000, seed=42)
    violations = df.filter(
        pl.col("enum_1").is_in(["A", "B"]) & ~pl.col("enum_2").is_in(["X", "Y"])
    )
    assert violations.height == 0


def test_rule_does_not_affect_unmatched_rows():
    df = RuledSource.generate(5_000, seed=42)
    unrestricted = set(df.filter(pl.col("enum_1") == "C")["enum_2"].unique().to_list())
    assert unrestricted == {"X", "Y", "Z"}


def test_rule_is_deterministic_given_seed():
    df_a = RuledSource.generate(1_000, seed=7)
    df_b = RuledSource.generate(1_000, seed=7)
    assert df_a.equals(df_b)


class MultiRuleSource(FrameSpec):
    enum_1 = ColSpec(dtype=pl.Enum(["A", "B", "C"]), nullable=False)
    enum_2 = ColSpec(
        dtype=pl.Enum(["X", "Y", "Z"]),
        nullable=False,
        rules=(
            ColRule(when=col("enum_1") == "A", choices=["X"]),
            ColRule(when=col("enum_1").is_in(["A", "B"]), choices=["Y"]),
        ),
    )


def test_multiple_rules_first_match_wins():
    df = MultiRuleSource.generate(3_000, seed=3)
    # enum_1=="A" matches both rules; the first (choices=["X"]) must win.
    a_values = set(df.filter(pl.col("enum_1") == "A")["enum_2"].unique().to_list())
    assert a_values == {"X"}
    # enum_1=="B" only matches the second rule.
    b_values = set(df.filter(pl.col("enum_1") == "B")["enum_2"].unique().to_list())
    assert b_values == {"Y"}


class NumericRuleSource(FrameSpec):
    enum_1 = ColSpec(dtype=pl.Enum(["A", "B", "C"]), nullable=False)
    int_1 = ColSpec(
        dtype=pl.Int64,
        bounds=Bound(-100, 100),
        nullable=False,
        rules=(ColRule(when=col("enum_1") == "C", choices=[0, 1, 2]),),
    )


def test_rule_on_numeric_column():
    df = NumericRuleSource.generate(3_000, seed=5)
    c_values = set(df.filter(pl.col("enum_1") == "C")["int_1"].to_list())
    assert c_values <= {0, 1, 2}


def test_rule_applies_under_cartesian_method():
    df = RuledSource.generate(n=1, method="cartesian", seed=1)
    violations = df.filter(
        pl.col("enum_1").is_in(["A", "B"]) & ~pl.col("enum_2").is_in(["X", "Y"])
    )
    assert violations.height == 0


def test_rule_with_zero_rows():
    df = RuledSource.generate(0, seed=1)
    assert df.height == 0
    assert df.schema == RuledSource.schema()


# ---------------------------------------------------------------------------
# what a rule may declare
# ---------------------------------------------------------------------------


def test_colrule_rejects_choices_outside_enum_categories():
    with pytest.raises(SpecError, match="not among this column's Enum categories"):
        ColSpec(
            dtype=pl.Enum(["X", "Y", "Z"]),
            rules=(ColRule(when=col("enum_1") == "A", choices=["NOT_A_CATEGORY"]),),
        )


def test_colrule_rejects_malformed_when():
    with pytest.raises(SpecError, match="must be a predicate"):
        ColRule(when="not a dict", choices=["X"])


def test_colrule_rejects_the_removed_dict_condition():
    """The one-column dict was the only other spelling; `col()` is the one
    that survived, and the refusal says so.
    """
    with pytest.raises(SpecError, match="must be a predicate built with col") as info:
        ColRule(when={"column": "x", "equals": 1}, choices=["X"])
    assert "col('x') == ..." in str(info.value)


def test_colrule_rejects_empty_choices():
    with pytest.raises(SpecError, match="must not be empty"):
        ColRule(when=col("x") == 1, choices=[])


# ---------------------------------------------------------------------------
# when operators
# ---------------------------------------------------------------------------


def test_expanded_rule_operations():
    class ComplexRules(FrameSpec):
        score = ColSpec(dtype=pl.Int32, bounds=(0, 100), nullable=False)
        optional_val = ColSpec(dtype=pl.Float64, bounds=(0.0, 10.0), nullable=True)
        tier = ColSpec(
            dtype=pl.String,
            nullable=False,
            rules=(
                ColRule(when=col("score") < 50, choices=["Low"]),
                ColRule(when=col("score").is_between(50, 79), choices=["Mid"]),
                ColRule(when=col("score") >= 80, choices=["High"]),
            ),
        )
        status = ColSpec(
            dtype=pl.String,
            nullable=False,
            rules=(
                ColRule(
                    when=col("optional_val").is_null(),
                    choices=["Missing"],
                ),
                ColRule(
                    when=col("optional_val").is_not_null(),
                    choices=["Present"],
                ),
            ),
        )

    df = ComplexRules.generate(5_000, seed=42)

    low_check = df.filter(pl.col("score") < 50)["tier"].unique().to_list()
    assert low_check == ["Low"]

    mid_check = df.filter(pl.col("score").is_between(50, 79))["tier"].unique().to_list()
    assert mid_check == ["Mid"]

    high_check = df.filter(pl.col("score") >= 80)["tier"].unique().to_list()
    assert high_check == ["High"]

    missing_check = (
        df.filter(pl.col("optional_val").is_null())["status"].unique().to_list()
    )
    assert missing_check == ["Missing"]

    present_check = (
        df.filter(pl.col("optional_val").is_not_null())["status"].unique().to_list()
    )
    assert present_check == ["Present"]


def test_rule_referencing_unknown_column_raises():
    with pytest.raises(SpecError, match="references unknown column"):

        class BadRule(FrameSpec):
            x = ColSpec(
                dtype=pl.Int32,
                rules=(ColRule(when=col("non_existent") == 1, choices=[0]),),
            )


def test_colrule_weighted_choices():
    class RuleWeightedSpec(FrameSpec):
        segment = ColSpec(dtype=pl.Enum(["standard", "premium"]))
        reward = ColSpec(
            dtype=pl.String,
            rules=(
                ColRule(
                    when=col("segment") == "standard",
                    choices={"voucher": 0.9, "gift": 0.1},
                ),
                ColRule(
                    when=col("segment") == "premium",
                    choices={"gift": 0.3, "vip_pass": 0.7},
                ),
            ),
        )

    df = RuleWeightedSpec.generate(30_000, seed=42)
    standard_df = df.filter(pl.col("segment") == "standard")
    voucher_ratio = (
        standard_df.filter(pl.col("reward") == "voucher").height / standard_df.height
    )
    assert 0.88 <= voucher_ratio <= 0.92

    premium_df = df.filter(pl.col("segment") == "premium")
    vip_ratio = (
        premium_df.filter(pl.col("reward") == "vip_pass").height / premium_df.height
    )
    assert 0.67 <= vip_ratio <= 0.73


# ---------------------------------------------------------------------------
# nulls
# ---------------------------------------------------------------------------


def test_a_rule_leaves_a_null_a_null():
    """The column's nullability was decided when it was drawn, at the declared
    rate; a rule says what a value on a matched row is, which is all
    validation checks it against. So a nullable ruled column keeps its rate."""

    class S(FrameSpec):
        flag = ColSpec(pl.Boolean)
        ruled = ColSpec(
            pl.Int64,
            bounds=(0, 100),
            nullable=True,
            null_probability=0.5,
            rules=[ColRule(when=col("flag"), choices=tuple(range(50, 100)))],
        )

    df = S.generate(2_000, seed=1)
    assert 850 < df["ruled"].null_count() < 1_150
    matched = df.filter(pl.col("flag") & pl.col("ruled").is_not_null())["ruled"]
    assert matched.min() >= 50, "the rule still holds on every matched value"
    S.validate(df)


def test_a_rule_that_cannot_be_evaluated_stops_the_rules_after_it():
    """First match wins, so each rule governs only the rows no earlier rule
    claimed. With the first rule's column absent, which rows it claimed is
    unknown -- and checking the second anyway reported a row the first had
    rewritten as the second's failure."""
    spec = TableSpec(
        "Carriers",
        {
            "region": ColSpec(pl.String),
            "qty": ColSpec(pl.Int64),
            "carrier": ColSpec(
                pl.String,
                rules=[
                    ColRule(when=col("region") == "UK", choices=["RM"]),
                    ColRule(when=col("qty") > 0, choices=["UPS"]),
                ],
            ),
        },
    )
    # Row 0 is a UK row the first rule rewrote; `region` did not arrive.
    frame = pl.DataFrame({"qty": [1, 1], "carrier": ["RM", "UPS"]})
    assert inspect(spec, frame, missing_cols="allow").passed
    # With every column present, both rules are checked as before.
    full = frame.with_columns(region=pl.Series(["UK", "US"]))
    assert inspect(spec, full).passed
    wrong = full.with_columns(carrier=pl.Series(["RM", "RM"]))
    assert [f.code for f in inspect(spec, wrong)] == ["rule"]


# ---------------------------------------------------------------------------
# a rule that writes nulls
# ---------------------------------------------------------------------------


_NULLED = {
    "string": {"dtype": pl.String},
    "enum": {"dtype": pl.Enum(["x", "y"])},
    "int": {"dtype": pl.Int64, "bounds": (1, 9)},
    "float": {"dtype": pl.Float64, "bounds": (0, 1)},
    "decimal": {"dtype": pl.Decimal(10, 2), "bounds": (Decimal(1), Decimal(9))},
    "date": {
        "dtype": pl.Date,
        "bounds": (dt.date(2026, 1, 1), dt.date(2026, 12, 31)),
    },
}


@pytest.mark.parametrize("case", _NULLED)
def test_a_rule_choosing_none_makes_its_rows_null(case):
    """A bounded column raised a bare TypeError here, comparing None to its
    bounds, and an Enum refused None as though it were a category."""
    spec = TableSpec(
        "T",
        {
            "k": ColSpec(pl.Enum(["a", "b"])),
            "v": ColSpec(
                nullable=True,
                null_probability=0,
                rules=[ColRule(when=col("k") == "a", choices=[None])],
                **_NULLED[case],
            ),
        },
    )
    frame = generate(spec, 500, seed=1)
    assert (frame["v"].is_null() == (frame["k"] == "a")).all()
    assert inspect(spec, frame).passed
    batches = pl.concat(generate_batches(spec, 500, batch_size=100, seed=1))
    assert batches.equals(frame)
    assert from_dict(to_dict(spec)) == spec

    filled = frame.with_columns(pl.col("v").fill_null(strategy="forward"))
    filled = filled.with_columns(pl.col("v").fill_null(strategy="backward"))
    (finding,) = inspect(spec, filled)
    assert finding.code == "rule"
    assert finding.count == (frame["k"] == "a").sum()


def test_a_rule_may_choose_none_among_values():
    spec = TableSpec(
        "T",
        {
            "k": ColSpec(pl.Enum(["a", "b"])),
            "v": ColSpec(
                pl.Int64,
                bounds=(1, 9),
                nullable=True,
                null_probability=0,
                rules=[ColRule(when=col("k") == "a", choices={None: 3, 5: 1})],
            ),
        },
    )
    frame = generate(spec, 4_000, seed=1)
    matched = frame.filter(pl.col("k") == "a")["v"]
    assert set(matched.to_list()) == {None, 5}
    assert 0.7 < matched.null_count() / len(matched) < 0.8
    assert inspect(spec, frame).passed


@pytest.mark.parametrize("bounds", [None, (1, 9)])
def test_a_rule_choosing_none_needs_a_nullable_column(bounds):
    """It was accepted, and generated a frame its own spec refused."""
    with pytest.raises(SpecError, match="not nullable"):
        ColSpec(
            pl.Int64,
            bounds=bounds,
            nullable=False,
            rules=[ColRule(when=col("k") == "a", choices=[None])],
        )


def test_none_among_a_bounded_columns_own_choices_is_refused_by_name():
    with pytest.raises(SpecError, match="null_probability"):
        ColSpec(pl.Int64, bounds=(1, 9), nullable=True, choices=[1, None])
