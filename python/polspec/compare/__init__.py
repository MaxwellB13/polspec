"""Drift as a report: what changed between two specs, or between a spec and data.

`validate()` answers yes or no. This package answers *what moved*:

    diff(old, new)      # two declarations -- a spec file in a pull request
    drift(spec, df)     # a declaration and a frame -- last night's load

Both produce one `DriftReport`, whose findings carry a `severity`: a
finding is *breaking* when data that satisfied the old side could fail the
new one, and *compatible* otherwise. That is one mechanical rule -- the
question validation would answer -- so a CI gate can fail on `breaking`
and let a widened bound through.

What drift does not measure is what validation already does: uniqueness,
composite keys, foreign keys and checks are pass/fail claims about rows,
not summaries that move. `drift()` reports on columns; `validate()` is
still the verdict.

What is public here is exported from `polspec` itself.

Internal: not part of the public API.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypedDict, Unpack

import polars as pl

from polspec import frames
from polspec._options import options_from
from polspec._skew import moved
from polspec.compare.data import Observed
from polspec.compare.fields import Pair, compare_column, compare_table
from polspec.compare.report import DriftCode, DriftFinding, DriftReport, Severity
from polspec.frames import Frame, to_eager
from polspec.pass_order import passes_of
from polspec.tablespec import TableSpec, as_table_spec, require_columns

__all__ = [
    "DriftCode",
    "DriftFinding",
    "DriftOptions",
    "DriftReport",
    "Severity",
    "diff",
    "drift",
]


# Rows a frame needs before its columns are measured at once.
AT_ONCE_ROWS = 100_000


@dataclass(frozen=True, slots=True, kw_only=True)
class DriftOptions:
    """What counts as drift, said once.

    A rate, a set of frequencies or a distribution is reported as moved only
    when the move is both *significant* -- unlikely to be sampling noise at
    the number of rows measured -- and at least as large as its tolerance.
    Fifty rows cannot trip a finding on noise, and ten million cannot trip
    one on a difference too small to matter. Each column's tests are run at
    `significance`, uncorrected for how many columns there are: a frame of a
    hundred columns, each tested once at 0.001, expects a false alarm about
    one run in ten.

    Parameters
    ----------
    significance : float, default 0.001
        The false-alarm rate of each statistical test: how unlikely a move
        must be, were the declaration exactly right, before it is reported.
    null_rate_tolerance : float, default 0.05
        The smallest move of a null rate -- or an element null rate, or a
        NaN share -- worth reporting (`null_rate_moved`, `nan_rate_moved`).
        Absolute, not relative: a relative tolerance is unstable near zero.
    frequency_tolerance : float, default 0.05
        The smallest move of a weighted column's frequencies worth
        reporting (`frequencies_moved`), as the total variation distance:
        half the summed gap between observed and declared shares.
    distribution_tolerance : float, default 0.05
        The smallest move of a declared distribution worth reporting
        (`distribution_moved`), as the Kolmogorov-Smirnov distance between
        the values and a sample drawn from the declaration.
    skew_tolerance : float, default 0.1
        The smallest move of a foreign key's `skew` worth reporting
        (`skew_moved`), as the difference between the two. *Added in 2.5.*
    unseen_values : bool, default True
        Whether to report declared `choices` or `Enum` categories the data
        never holds (`cardinality_moved`) -- each only when, at its declared
        share, never seeing it is itself unlikely at `significance`.
    strict_dtypes : bool, default False
        The same switch as `ValidationOptions.strict_dtypes`, and decided by
        the same function: whether a `dtype_changed` is breaking.
    max_samples : int, default 10
        How many offending values a finding's `details` carry.

    Examples
    --------
    >>> spec = TableSpec("Orders", {"note": ColSpec(pl.String, nullable=True, null_probability=0.1)})
    >>> frame = pl.DataFrame({"note": ["a", None, None, None] * 250})  # 75% null, not 10%
    >>> [f.code for f in drift(spec, frame).findings]
    ['null_rate_moved']
    >>> lenient = DriftOptions(null_rate_tolerance=0.7)  # a move of up to 70 points is fine
    >>> [f.code for f in drift(spec, frame, options=lenient).findings]
    []
    """

    significance: float = 0.001
    null_rate_tolerance: float = 0.05
    frequency_tolerance: float = 0.05
    distribution_tolerance: float = 0.05
    skew_tolerance: float = 0.1
    unseen_values: bool = True
    strict_dtypes: bool = False
    max_samples: int = 10

    def __post_init__(self) -> None:
        if not 0.0 < self.significance < 1.0:
            raise ValueError(
                f"significance must be between 0 and 1, exclusive; got {self.significance!r}"
            )
        for name in (
            "null_rate_tolerance",
            "frequency_tolerance",
            "distribution_tolerance",
            "skew_tolerance",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(
                    f"{name} must be between 0 and 1, got {getattr(self, name)!r}"
                )
        if self.max_samples < 0:
            raise ValueError(
                f"max_samples must be non-negative, got {self.max_samples!r}"
            )


class DriftKeywords(TypedDict, total=False):
    """`DriftOptions` as keywords, each by its field's name -- what `drift`,
    `diff` and the `FrameSpec` facades take. See `DriftOptions` for what each
    means and its default."""

    significance: float
    null_rate_tolerance: float
    frequency_tolerance: float
    distribution_tolerance: float
    skew_tolerance: float
    unseen_values: bool
    strict_dtypes: bool
    max_samples: int


def _options_from(
    options_obj: DriftOptions | None = None, /, **options: Any
) -> DriftOptions:
    return options_from(DriftOptions, options_obj, options, what="drift")


def _table_finding(
    code: DriftCode,
    severity: Severity,
    key: str,
    message: str,
    columns: tuple[str, ...],
    **details: Any,
) -> DriftFinding:
    return DriftFinding(
        code=code,
        severity=severity,
        key=key,
        message=message,
        columns=columns,
        details=details,
    )


def _skew_findings(
    table: TableSpec, frame: pl.DataFrame, opts: DriftOptions
) -> list[DriftFinding]:
    """Each foreign key that declares a skew the frame's rows do not have."""
    findings = []
    for fk in table.foreign_keys:
        if not fk.skew or not all(name in frame.columns for name in fk.columns):
            continue
        keys = frame.select(frames.columns(fk.columns)).drop_nulls()
        counts = keys.group_by(pl.all()).len(name=frames.fresh("rows", keys.columns))
        rows = counts.to_series(counts.width - 1)
        measured = moved(rows, fk.skew, every_parent=fk.every_parent)
        if measured is None:
            continue
        found, p_value = measured
        if p_value >= opts.significance or abs(found - fk.skew) < opts.skew_tolerance:
            continue
        busiest = rows.sort()[-1] / keys.height
        findings.append(
            _table_finding(
                "skew_moved",
                "compatible",
                f"foreign_key:{fk.name}__skew",
                f"ForeignKey {fk.name!r}: its parents share its rows at a skew of "
                f"about {found:.2f}, declared {fk.skew:g}; the busiest has "
                f"{busiest:.1%} of them. Declare the skew it has, or fix the source",
                fk.columns,
                old=fk.skew,
                new=round(found, 2),
                busiest_share=busiest,
                p_value=p_value,
                tolerance=opts.skew_tolerance,
            )
        )
    return findings


def diff(
    old: TableSpec | type,
    new: TableSpec | type,
    *,
    renames: Mapping[str, str] | None = None,
    options: DriftOptions | None = None,
    **keywords: Unpack[DriftKeywords],
) -> DriftReport:
    """What changed between two declarations, as a `DriftReport`.

    Parameters
    ----------
    old, new : TableSpec | FrameSpec class
        The two declarations. A spec's name is not compared: the report is
        about what the two say, not what they are called.
    renames : mapping, optional
        Columns renamed between the two, `{old_name: new_name}`. Applied to
        `old` first, through `TableSpec.rename`, so a rename is reported
        as `column_renamed` rather than as a column removed and another
        added. The caller asserts the rename; nothing is guessed from
        similar names.
    options : DriftOptions, optional
        Only `strict_dtypes` is read when diffing two specs.
    **keywords
        The fields of `DriftOptions`, one at a time, instead of `options`.

    Notes
    -----
    A finding is *breaking* when a frame that satisfied `old` could fail
    `new`: a narrowed domain, a dropped nullability, a column added (a frame
    that lacks it fails `missing_cols="raise"`), a constraint added. A
    widened domain or a removed constraint is *compatible*.

    Examples
    --------
    >>> old = TableSpec("Orders", {"total": ColSpec(pl.Float64, bounds=(0, 100))})
    >>> new = TableSpec("Orders", {"total": ColSpec(pl.Float64, bounds=(0, 50))})
    >>> report = diff(old, new)
    >>> [(finding.code, finding.severity) for finding in report.findings]
    [('domain_narrowed', 'breaking')]
    """
    old_spec, new_spec = as_table_spec(old), as_table_spec(new)
    opts = _options_from(options, **keywords)
    findings: list[DriftFinding] = []

    if renames:
        old_spec = old_spec.rename(renames)
        findings.extend(
            _table_finding(
                "column_renamed",
                "compatible",
                f"column:{before}",
                f"Column '{before}' renamed to '{after}'",
                (before, after),
                old=before,
                new=after,
            )
            for before, after in renames.items()
        )

    old_columns, new_columns = old_spec.columns, new_spec.columns
    for name in old_columns:
        if name not in new_columns:
            findings.append(
                _table_finding(
                    "column_removed",
                    "breaking",
                    f"column:{name}",
                    f"Column '{name}' removed; a frame carrying it fails "
                    "extra_cols='raise'",
                    (name,),
                )
            )
    for name in new_columns:
        if name not in old_columns:
            optional = new_columns[name].optional
            findings.append(
                _table_finding(
                    "column_added",
                    "compatible" if optional else "breaking",
                    f"column:{name}",
                    f"Column '{name}' added, optional; a frame without it still passes"
                    if optional
                    else f"Column '{name}' added; a frame without it fails "
                    "missing_cols='raise'",
                    (name,),
                )
            )
    for name, declared in old_columns.items():
        if name in new_columns:
            findings.extend(
                compare_column(Pair(name, declared, new_columns[name], opts))
            )

    findings.extend(compare_table(old_spec, new_spec))
    return DriftReport(
        kind="diff",
        old=old_spec.name,
        new=new_spec.name,
        findings=tuple(findings),
        options=opts,
    )


def drift(
    spec: TableSpec | type,
    df: Frame,
    *,
    options: DriftOptions | None = None,
    **keywords: Unpack[DriftKeywords],
) -> DriftReport:
    """How `df` has moved relative to what `spec` declares, as a `DriftReport`.

    Parameters
    ----------
    spec : TableSpec | FrameSpec class
        The declaration.
    df : pl.DataFrame | pl.LazyFrame
        The frame. A LazyFrame is collected: every measurement here is a
        summary of the whole column.
    options : DriftOptions, optional
        Every option at once. Cannot be combined with the keywords.
    **keywords
        The fields of `DriftOptions`, one at a time. Cannot be combined
        with `options`; an unknown name raises `TypeError` naming the
        closest match.

    Notes
    -----
    A finding is *breaking* when this frame fails this spec on that column:
    values outside the domain, a bound exceeded, nulls where none are
    allowed, a format not matched. A null rate that moved within a nullable
    column, or declared values the data never holds, is *compatible* -- the
    data still validates; the declaration has stopped describing it well.

    Uniqueness, composite keys, foreign keys and checks are not measured
    here; they are pass/fail claims that `validate()` already reports. A
    foreign key's `skew` is no such claim, and is.

    Examples
    --------
    >>> spec = TableSpec("Orders", {"total": ColSpec(pl.Float64, bounds=(0, 100))})
    >>> report = drift(spec, pl.DataFrame({"total": [10.0, 250.0]}))
    >>> [(finding.code, finding.severity) for finding in report.findings]
    [('bounds_exceeded', 'breaking')]
    >>> print(report)
    Drift: 1 breaking, 0 compatible, DataFrame against 'Orders'
      - [breaking] Column 'total': values escape bounds [0, 100]: max found 250.0 by 150.0 above. Widen the bounds, or fix the source
    """
    table = as_table_spec(spec)
    require_columns(table)
    opts = _options_from(options, **keywords)
    frame = to_eager(df)
    findings: list[DriftFinding] = []
    # A column a pass writes is not held to the claims that pass overrides
    # -- a rule's weights, a hierarchy's null rate: see `Pass.overrides`.
    overridden: dict[str, frozenset[str]] = {}
    for p in passes_of(table):
        for column in p.writes:
            overridden[column] = overridden.get(column, frozenset()) | p.overrides

    present = frame.columns
    for name in present:
        if name not in table.columns:
            findings.append(
                _table_finding(
                    "column_added",
                    "breaking",
                    f"column:{name}",
                    f"Column '{name}' is in the data but not the spec; it fails "
                    "extra_cols='raise'. Declare it, or drop it",
                    (name,),
                )
            )
    measured = [name for name in table.columns if name in present]
    observed = dict(
        zip(
            measured,
            frames.for_each(
                measured,
                lambda name: Observed.of(frame[name], table.columns[name], opts),
                at_once=frame.height >= AT_ONCE_ROWS,
            ),
            strict=True,
        )
    )
    for name, declared in table.columns.items():
        if name not in present and declared.optional:
            continue  # it may be absent; nothing about it can be measured
        if name not in present:
            findings.append(
                _table_finding(
                    "column_removed",
                    "breaking",
                    f"column:{name}",
                    f"Column '{name}' is declared but not in the data; it fails "
                    "missing_cols='raise'",
                    (name,),
                )
            )
            continue
        findings.extend(
            compare_column(
                Pair(
                    name,
                    declared,
                    observed[name],
                    opts,
                    overridden=overridden.get(name, frozenset()),
                )
            )
        )

    findings.extend(_skew_findings(table, frame, opts))

    return DriftReport(
        kind="drift",
        old=table.name,
        new="DataFrame" if isinstance(df, pl.DataFrame) else "LazyFrame",
        findings=tuple(findings),
        options=opts,
    )
