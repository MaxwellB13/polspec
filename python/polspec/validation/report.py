"""What validation found, as data.

A `Finding` is one violation of one claim: which check, which columns, how
many rows, a few sample values, and, for row-level findings, a way to get
the offending rows back as a frame. A `ValidationReport` is every finding
for one frame against one spec, with the frame kept lazily so nothing is
materialised until asked for.

Internal: not part of the public API.
"""

from __future__ import annotations

import base64
import datetime
import decimal
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import polars as pl

from polspec import frames
from polspec._frozen import FrozenDict
from polspec.constants import FILLED_IN
from polspec.errors import ValidationError

if TYPE_CHECKING:
    from polspec.validation import ValidationOptions

# The shape of `ValidationReport.to_dict()`, and so of `polspec validate
# --json`: raised when a key is renamed, removed or changes type, not when
# one is added.
SCHEMA_VERSION = 1

FindingCode = Literal[
    "extra_columns",
    "missing_columns",
    "dtype",
    "nullability",
    "nan",
    "choices",
    "bounds",
    "string_length",
    "list_length",
    "format",
    "pattern",
    "rule",
    "derived",
    "validator",
    "unique",
    "unique_together",
    "check",
    "foreign_key",
    "foreign_key_unresolved",
    "childless_parent",
    "hierarchy_multi_parent",
    "hierarchy_cycle",
    "hierarchy_depth",
    "hierarchy_kind",
    "order",
    "row_count",
]
"""The code of a `Finding`: what kind of claim it found broken. The full list,
with what raises each, is on the *Errors and findings* page."""

FINDING_COLUMN = "__polspec_finding"
"""The column `failing_rows()` adds, naming the claim each row broke."""

# A row's position while `passing_rows()` works out which rows were found;
# never in what it returns.
_ROW_INDEX = "__polspec_row"


def json_value(value: Any) -> Any:
    """A JSON-serialisable stand-in for any value a finding may carry."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (datetime.date, datetime.datetime, datetime.time)):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return str(value)
    if isinstance(value, decimal.Decimal):
        return str(value)
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_value(v) for v in value]
    if isinstance(value, pl.DataType):
        return str(value)
    return repr(value)


@dataclass(frozen=True, slots=True)
class RowsWhere:
    """The rows of a frame where `mask` holds: how a finding names its
    rows, as a value -- so a report pickles, where a lambda would not."""

    mask: pl.Expr

    def __call__(self, frame: pl.LazyFrame) -> pl.LazyFrame:
        return frame.filter(self.mask)


@dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """One violation of one claim the spec makes.

    Attributes
    ----------
    code : FindingCode
        Which kind of claim was violated.
    key : str
        A stable identifier for the claim within its spec, such as
        `"total__bounds"` or `"check:total_covers_subtotal"`.
    message : str
        The human-readable description of what was violated.
    columns : tuple[str, ...]
        The columns involved; empty for structural findings.
    count : int | None
        How many rows violate the claim; `None` for structural findings.
    share : float | None
        `count` as a fraction of the frame's rows, 0 to 1; `None` where
        `count` is. *Added in 1.4.*
    samples : tuple
        Up to five offending values (or structs of values, for multi-column
        claims).
    details : Mapping
        Code-specific facts: the expected and actual dtype, the observed
        extremes, the foreign key's target.
    tolerated : bool
        Whether `tolerate=` accepts this finding: its share is at or under
        the tolerance given for it, so it does not fail the report. *Added
        in 1.7.*

    Examples
    --------
    >>> spec = TableSpec("Orders", {"total": ColSpec(pl.Float64, bounds=(0, 100))})
    >>> finding = inspect(spec, pl.DataFrame({"total": [250.0]})).findings[0]
    >>> finding.code, finding.columns, finding.count, finding.samples
    ('bounds', ('total',), 1, (250.0,))
    >>> finding.share
    1.0
    """

    code: FindingCode
    key: str
    message: str
    columns: tuple[str, ...] = ()
    count: int | None = None
    share: float | None = None
    samples: tuple[Any, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)
    tolerated: bool = False
    _locate: Callable[[pl.LazyFrame], pl.LazyFrame] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "samples", tuple(self.samples))
        object.__setattr__(self, "details", FrozenDict(self.details))

    @property
    def row_level(self) -> bool:
        """Whether this finding can name the rows that violate it."""
        return self._locate is not None

    def _rows(self, frame: pl.LazyFrame) -> pl.LazyFrame:
        """The rows of `frame` that violate this claim, lazily: what
        `ValidationReport.rows` returns."""
        if self._locate is None:
            raise ValueError(
                f"Finding {self.key!r} ({self.code}) is structural and has no rows"
            )
        return self._locate(frame)

    def to_dict(self) -> dict[str, Any]:
        """This finding as JSON-ready data."""
        return {
            "code": self.code,
            "key": self.key,
            "message": self.message,
            "columns": list(self.columns),
            "count": self.count,
            "share": self.share,
            "samples": json_value(list(self.samples)),
            "details": json_value(dict(self.details)),
            "tolerated": self.tolerated,
        }


def _share_note(finding: Finding) -> str:
    """` (2.5% of rows)`, for a finding that counts rows, and whether it was
    tolerated."""
    share = "" if finding.share is None else f" ({finding.share:.1%} of rows)"
    return f"{share} [tolerated]" if finding.tolerated else share


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Every finding for one frame against one spec.

    A collection of findings: `len()` counts them, iterating yields them, and
    like any collection it is falsy when empty -- so `if report:` means
    "something was found". `report.passed` says the opposite in words.

    Examples
    --------
    >>> spec = TableSpec("Orders", {"total": ColSpec(pl.Float64, bounds=(0, 100))})
    >>> report = inspect(spec, pl.DataFrame({"total": [10.0, 250.0]}))
    >>> report.by_code("bounds")[0].count
    1
    >>> report.to_dict()["passed"]
    False
    """

    spec_name: str
    findings: tuple[Finding, ...]
    frame: pl.LazyFrame = field(repr=False, compare=False)
    options: ValidationOptions = field(repr=False, compare=False, default=FILLED_IN)
    # Validates another frame against the same spec, options and parents:
    # what settles `passing_rows()`. None for a report built by hand, whose
    # split is the findings' rows alone.
    _recheck: Callable[[pl.LazyFrame], ValidationReport] | None = field(
        default=None, repr=False, compare=False
    )
    # The fewest rows the spec accepts, which `passing_rows()` cannot make up.
    _min_rows: int = field(default=0, repr=False, compare=False)
    # The settled split, computed once: the original positions that pass,
    # and those a later round found, with the finding that found them.
    _settled: dict[str, dict[str, pl.DataFrame]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "findings", tuple(self.findings))

    @property
    def passed(self) -> bool:
        """True when nothing was found, or only findings `tolerate=`
        accepts."""
        return not self.failures

    @property
    def failures(self) -> tuple[Finding, ...]:
        """The findings that fail the report: every one `tolerate=` does not
        accept. *Added in 1.7.*"""
        return tuple(f for f in self.findings if not f.tolerated)

    @property
    def tolerated(self) -> tuple[Finding, ...]:
        """The findings `tolerate=` accepts, which stay in the report and do
        not fail it. *Added in 1.7.*"""
        return tuple(f for f in self.findings if f.tolerated)

    def __len__(self) -> int:
        return len(self.findings)

    def __iter__(self):
        return iter(self.findings)

    def raise_if_failed(self) -> None:
        """Raises `ValidationError` carrying this report, if it failed."""
        if not self.passed:
            raise ValidationError(self)

    def by_column(self) -> dict[str, tuple[Finding, ...]]:
        """Findings grouped by column; structural findings under `""`."""
        grouped: dict[str, list[Finding]] = {}
        for finding in self.findings:
            for column in finding.columns or ("",):
                grouped.setdefault(column, []).append(finding)
        return {k: tuple(v) for k, v in grouped.items()}

    def by_code(self, code: FindingCode) -> tuple[Finding, ...]:
        """Every finding of one kind, such as `"bounds"` or `"foreign_key"`."""
        return tuple(f for f in self.findings if f.code == code)

    def rows(self, finding: Finding) -> pl.LazyFrame:
        """The rows violating one finding, lazily."""
        return finding._rows(self.frame)

    def failing_rows(self, *, once: bool = False) -> pl.LazyFrame:
        """Every row that violates a row-level finding, lazily, with a
        `__polspec_finding` column (`FINDING_COLUMN`) naming what it broke.

        Parameters
        ----------
        once : bool, default False
            By default a row violating several claims appears once per
            claim, its finding column naming one -- the shape to group or
            filter by claim. With `once=True` each row appears once, in the
            frame's order, its finding column naming every claim it broke,
            comma-separated: the quarantine view, which with
            `passing_rows()` splits a frame exactly. `polspec validate
            --failing` writes this view.

        Raises
        ------
        ValueError
            When the frame already has a column named `FINDING_COLUMN`,
            which these rows would lose.
        """
        if once:
            return self._failing_once()
        self._require_finding_column_free()
        parts = [
            f._rows(self.frame).with_columns(pl.lit(f.key).alias(FINDING_COLUMN))
            for f in self.findings
            if f.row_level
        ]
        if not parts:
            return self.frame.clear().with_columns(
                pl.lit(None, dtype=pl.String).alias(FINDING_COLUMN)
            )
        return pl.concat(parts, how="vertical_relaxed")

    def _failing_once(self) -> pl.LazyFrame:
        """Every row that violates a row-level finding, once and in the
        frame's order, its `__polspec_finding` naming each finding it
        violates, comma-separated in the report's order -- the quarantine
        file `polspec validate --failing` writes, which with
        `passing_rows()` splits a frame exactly."""
        row_level = [f for f in self.findings if f.row_level]
        if not row_level:
            return self.failing_rows()
        self._require_finding_column_free()
        index = self._row_index()
        indexed = self.frame.with_row_index(index)
        hits = pl.concat(
            [
                f._rows(indexed).select(
                    index, pl.lit(f.key, dtype=pl.String).alias(FINDING_COLUMN)
                )
                for f in row_level
            ]
        )
        later = self._settle(index)["later"]
        if later.height:
            hits = pl.concat([hits, later.lazy()])
        named = hits.group_by(index, maintain_order=True).agg(
            frames.column(FINDING_COLUMN).unique(maintain_order=True).str.join(",")
        )
        return indexed.join(named, on=index, how="inner").sort(index).drop(index)

    def _row_index(self) -> str:
        """A row index's name, one the frame does not already have."""
        return frames.fresh(_ROW_INDEX, self.frame.collect_schema().names())

    def _require_finding_column_free(self) -> None:
        """`FINDING_COLUMN` names the findings a row breaks; a frame that has
        a column of that name would lose it to them, so it is refused."""
        if FINDING_COLUMN in self.frame.collect_schema().names():
            raise ValueError(
                f"The frame has a column named {FINDING_COLUMN!r}, which is "
                "where failing rows name the claims they break "
                "(`polspec.validation.FINDING_COLUMN`); rename it to list "
                "failing rows"
            )

    def passing_rows(self) -> pl.LazyFrame:
        """The rows that pass: a frame the spec accepts, lazily and in the
        frame's order.

        First every row no finding touched. Some claims are about rows in
        relation to other rows -- an order, a key into the frame's own rows
        -- and taking the found rows away can break them in the rows that
        are left: a row whose parent was removed, rows no longer in order.
        So what is left is validated again, and any row that now fails is
        taken away too, until nothing more is found. With
        `failing_rows(once=True)` -- which names those later rows by the
        claim they broke -- the two split a frame exactly.

        Raises `ValueError` when a structural finding (a wrong `dtype`,
        `missing_columns`, `extra_columns`, `foreign_key_unresolved`,
        `childless_parent`, `row_count`) is in the report: that is a verdict
        on the whole frame, not on rows, so there is no row-level answer to
        give. So it does when taking the failing rows out leaves a parent
        childless whose key says `every_parent=True`. A `dtype`
        finding about values the declared dtype cannot hold has rows, and
        does not raise. It raises too when fewer rows pass than the spec's
        `rows` allow, as no frame of what passed would be accepted.
        """
        structural = [f.key for f in self.findings if not f.row_level]
        if structural:
            raise ValueError(
                f"passing_rows() needs row-level findings only, but "
                f"{', '.join(structural)} judge the whole frame; fix those first"
            )
        if not self.findings:
            return self.frame
        index = self._row_index()
        settled = self._settle(index)
        passing, lost = settled["passing"], settled["lost"]["message"].to_list()
        if lost:
            raise ValueError(
                "passing_rows() found rows that pass, but not a frame that does: "
                f"with the failing rows taken out, {'; '.join(lost)}"
            )
        if passing.height < self._min_rows:
            raise ValueError(
                f"passing_rows() found {passing.height} passing row(s), but "
                f"{self.spec_name} needs at least {self._min_rows}"
            )
        return (
            self.frame.with_row_index(index)
            .join(passing.lazy(), on=index, how="semi", maintain_order="left")
            .drop(index)
        )

    def _untouched(self, frame: pl.LazyFrame, index: str) -> pl.LazyFrame:
        """`frame`'s rows -- carrying `index` -- that none of this report's
        findings found. Each finding locates its rows on a frame carrying
        the index, which a filter and an anti-join both keep."""
        failed = pl.concat([f._rows(frame).select(index) for f in self.findings])
        return frame.join(failed.unique(), on=index, how="anti", maintain_order="left")

    def _settle(self, index: str) -> dict[str, pl.DataFrame]:
        """The split, settled: rounds of validating what is left, until a
        round finds nothing. Returns the original positions (`index`) that
        pass, the rows a later round took, each with the finding key that
        took it, and what the passing rows still fail as a whole: a parent
        whose every child was taken. Computed once per report.

        Each round takes at least one row, or stops, so it ends. A report
        built by hand, with nothing to validate again with, settles after
        the first round, as before.
        """
        if index in self._settled:
            return self._settled[index]
        indexed = self.frame.with_row_index(index).collect()
        kept = self._untouched(indexed.lazy(), index).collect()
        later: list[pl.DataFrame] = []
        lost: list[str] = []
        while self._recheck is not None and kept.height:
            report = self._recheck(kept.drop(index).lazy())
            row_level = [f for f in report.findings if f.row_level]
            lost = [f.message for f in report.findings if f.code == "childless_parent"]
            if not row_level or len(row_level) + len(lost) < len(report.findings):
                break  # settled -- or a verdict on the whole frame, unchanged
            found = pl.concat(
                [
                    f._rows(kept.lazy()).select(
                        index, pl.lit(f.key, dtype=pl.String).alias(FINDING_COLUMN)
                    )
                    for f in row_level
                ]
            ).collect()
            if not found.height:
                break
            later.append(found)
            kept = kept.join(found.select(index).unique(), on=index, how="anti")
        settled = {
            "passing": kept.select(index),
            "lost": pl.DataFrame({"message": lost}, schema={"message": pl.String}),
            "later": (
                pl.concat(later)
                if later
                else pl.DataFrame(schema={index: pl.UInt32, FINDING_COLUMN: pl.String})
            ),
        }
        self._settled[index] = settled
        return settled

    def to_dict(self) -> dict[str, Any]:
        """This report as JSON-ready data: its `schema_version`, the spec, the
        verdict, the findings."""
        return {
            "schema_version": SCHEMA_VERSION,
            "spec": self.spec_name,
            "passed": self.passed,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """This report as a JSON string. `indent=None` for one line."""
        return json.dumps(self.to_dict(), indent=indent)

    def _repr_markdown_(self) -> str:
        """The report as a table, which a notebook shows in place of `repr`."""
        if self.passed:
            return f"**{self.spec_name}**: no findings."
        lines = [
            f"**{self.spec_name}**: {len(self.findings)} finding(s)",
            "",
            "| Code | Columns | Rows | Message |",
            "|:--|:--|--:|:--|",
        ]
        for f in self.findings:
            columns = ", ".join(f"`{c}`" for c in f.columns) or "-"
            rows = "-" if f.count is None else f"{f.count:,}"
            if f.share is not None:
                rows += f" ({f.share:.1%})"
            if f.tolerated:
                rows += ", tolerated"
            message = f.message.replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{f.code}` | {columns} | {rows} | {message} |")
        return "\n".join(lines)

    def __str__(self) -> str:
        if not self.findings:
            return f"Validation passed for DataFrame against '{self.spec_name}'"
        if self.passed:
            head = (
                f"Validation passed for DataFrame against '{self.spec_name}' "
                f"({len(self.findings)} finding(s) tolerated):"
            )
        else:
            tolerated = len(self.tolerated)
            also = f", {tolerated} tolerated" if tolerated else ""
            head = (
                f"Validation failed for DataFrame against '{self.spec_name}' "
                f"({len(self.failures)} error(s) found{also}):"
            )
        return "\n".join(
            [head, *(f"  - {f.message}{_share_note(f)}" for f in self.findings)]
        )
