"""What a comparison found, as data.

A `DriftFinding` is one difference: which kind, which column, whether it
is breaking, and the facts that make it actionable. A `DriftReport` is every
difference between two specs, or between a spec and a frame. The shape
mirrors `polspec.validation.report` on purpose -- same field names, same
`to_dict` -- so the two kinds of report can be read, rendered and gated
the same way. What it leaves out is the frame: a drift report is a
statement about declarations and summary statistics, not about rows.

Severity is one rule, stated once: a finding is *breaking* when a frame
that satisfied the old declaration could fail the new one -- or, against
data, when this frame fails this spec. Everything else is *compatible*.
Direction lives in the code (`domain_widened`, `domain_narrowed`), so a
second axis is not needed.

Internal: not part of the public API.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from polspec._frozen import FrozenDict
from polspec.validation.report import json_value

if TYPE_CHECKING:
    from pathlib import Path

    from polspec.compare import DriftOptions

# The shape of `DriftReport.to_dict()`, and so of `polspec diff --json` and
# `polspec drift --json`: raised when a key is renamed, removed or changes
# type, not when one is added.
SCHEMA_VERSION = 1

DriftCode = Literal[
    "column_added",
    "column_removed",
    "column_renamed",
    "dtype_changed",
    "nullability_changed",
    "domain_widened",
    "domain_narrowed",
    "domain_changed",
    "bounds_exceeded",
    "new_values",
    "format_violated",
    "null_rate_moved",
    "nan_rate_moved",
    "frequencies_moved",
    "distribution_moved",
    "cardinality_moved",
    "skew_moved",
    "constraint_added",
    "constraint_removed",
    "field_changed",
]
"""The code of a `DriftFinding`: what moved. The full list is on the *Errors
and findings* page."""

Severity = Literal["breaking", "compatible"]
"""A `DriftFinding`'s severity: `breaking` when data that satisfied the old
side could fail the new one, `compatible` otherwise."""
Kind = Literal["diff", "drift"]


@dataclass(frozen=True, slots=True, kw_only=True)
class DriftFinding:
    """One difference between two declarations, or a declaration and data.

    Attributes
    ----------
    code : DriftCode
        Which kind of difference.
    severity : "breaking" | "compatible"
        Breaking when data that satisfied the old side could fail the new
        one; compatible otherwise.
    key : str
        A stable identifier within the report, such as `"total__bounds"` or
        `"check:total_covers_subtotal"`.
    message : str
        What changed, naming the column, and what to do about it.
    columns : tuple[str, ...]
        The columns involved; empty for table-level differences.
    details : Mapping
        Code-specific facts: the old and new value, how far a bound was
        exceeded, which values were new.

    Examples
    --------
    >>> old = TableSpec("Orders", {"total": ColSpec(pl.Float64, nullable=True)})
    >>> new = TableSpec("Orders", {"total": ColSpec(pl.Float64)})
    >>> finding = diff(old, new).findings[0]
    >>> finding.code, finding.severity, finding.columns
    ('nullability_changed', 'breaking', ('total',))
    """

    code: DriftCode
    severity: Severity
    key: str
    message: str
    columns: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "details", FrozenDict(self.details))

    @property
    def breaking(self) -> bool:
        return self.severity == "breaking"

    def to_dict(self) -> dict[str, Any]:
        """This finding as JSON-ready data."""
        return {
            "code": self.code,
            "severity": self.severity,
            "key": self.key,
            "message": self.message,
            "columns": list(self.columns),
            "details": json_value(dict(self.details)),
        }


@dataclass(frozen=True, slots=True)
class DriftReport:
    """Every difference between two specs, or between a spec and a frame.

    `kind` says which: `"diff"` compares `old` to `new`, both declarations;
    `"drift"` compares the declaration `old` to data, and `new` is what the
    data was called. Like any collection it is falsy when empty, so
    `if report:` means "something changed"; `report.unchanged` says the
    opposite in words.

    Examples
    --------
    >>> old = TableSpec("Orders", {"total": ColSpec(pl.Float64, bounds=(0, 100))})
    >>> new = TableSpec("Orders", {"total": ColSpec(pl.Float64, bounds=(0, 200))})
    >>> report = diff(old, new)
    >>> report.breaking, [f.code for f in report.compatible]
    ((), ['domain_widened'])
    """

    kind: Kind
    old: str
    new: str
    findings: tuple[DriftFinding, ...]
    options: DriftOptions | None = field(repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        object.__setattr__(self, "findings", tuple(self.findings))

    @property
    def unchanged(self) -> bool:
        """True when nothing differs."""
        return not self.findings

    @property
    def breaking(self) -> tuple[DriftFinding, ...]:
        """The findings a CI gate should fail on."""
        return tuple(f for f in self.findings if f.breaking)

    @property
    def compatible(self) -> tuple[DriftFinding, ...]:
        return tuple(f for f in self.findings if not f.breaking)

    def __len__(self) -> int:
        return len(self.findings)

    def __iter__(self):
        return iter(self.findings)

    def by_column(self) -> dict[str, tuple[DriftFinding, ...]]:
        """Findings grouped by column; table-level findings under `""`."""
        grouped: dict[str, list[DriftFinding]] = {}
        for finding in self.findings:
            for column in finding.columns or ("",):
                grouped.setdefault(column, []).append(finding)
        return {k: tuple(v) for k, v in grouped.items()}

    def by_code(self, code: DriftCode) -> tuple[DriftFinding, ...]:
        """Every finding of one kind, such as `"domain_narrowed"`."""
        return tuple(f for f in self.findings if f.code == code)

    def to_dict(self) -> dict[str, Any]:
        """This report as JSON-ready data, led by its `schema_version`."""
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": self.kind,
            "old": self.old,
            "new": self.new,
            "unchanged": self.unchanged,
            "breaking": len(self.breaking),
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """This report as a JSON string. `indent=None` for one line."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self, path: str | Path | None = None) -> str:
        """This report as Markdown, written to `path` if given."""
        from polspec.render import drift_to_markdown  # rendering lives in one module

        return drift_to_markdown(self, path)

    def _repr_markdown_(self) -> str:
        """The report as Markdown, which a notebook shows in place of `repr`."""
        return self.to_markdown()

    def _headline(self) -> str:
        against = f"'{self.old}' and '{self.new}'"
        if self.kind == "drift":
            against = f"{self.new} against '{self.old}'"
        if self.unchanged:
            return f"No drift: {against}"
        return (
            f"Drift: {len(self.breaking)} breaking, {len(self.compatible)} "
            f"compatible, {against}"
        )

    def __str__(self) -> str:
        if self.unchanged:
            return self._headline()
        ordered = (*self.breaking, *self.compatible)
        return "\n".join(
            [self._headline(), *(f"  - [{f.severity}] {f.message}" for f in ordered)]
        )
