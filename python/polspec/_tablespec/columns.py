"""What a table checks of its columns' own claims: the ones that read other
columns -- a rule, a derived column, a validator, a check -- name columns
the table declares, and no two columns are seeded alike.

Internal: not part of the public API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from polspec.checks import Check
from polspec.errors import SpecError
from polspec.expr import root_names

if TYPE_CHECKING:
    from polspec.tablespec import TableSpec


def seed_names(spec: TableSpec) -> None:
    """Two columns seeded alike draw identical values -- a surprise, not
    a feature (a rule is how one column copies another) -- so the name
    each column is seeded from must be its own.
    """
    seeded_as: dict[str, str] = {}
    for col_name, column in spec.columns.items():
        key = column.seed_name if column.seed_name is not None else col_name
        if (other := seeded_as.get(key)) is not None:
            raise SpecError(
                f"Columns {other!r} and {col_name!r} would both be seeded as "
                f"{key!r} and draw identical values. Give one a different "
                "seed_name."
            )
        seeded_as[key] = col_name


def rules(spec: TableSpec) -> None:
    for col_name, column in spec.columns.items():
        for rule in column.rules:
            for ref_col in sorted(root_names(rule.when)):
                if ref_col not in spec.columns:
                    raise SpecError(
                        f"ColRule on column {col_name!r} references unknown "
                        f"column {ref_col!r}"
                    )


def derived(spec: TableSpec) -> None:
    """A derived column reads columns the spec declares, other than
    itself; is nullable when one of them is, since its value is null
    where theirs is; and is written by its expression alone -- not by a
    foreign key, a composite key's repair or a hierarchy."""
    keyed = {c for fk in spec.foreign_keys for c in fk.columns}
    grouped = {c for group in spec.unique_together for c in group}
    tree = set(spec.hierarchy.columns) if spec.hierarchy is not None else set()
    for col_name, column in spec.columns.items():
        if column.derive is None:
            continue
        reads = root_names(column.derive)
        if col_name in reads:
            raise SpecError(
                f"Column {col_name!r} is derived from itself: derive={column.derive!r}"
            )
        for ref_col in sorted(reads):
            if ref_col not in spec.columns:
                raise SpecError(
                    f"Column {col_name!r} is derived from unknown column "
                    f"{ref_col!r}: derive={column.derive!r}"
                )
        nullable_inputs = sorted(r for r in reads if spec.columns[r].nullable)
        if nullable_inputs and not column.nullable:
            raise SpecError(
                f"Column {col_name!r} is derived from nullable "
                f"{nullable_inputs}, so it is null where they are: declare "
                "it nullable=True"
            )
        for writers, what in (
            (keyed, "a foreign key's column"),
            (grouped, "part of a composite unique key"),
            (tree, "a column of the hierarchy"),
        ):
            if col_name in writers:
                raise SpecError(
                    f"Column {col_name!r} is derived and {what}, which would "
                    "write it too. A derived column's values are its "
                    "expression's alone."
                )


def validators(spec: TableSpec) -> None:
    for col_name, column in spec.columns.items():
        for validator in column.validators:
            other_cols = set(validator.expr.meta.root_names()) - {col_name}
            if other_cols:
                raise SpecError(
                    f"ColSpec.validators on column {col_name!r} references "
                    f"other column(s) {sorted(other_cols)}: {validator.expr!r}. "
                    "A ColSpec validator may only reference its own column -- "
                    "use FrameSpec.__checks__ for cross-column invariants."
                )


def checks(spec: TableSpec) -> None:
    seen: dict[str, Check] = {}
    for check in spec.checks:
        # A regex selector or `pl.all()` names no column here, and passes;
        # a column the spec does not declare is a claim about nothing it
        # can generate, and a column validation will not find.
        unknown = sorted(set(check.expr.meta.root_names()) - set(spec.columns))
        if unknown:
            raise SpecError(
                f"Check {check.name!r} on {spec.name} references unknown "
                f"column(s) {unknown}. A check may only name columns the "
                "spec declares."
            )
        prior = seen.get(check.name)
        if prior is not None:
            raise SpecError(
                f"Duplicate Check name {check.name!r} on {spec.name}: "
                f"{prior.expr!r} vs {check.expr!r}. Give each Check a "
                "distinct name, or reuse the exact same Check instance/"
                "definition to inherit it unchanged."
            )
        seen[check.name] = check
