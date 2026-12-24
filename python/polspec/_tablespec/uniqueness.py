"""A table's composite unique keys: the loose forms made one, and what a member
can declare.

Internal: not part of the public API.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from polspec.errors import SpecError

if TYPE_CHECKING:
    from polspec.tablespec import TableSpec


def parse_unique_together(val: Any) -> tuple[tuple[str, ...], ...]:
    """Normalises the loose forms `__unique_together__` accepts.

    A single group may be written as a list of names; several groups as a list
    of lists; a lone string means a one-column group.
    """
    out: list[tuple[str, ...]] = []

    def add(group: tuple[str, ...]) -> None:
        if group and group not in out:
            out.append(group)

    if val is None:
        return ()
    if isinstance(val, str):
        add((val,))
    elif isinstance(val, Sequence):
        if not val:
            return ()
        if all(isinstance(x, str) for x in val):
            add(tuple(val))
        else:
            for item in val:
                if isinstance(item, str):
                    add((item,))
                elif isinstance(item, Sequence):
                    add(tuple(str(x) for x in item))
                else:
                    raise SpecError(
                        "Elements of unique_together must be strings or sequences "
                        f"of strings, got {type(item).__name__}"
                    )
    else:
        raise SpecError(
            "unique_together must be a sequence of column names or sequence of "
            f"sequences, got {type(val).__name__}"
        )
    return tuple(out)


def unique_together(spec: TableSpec) -> None:
    for group in spec.unique_together:
        for col_name in group:
            if col_name not in spec.columns:
                raise SpecError(
                    f"Composite unique key {group} references unknown column "
                    f"{col_name!r}"
                )
            # The repair that separates repeated combinations resamples
            # these columns, which would overwrite whatever a rule put
            # there; running it the other way round would let the rule
            # reintroduce the repeats. Neither order works.
            if spec.columns[col_name].rules:
                raise SpecError(
                    f"Column {col_name!r} carries rules and is part of the "
                    f"composite unique key {list(group)}. A rule assigns "
                    "values from a fixed set, which is how two rows end up "
                    "sharing a combination; keep the rules, or the "
                    "composite key, but not both on this column."
                )
            # As `unique=True` refuses it: no NaN equals another, so a
            # combination holding one is neither distinct nor repeated
            # -- and the repair, hashing NaN as one value, drew them all
            # away.
            if spec.columns[col_name].nan_probability:
                raise SpecError(
                    f"Column {col_name!r} declares nan_probability and is "
                    f"part of the composite unique key {list(group)}: no "
                    "NaN equals another, so a key has nothing to say about "
                    "one. Drop one or the other on this column."
                )
