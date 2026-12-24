"""What a `TableSpec` checks about itself where it is declared, by concern.

`TableSpec.__post_init__` normalises its fields, with the `parse_` functions
here, then calls `validate_declaration`: the columns' own claims, then the
ones that span columns, and last that the passes they imply can be run in
some order. Each check takes the spec as it stands and raises `SpecError`;
the same split as `_colspec`.

Internal: not part of the public API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from polspec._tablespec import columns, hierarchy, keys, order, uniqueness

if TYPE_CHECKING:
    from polspec.tablespec import TableSpec


def validate_declaration(spec: TableSpec) -> None:
    """Refuses a spec whose parts do not fit together. A check may rely on
    the ones above it: a key's columns exist by the time a hierarchy reads
    them."""
    columns.seed_names(spec)
    columns.rules(spec)
    columns.derived(spec)
    columns.validators(spec)
    uniqueness.unique_together(spec)
    columns.checks(spec)
    keys.foreign_keys(spec)
    keys.polymorphic_keys(spec)
    hierarchy.links(spec)
    order.order_by(spec)
    order.pass_order(spec)
