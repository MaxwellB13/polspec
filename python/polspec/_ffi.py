"""The only module that touches the Rust extension.

Three things happen here and nowhere else:

- The extension is imported lazily, so `import polspec` -- and with it
  validation, serialization, the registry and the report renderers -- works
  without a built extension. Only generation needs it, and asking for it
  without one raises one actionable `ImportError`.
- A `ColumnPlan` is built from keyword arguments, so callers never assemble a
  positional tuple.
- Everything the engine objects to -- an unknown kind, a weight vector of the
  wrong length, a distribution parameter out of range -- comes back as a
  `ValueError` and is re-raised as `GenerationError`, keeping the promise that
  every complaint about turning a spec into data is a `PolspecError`.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from polspec.errors import GenerationError

if TYPE_CHECKING:
    import polars as pl

    from polspec._polspec import ColumnPlan

_MISSING = (
    "polspec's Rust extension (polspec._polspec) is not built, so data cannot be "
    "generated. Install polspec from a wheel (`pip install polspec`), or build it "
    "with `uv sync` / `maturin develop` in a checkout. Validation, spec files and "
    "the registry work without it."
)


def _extension() -> Any:
    try:
        from polspec import _polspec
    except ImportError as exc:
        raise ImportError(_MISSING) from exc
    return _polspec


def column_plan(name: str, kind: str, **options: Any) -> ColumnPlan:
    """A `ColumnPlan`, with the engine's own validation errors as `GenerationError`."""
    try:
        return _extension().ColumnPlan(name, kind, **options)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def generate_dataframe(
    plans: Sequence[ColumnPlan], n: int, seed: int | None, row_offset: int = 0
) -> pl.DataFrame:
    """Fills every planned column, re-raising the engine's errors as
    `GenerationError`. `row_offset` asks for rows `[row_offset, row_offset + n)`
    of the frame `seed` describes."""
    try:
        frame = _extension().generate_dataframe(list(plans), n, seed, row_offset)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc
    # Polars names a series called "" `column_<i>` on its way into Python, so
    # a column with the empty name came back as another; the engine keeps the
    # plans' order, so each is named for its plan again.
    names = [plan.name for plan in plans]
    if frame.columns != names:
        frame.columns = names
    return frame


def permuted_indices(domain: int, seed: int, start: int, n: int) -> pl.Series:
    """Positions `start..start + n` of the permutation of `[0, domain)` that
    `seed` keys: a window of rows takes the indices the whole range's rows
    take there. A window past the domain is a `GenerationError`."""
    try:
        return _extension().permuted_indices(domain, seed, start, n)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def permuted_at(domain: int, seed: int, indices: pl.Series) -> pl.Series:
    """The permutation `permuted_indices` windows, at each of `indices`:
    a row anywhere in the frame takes the index the whole range gives it
    there. An index past the domain is a `GenerationError`."""
    try:
        return _extension().permuted_at(domain, seed, indices)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def child_starts(
    parents: int, children: int, seed: int, *, each: bool, skew: float
) -> pl.Series:
    """Where each of `parents` parents' children start among `children`
    ranks, and where the last's end: with `each`, every parent has one, and
    the rest are shared out at random -- evenly, or by `skew`, the parent of
    rank `k` in proportion to `1 / k**skew`. Too few children is a
    `GenerationError`."""
    try:
        return _extension().child_starts(parents, children, seed, each, skew)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def child_parents(
    starts: pl.Series, rows: int, seed: int, first: int, n: int
) -> pl.Series:
    """The parent, as an index, of each of rows `[first, first + n)` of a
    frame of `rows` whose children `child_starts` shared out: a window takes
    what the whole frame takes there. Null for a row with no parent."""
    try:
        return _extension().child_parents(starts, rows, seed, first, n)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def drawn_indices(
    seed: int, valid: int, first: int, count: int, size: int
) -> pl.Series:
    """Positions `[first, first + count)` of `valid` drawn in order, as
    indices into a sorted table of `size` values, each an equal share."""
    try:
        return _extension().drawn_indices(seed, valid, first, count, size)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def drawn_from_table(
    table: pl.Series, seed: int, valid: int, first: int, count: int
) -> pl.Series:
    """Positions `[first, first + count)` of `valid` drawn in order from a
    sorted table of physical values: `Float64`, interpolated, or `Int64`
    or `Int128`, stepped in whole units."""
    try:
        return _extension().drawn_from_table(table, seed, valid, first, count)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def drawn_int_slots(
    lo: int, hi: int, seed: int, valid: int, first: int, count: int
) -> pl.Series:
    """Positions `[first, first + count)` of `valid` of a unique column over
    `lo..=hi`, physical, each in its own slot (`Int128`)."""
    try:
        return _extension().drawn_int_slots(lo, hi, seed, valid, first, count)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def drawn_float_slots(
    lo: float, hi: float, seed: int, valid: int, first: int, count: int
) -> pl.Series:
    """Positions `[first, first + count)` of `valid` of a unique float column
    over `[lo, hi]`, each at its own stratum's point (`Float64`)."""
    try:
        return _extension().drawn_float_slots(lo, hi, seed, valid, first, count)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def forest_parents(
    seed: int,
    slots: pl.Series,
    sizes: list[int],
    roots: int,
    internal: list[int] | None = None,
) -> pl.Series:
    """Each slot's parent in a forest laid out level by level -- `sizes`
    slots per level beneath `roots` ultimate parents -- as a reference
    index: a root's, or `roots` plus a slot one level up. Picked by the
    seed and the slot alone, so any window takes the whole forest's parents.
    `internal` -- each level's count of slots with children, but the last's
    -- fixes which slots those are: each level's first (2.3)."""
    try:
        return _extension().forest_parents(seed, slots, sizes, roots, internal or [])
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def forest_window(
    rows_seed: int,
    parent_seed: int,
    sizes: list[int],
    roots: int,
    internal: list[int],
    start: int,
    m: int,
) -> pl.Series:
    """Rows `[start, start + m)` of a forest: each row's child reference
    index, then each row's parent, as one `UInt64` run of `2 * m` --
    `permuted_at` over the rows, then `forest_parents`, in one pass."""
    try:
        return _extension().forest_window(
            rows_seed, parent_seed, sizes, roots, internal, start, m
        )
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def forest_kinds(
    seed: int,
    slots: pl.Series,
    sizes: list[int],
    internal: list[int],
    counts: list[int],
    internal_index: int,
) -> pl.Series:
    """Each slot's kind in a forest whose slots with children are fixed by
    position, as a `UInt32` index into the kind's values: `internal_index`
    for a slot with children, and the others in exact `counts`, a slot's
    from its rank among them through a keyed permutation."""
    try:
        return _extension().forest_kinds(
            seed, slots, sizes, internal, counts, internal_index
        )
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def forest_sides(
    seed: int,
    refs: pl.Series,
    sizes: list[int],
    roots: int,
    internal: list[int],
    counts: list[int],
    internal_index: int,
) -> tuple[pl.Series, pl.Series, pl.Series]:
    """A run of references split by side of a positional forest -- the
    parent side holds the roots, the slots with children and, given a
    kind's `counts`, the leaves of the internal kind; every other slot is a
    leaf -- as each side's dense ranks, in the run's order, and each
    reference's place in the two end to end. A rank is a function of the
    reference and `seed` alone, as `forest_kinds`' kind is of a slot."""
    try:
        return _extension().forest_sides(
            seed, refs, sizes, roots, internal, counts, internal_index
        )
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def unique_values_at(plan: ColumnPlan, seed: int, rows: pl.Series) -> pl.Series:
    """What the unique column `plan` -- one with no nulls -- holds at `rows`
    of the frame `seed` describes: `generate_dataframe([plan], n, seed)`
    gathered at `rows`, without drawing the rows between. A row past what
    its value space holds, or a column that draws nulls, is a
    `GenerationError`."""
    try:
        return _extension().unique_values_at(plan, seed, rows)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def composite_indices(
    sizes: list[int], seed: int, start: int, n: int
) -> list[pl.Series]:
    """Positions `start..start + n` of the permutation of a composite key's
    combinations -- members of `sizes` values each -- that `seed` keys, as
    one `UInt64` index column per member: distinct over the whole space, and
    a window the whole space's slice. Too few combinations for the rows is a
    `GenerationError`."""
    try:
        return _extension().composite_indices(sizes, seed, start, n)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def list_from_lengths(name: str, lengths: pl.Series, elements: pl.Series) -> pl.Series:
    """A `List` column named `name`: `elements` cut into cells by `lengths`,
    a null length a null cell. The elements keep their dtype."""
    try:
        return _extension().list_from_lengths(name, lengths, elements)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def decimal_from_physical(raw: pl.Series, precision: int, scale: int) -> pl.Series:
    """A `Decimal(precision, scale)` column from its physical integers: the
    integer `v` is the decimal `v / 10**scale`."""
    try:
        return _extension().decimal_from_physical(raw, precision, scale)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


@functools.cache
def chunk_size() -> int:
    """The rows in one chunk of an engine column. A window that starts on a
    multiple of it draws exactly the rows it keeps; one that starts inside a
    chunk draws the chunk from its start and drops the head."""
    return _extension().chunk_size()


def distribution_params(name: str) -> list[tuple[str, float, bool]]:
    """The engine's `(name, default, must_be_positive)` for one distribution."""
    return _extension().distribution_params(name)


def distributions() -> list[str]:
    """The distributions the engine can sample."""
    return _extension().distributions()


def kinds() -> list[str]:
    """The column kinds a `ColumnPlan` accepts."""
    return _extension().kinds()


@functools.lru_cache(maxsize=256)
def pattern_status(
    pattern: str,
    lengths: tuple[int, int] | None,
    plain_lengths: tuple[int, int],
    unique: bool = False,
) -> tuple[str, str | None]:
    """How a column with `pattern` is generated: `"generate"`, from the
    pattern; `"keep"`, as the plain text it drew before 1.4, every value of
    which already passes it; or `"unreachable"`, with the reason. Asked once
    per pattern and lengths: the automaton is built in Rust, and kept there.
    A unique column numbers the pattern's values too, which a pattern can
    have too many states and lengths for."""
    return _extension().pattern_status(pattern, lengths, plain_lengths, unique)
