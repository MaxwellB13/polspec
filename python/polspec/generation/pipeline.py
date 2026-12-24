"""The generation pipeline: a frame from the engine, then the passes.

`generate` is the whole of it: the Rust engine fills every column
independently, then the passes in `polspec.generation.passes` rewrite the
finished frame, in the order `polspec.pass_order` derives from what each
reads and writes. `generate_batches` runs the same pipeline window by
window; `scan` and the sinks are built on it.

Internal: not part of the public API.
"""

from __future__ import annotations

import dataclasses
import random
import warnings
from collections.abc import Iterator, Mapping
from typing import Any

import polars as pl

from polspec import frames
from polspec._tablespec.order import why_order_not_drawn
from polspec.constants import DEFAULT_WIDE_INT_BOUND, LARGE_FRAME_BYTES
from polspec.errors import GenerationError, SpecError
from polspec.foreign_key import key_branches
from polspec.frames import Method, References
from polspec.generation.keeping import (
    KEY_ROOM,
    kept_or_warned,
    resolve_checks,
)
from polspec.generation.parents import (
    Parents,
    check_overlaps,
    check_shortfalls,
    warn_unused,
)
from polspec.generation.pins import Pins, checked_pins
from polspec.generation.window import Blocks, Call
from polspec.sizing import estimated_size
from polspec.spec import ColSpec
from polspec.tablespec import (
    SpecLike,
    TableSpec,
    as_table_spec,
    require_columns,
)

__all__ = [
    "check_counts",
    "check_method",
    "describe_bytes",
    "generate",
    "generate_batches",
    "requires_whole_frame",
]


def check_faults(spec: TableSpec, cycles: int, self_references: int) -> None:
    """Faults are hierarchy-shaped, so a spec without one cannot take them."""
    if cycles < 0 or self_references < 0:
        raise ValueError("cycles and self_references must be >= 0")
    if (cycles or self_references) and spec.hierarchy is None:
        raise SpecError(
            f"{spec.name} declares no __hierarchy__, so there are no links to "
            "damage. cycles= and self_references= describe a parent/child edge "
            "list; declare a Hierarchy, or drop the arguments."
        )


def requires_whole_frame(spec: TableSpec, verb: str) -> None:
    """Refuses the streaming verbs for a spec whose shape spans the frame.

    A hierarchy laid out whole (`layout="whole"`, 2.0's builder) is built
    over every row at once, so batches made apart would be a pile of
    unrelated fragments rather than a shallow tree, which is a worse answer
    than saying no. The windowed layout, the default since 2.1, draws each
    row's place from its position and streams. An order needs every row
    before the first is written.
    """
    if spec.hierarchy is not None and spec.hierarchy.layout == "whole":
        raise SpecError(
            f"{spec.name} declares a __hierarchy__ with layout='whole', which "
            f"{verb} cannot produce: the forest is built over the whole frame, "
            "and each batch is generated on its own. Declare the default, "
            "layout='windowed', to stream it, or use generate() and write the "
            "frame out yourself."
        )
    if spec.order_by and spec.order == "sorted":
        # A sorted frame needs every row before the first can be written.
        # A drawn order gives each row its place from its position.
        reason = why_order_not_drawn(spec)
        if reason is None:
            way = (
                "Declare order='drawn' to draw the order column in order, so "
                "each batch is the rows generate() makes there."
            )
        else:
            way = (
                f"order='drawn' would stream it, but cannot draw "
                f"{spec.order_by[0]!r} in order: {reason}. Use generate() for "
                "an ordered frame, and write it out yourself."
            )
        raise SpecError(
            f"{spec.name} declares order_by {list(spec.order_by)}, which {verb} "
            "cannot produce: the rows are sorted once the whole frame is "
            f"generated, and each batch is generated on its own. {way}"
        )


def check_drawn_order(spec: TableSpec, method: str) -> None:
    """A drawn order lays its column out over `n` rows, which a coverage set
    does not have."""
    if spec.order == "drawn" and method == "cartesian":
        raise SpecError(
            f"{spec.name} declares order='drawn', which method='cartesian' "
            "cannot give: its row count is the coverage it needs, not n. Use "
            "the default method, or order='sorted'."
        )


# The integer dtypes whose undeclared range is the default, not the dtype's.
_WIDE_INTS = (pl.Int64, pl.UInt64, pl.Int128, pl.UInt128)


def room_for_open_keys(spec: TableSpec, n: int) -> TableSpec:
    """`spec` with each unique 64- or 128-bit integer column that declares no
    bounds given room for `n` distinct values.

    With no bounds, such a column draws from the default range,
    +-1,000,000, which holds 2,000,001 values -- a refusal for a key column
    of a larger frame, in a dtype that holds 9e18. The range widens upward
    from the default's lower end until it holds `n`. Only where the default
    is too small, so a frame that generates today generates the same; a
    column that declares bounds keeps them, as they are a claim.
    """
    widened: dict[str, ColSpec] = {}
    for name, column in spec.columns.items():
        if (
            not column.unique
            or column.bounds is not None
            or column.choices is not None
            or column.format is not None
            or column.dtype not in _WIDE_INTS
        ):
            continue
        low = 0 if column.dtype.is_unsigned_integer() else -DEFAULT_WIDE_INT_BOUND
        if DEFAULT_WIDE_INT_BOUND - low + 1 >= n:
            continue
        widened[name] = dataclasses.replace(column, bounds=(low, low + n - 1))
    return spec.with_columns(widened) if widened else spec


def room_keeping_checks(spec: TableSpec, n: int) -> TableSpec:
    """`room_for_open_keys` for a frame whose checks are kept, which may read
    more than `n` rows. Where the default range holds `n`, it is left as
    `checks=False` leaves it, so a frame whose rows all pass is that one;
    where it does not, and would hold exactly `n`, a key is given room for
    the rows a check rejects."""
    widened = room_for_open_keys(spec, n)
    return widened if widened is spec else room_for_open_keys(spec, n * KEY_ROOM)


def check_counts(n: int, batch_size: int | None = None) -> None:
    if n < 0:
        raise ValueError("n must be >= 0")
    if batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be > 0")


def check_method(method: str) -> None:
    """Refuses a `method=` that is neither of the two there are."""
    if method not in ("random", "cartesian"):
        raise ValueError(f"Unknown method {method!r}; expected 'random' or 'cartesian'")


def generate(
    spec: SpecLike,
    n: int,
    *,
    method: Method = "random",
    seed: int | None = None,
    references: References = None,
    cycles: int = 0,
    self_references: int = 0,
    max_bytes: int | None = None,
    fixed: Mapping[str, Any] | None = None,
    checks: bool | None = None,
) -> pl.DataFrame:
    """Generates a DataFrame matching `spec`.

    method="random" (default): `n` rows, each column drawn independently.

    method="cartesian": guarantees a minimum level of coverage. Builds the
    cartesian product of every Enum/Boolean column's full set of values,
    crossed with the negative/zero/positive/null partitions of every bounded
    numeric column, so every enum combination appears alongside every numeric
    sign/null case. `n` is then a *minimum*: if that coverage set has fewer
    than `n` rows it is padded with random rows; if it has more, all of it is
    kept.

    `ColSpec.rules` and any `ForeignKey` the spec declares are then applied as
    vectorised passes over the generated frame, regardless of method. Each
    pass sees the frame the passes before it produced, and they run in the
    order their reads and writes imply -- a rule keyed on a foreign-keyed
    column reads the parent's values, not the freely generated ones they
    replaced -- so the result satisfies the same declarations `validate`
    checks it against.

    A foreign key is only made referentially consistent where data for its
    target is available: self-referencing keys always are, sampled from this
    same frame; a key referencing another spec only is if `references`
    carries an entry for it, keyed by the spec, its class, or its name --
    otherwise that column is left exactly as freely generated. Composite keys
    are sampled as one joint pick per row; a single-column key whose ColSpec
    is `unique=True` samples without replacement when the parent has enough
    distinct rows to cover `n`.

    A `unique=True` column is drawn without replacement by the engine itself,
    and a `__unique_together__` group afterwards: as one permutation of its
    members' combinations when each has a finite or bounded space, or by
    resampling the rows that repeat a combination. Either refuses, naming the
    column or the group, when the domain is too small to cover `n`.

    A spec declaring a `Hierarchy` has its two link columns rewritten as a
    forest of the declared depth. `cycles` and `self_references` then damage it
    on purpose -- closing that many chains into loops, and pointing that many
    rows at themselves -- which is how a graph walk gets something to fail
    against. Both default to zero, and `validate()` reports whatever they
    injected.

    Before anything is allocated the frame's size is estimated from the
    declaration. Past four gibibytes that is a warning naming the estimate;
    `max_bytes=` makes it a refusal instead, and `max_bytes=0` silences both.

    A spec declaring `order_by` has its rows sorted by those columns last,
    after every pass: each value keeps its row, so every claim the rows make
    about their own columns still holds. Nulls come last. With
    `order="drawn"` the first order column is drawn in order instead, each
    row's value from its position, and nothing is sorted.

    `fixed` pins columns to values given: `{"status": ["open", "closed"],
    "region": "EU"}`, a scalar for every row or a sequence or Series of
    exactly `n`, cast strictly to the column's dtype. Every other column is
    what it would have been, since each is seeded by its own name; a rule
    reading a pinned column follows the pin. A pin must be values its
    column accepts, and a column a pass writes -- a rule's, a foreign
    key's, a hierarchy's, a composite key's -- cannot be pinned. With
    `order_by`, pinned rows move with the sort like any other.
    `method="cartesian"`, whose row count is not `n`, takes no pins.

    `checks` keeps the spec's `__checks__` and column validators: the frame
    is drawn as always, the rows every check passes are kept, and when fewer
    than `n` pass, more of the same frame is read -- only the rows past
    those already read -- and its first `n` passing rows taken. A spec whose
    rows all pass is the frame `checks=False` gives. Rates a check reads --
    a null rate, a weight -- become rates among the rows that pass.

    Some checks cannot be kept: beside a hierarchy or a key into the spec's
    own rows, under `method="cartesian"`, with a pin of all `n` values, and
    a check that rejects nearly every row. The default (`checks=None`) then
    generates the frame `checks=False` gives and warns, naming why;
    `checks=True` refuses instead -- a `SpecError`, or a `GenerationError`
    naming the check. `checks=False` leaves them to validation. *Kept by
    default since 2.0; added in 1.7.*

    The whole frame is built before this returns. `scan()` is the lazy
    verb: it generates as the plan is collected, so only the columns and
    rows a plan asks for are made.

    Examples
    --------
    >>> spec = TableSpec("Orders", {
    ...     "id": ColSpec(pl.Int64, unique=True),
    ...     "total": ColSpec(pl.Float64, bounds=(0, 100)),
    ... })
    >>> frame = generate(spec, 1_000, seed=1)
    >>> frame.shape
    (1000, 2)
    >>> frame["id"].is_unique().all()
    True
    """
    spec = as_table_spec(spec)
    require_columns(spec)
    check_counts(n)
    check_faults(spec, cycles, self_references)
    _check_size(spec, n, max_bytes)
    check_method(method)
    check_drawn_order(spec, method)
    pins = checked_pins(spec, fixed, n, method) if fixed else Pins()
    keeping = resolve_checks(spec, checks, method, sequence_pins=pins.has_sequences)
    call = _prepared(
        spec,
        n,
        seed=seed,
        # A spec with no key reads none, and says nothing of what it is given.
        references=references if key_branches(spec) else None,
        pins=pins,
        method=method,
        cycles=cycles,
        self_references=self_references,
    )
    if keeping:
        roomed = dataclasses.replace(call, spec=room_keeping_checks(spec, n))
        # A longer read of the call is the same rows and more.
        kept = kept_or_warned(roomed.spec, n, 0, roomed.read, strict=checks is True)
        if kept is not None:
            return ordered(kept[0], roomed.spec)
    # Not kept -- by choice, or because they cannot be: the frame
    # `checks=False` gives.
    call = dataclasses.replace(call, spec=room_for_open_keys(spec, n))
    if method == "cartesian":
        _, frame = call.coverage(n)
    else:
        frame = call.read(0, n)
    return ordered(frame, call.spec)


def _prepared(
    spec: TableSpec,
    frame_rows: int,
    *,
    seed: int | None,
    references: References,
    pins: Pins,
    method: Method,
    cycles: int,
    self_references: int,
) -> Call:
    """The call every verb reads its rows from, its arguments checked: the
    parents resolved, and what is wrong with them said once a call."""
    parents = Parents(spec, references)
    # Points at the line that called the verb: this frame, the verb's, its.
    warn_unused(spec, parents, stacklevel=3)
    check_overlaps(spec, parents)
    return Call(
        spec,
        _frame_seed(seed),
        frame_rows,
        parents,
        pins=pins,
        cartesian=method == "cartesian",
        cycles=cycles,
        self_references=self_references,
    )


def ordered(frame: pl.DataFrame, spec: TableSpec) -> pl.DataFrame:
    """`frame`'s rows sorted as `spec.order_by` declares: whole rows, so
    every value stays beside the others in its row. Stable, so rows that
    tie keep the order they were generated in. A drawn order is in order
    already."""
    if not spec.order_by or spec.order == "drawn":
        return frame
    return frame.sort(
        frames.columns(spec.order_by),
        descending=list(spec.descending),
        nulls_last=True,
        maintain_order=True,
    )


def describe_bytes(size: int) -> str:
    """A byte count as the unit a reader thinks in."""
    if size < 1024:
        return f"{size:,} bytes"
    scaled = float(size)
    for unit in ("KiB", "MiB", "GiB"):
        scaled /= 1024
        if scaled < 1024 or unit == "GiB":
            return f"{scaled:,.1f} {unit}"
    raise AssertionError  # pragma: no cover - the loop returns at GiB


def _check_size(spec: TableSpec, n: int, max_bytes: int | None) -> None:
    """Says how large the frame will be before it is allocated.

    The first sign that a spec is too big for the machine is usually the
    machine swapping, and the estimate costs nothing -- it is read off the
    declaration. A warning rather than a refusal by default, because a ten
    gigabyte frame on a machine with sixty-four is a reasonable thing to
    ask for; `max_bytes` is for a caller who wants it refused, and
    `max_bytes=0` for one who wants neither.
    """
    if max_bytes == 0:
        return
    estimate = estimated_size(spec, n)
    limit = LARGE_FRAME_BYTES if max_bytes is None else max_bytes
    if estimate <= limit:
        return
    advice = (
        "scan() generates it as it is collected, and generate_batches() "
        "in batches; either holds a fraction of that at once."
    )
    if max_bytes is not None:
        raise GenerationError(
            f"{spec.name} at {n:,} rows is an estimated "
            f"{describe_bytes(estimate)}, over the max_bytes of "
            f"{describe_bytes(max_bytes)}. {advice}"
        )
    warnings.warn(
        f"{spec.name} at {n:,} rows is an estimated {describe_bytes(estimate)}, "
        f"which generate() allocates before it returns. {advice} Pass "
        "max_bytes=0 to silence this.",
        stacklevel=3,
    )


def _frame_seed(seed: int | None) -> int:
    """The frame seed: the first draw of the caller's seed, as it always was,
    so every column's values are what they were. Everything else -- each
    column, each pass, each batch -- derives its own seed from this one and
    a stable key."""
    return random.Random(seed).randrange(2**63)


def generate_batches(
    spec: SpecLike,
    n: int,
    *,
    batch_size: int = 100_000,
    method: Method = "random",
    seed: int | None = None,
    references: References = None,
    fixed: Mapping[str, Any] | None = None,
    checks: bool | None = None,
    cycles: int = 0,
    self_references: int = 0,
) -> Iterator[pl.DataFrame]:
    """Yields chunks of generated rows without holding all `n` in memory.

    Each batch is a window onto the one frame `seed` describes: a column no
    pass rewrites holds, batch by batch, exactly the rows `generate(n, seed=seed)`
    would, whatever `batch_size` is -- a nested column, and one rules or a
    foreign key into another table rewrite, and a composite key whose
    members have a finite or bounded space, included. What is drawn per
    batch instead -- deterministic, but not row for row the whole frame's --
    is any other composite key and a key into the spec's own rows.

    A `unique=True` column is a window too: its values are a permutation of
    its value space -- or, filled by a foreign key, of its parent's keys --
    unique across the whole `n` however it is batched; a parent too small
    for all `n` is refused before the first batch. A `__unique_together__`
    group it repairs rather than permutes, and a unique key into the spec's
    own rows, are drawn afresh per batch, so they are distinct within a
    batch and collide across batches only by chance.

    `fixed` pins columns as `generate()` takes it: a scalar for every row, or
    a sequence of all `n` values, which each batch takes its stretch of.
    *Added in 1.4.*

    `checks` keeps the spec's checks, as `generate()` keeps them, by
    default: each batch is the first rows that pass from where the last
    batch stopped reading, so a `unique=True` column stays unique across
    `n`, and the batches are `generate()`'s rows. Batches whose rows all
    pass are the batches `checks=False` gives. *Kept by default since 2.0;
    added in 1.7.*

    `cycles` and `self_references` damage a hierarchy as `generate()` does,
    and every batch holds the damage the whole frame holds there: the edits
    are drawn from the seed alone. *Added in 2.1.*

    Examples
    --------
    >>> spec = TableSpec("Orders", {"id": ColSpec(pl.Int64, unique=True)})
    >>> [batch.height for batch in generate_batches(spec, 25_000, batch_size=10_000, seed=1)]
    [10000, 10000, 5000]
    """
    spec = as_table_spec(spec)
    require_columns(spec)
    requires_whole_frame(spec, "generate_batches")
    check_drawn_order(spec, method)
    check_counts(n, batch_size)
    check_faults(spec, cycles, self_references)
    check_method(method)
    pins = checked_pins(spec, fixed, n, method) if fixed else Pins()
    keeping = resolve_checks(spec, checks, method, sequence_pins=pins.has_sequences)
    return batch_stream(
        spec,
        n,
        batch_size=batch_size,
        method=method,
        seed=seed,
        references=references,
        pins=pins,
        checks=keeping,
        strict=checks is True,
        cycles=cycles,
        self_references=self_references,
    )


def batch_stream(
    spec: TableSpec,
    n: int,
    *,
    batch_size: int,
    method: Method,
    seed: int | None,
    references: References,
    pins: Pins,
    checks: bool = False,
    strict: bool = False,
    cycles: int = 0,
    self_references: int = 0,
    frame_rows: int | None = None,
) -> Iterator[pl.DataFrame]:
    """`generate_batches` once its arguments are checked, as a generator --
    so the checks above run when it is called, not when it is first read.
    `checks` is whether to keep the spec's checks in each batch, as
    `resolve_checks` decided it beforehand; `strict` (`checks=True`) raises
    if they reject nearly every row, where the default stops keeping them
    from that batch on and says so. `frame_rows` is how many rows the whole
    frame holds when fewer are streamed -- a scan's `head` -- so what is laid
    out over a frame, or sized for one, is the frame's and not the head's."""
    if n == 0:
        return
    # The whole frame's rows, so every batch, and a scan's `head`, draws from
    # one key range.
    whole = frame_rows if frame_rows is not None else n
    keeping = checks
    call = _prepared(
        room_keeping_checks(spec, whole)
        if keeping
        else room_for_open_keys(spec, whole),
        whole,
        seed=seed,
        references=references,
        pins=pins,
        method=method,
        cycles=cycles,
        self_references=self_references,
    )
    check_shortfalls(call.spec, call.parents, n)

    produced = 0
    if method == "cartesian":
        # Built once, as `generate` builds it, and sliced to the batch size
        # (it is a cross-product, not a row count cap). The padding after it
        # is windowed like a random batch stream. Sized by the whole frame, so
        # a scan's `head` opens with the rows the whole scan does.
        call, first = call.coverage(min(call.frame_rows, batch_size))
        for offset in range(0, first.height, batch_size):
            yield first.slice(offset, batch_size)
        produced = first.height

    blocks = Blocks(call, n, batch_size)

    def read(offset: int, rows: int) -> pl.DataFrame:
        # Blocks hold the first `n` rows; kept rows can read past them.
        drawn = blocks.window(offset, rows) if offset + rows <= n else None
        return call.read(offset, rows, drawn=drawn)

    # Where the frame has been read to: `produced` while every row passes.
    cursor = produced
    while produced < n:
        current = min(n - produced, batch_size)
        kept = (
            kept_or_warned(call.spec, current, cursor, read, strict=strict)
            if keeping
            else None
        )
        if kept is not None:
            batch, used = kept
        else:
            keeping = False
            batch, used = read(cursor, current), current
        yield batch
        produced += current
        cursor += used
