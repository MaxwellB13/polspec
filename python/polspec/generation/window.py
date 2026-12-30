"""One generation call, and any window of the frame it describes.

`generate`, `generate_batches` and `scan` check their arguments and prepare
a `Call`: the spec, the frame's seed and length, the parents, the pins and
the damage. Rows are then read from it by position -- the engine's columns,
the pins over them, and every pass, in the order `polspec.pass_order`
derives -- so a frame, a batch and a longer read of a frame whose checks
are kept are all windows onto one thing.

Internal: not part of the public API.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cached_property, partial

import polars as pl

from polspec import frames
from polspec._ffi import chunk_size
from polspec.errors import GenerationError
from polspec.foreign_key import ForeignKey, PolymorphicKey
from polspec.generation.engine import generate_cartesian, generate_random, readable_at
from polspec.generation.order import drawn_column, drawn_values
from polspec.generation.parents import Parents
from polspec.generation.passes.derived import apply_derived
from polspec.generation.passes.foreign_keys import (
    SharedOut,
    apply_foreign_key,
    apply_shared_out,
    apply_windowed_self_key,
    is_shared_out,
    parent_keys_of,
    shared_out,
)
from polspec.generation.passes.hierarchy import (
    apply_hierarchy,
    apply_windowed_hierarchy,
)
from polspec.generation.passes.polymorphic import apply_polymorphic_key
from polspec.generation.passes.rules import apply_column_rules
from polspec.generation.passes.unique_together import apply_unique_together
from polspec.generation.pins import Pins
from polspec.generation.seeds import pass_seed
from polspec.pass_order import (
    hierarchy_keys,
    hierarchy_polymorphic,
    ordered_passes,
    passes_of,
    ranks_branches,
    rewritable_members,
)
from polspec.sizing import estimated_size
from polspec.spec import ColSpec
from polspec.tablespec import TableSpec

__all__ = ["Blocks", "Call", "check_shared_out"]

Runner = Callable[[pl.DataFrame], pl.DataFrame]


@dataclass(frozen=True)
class Call:
    """What a generation call settled before its first row.

    `frame_rows` is how many rows the whole frame holds, which a drawn
    order, a hierarchy, a self key and a key drawn distinct lay themselves
    out over whatever window is read. `cartesian` frames open with a
    coverage set (`coverage`).
    """

    spec: TableSpec
    seed: int
    frame_rows: int
    parents: Parents
    pins: Pins = field(default_factory=Pins)
    cartesian: bool = False
    cycles: int = 0
    self_references: int = 0
    # How each key that says (`is_shared_out`) shares the frame out, by the key
    # and the frame's length: settled once, for every window.
    _shared: dict[tuple[str, int], SharedOut] = field(default_factory=dict)

    def shared_out(self, fk: ForeignKey, parents: int) -> SharedOut:
        """The frame's rows shared out among `fk`'s `parents` keys."""
        at = (fk.name, self.frame_rows)
        if at not in self._shared:
            self._shared[at] = shared_out(
                fk,
                self.spec.columns,
                parents,
                self.frame_rows,
                pass_seed(self.seed, f"fk:{fk.name}"),
            )
        return self._shared[at]

    def read(
        self, offset: int, rows: int, *, drawn: pl.DataFrame | None = None
    ) -> pl.DataFrame:
        """Rows `[offset, offset + rows)` of the frame, passes and all.
        `drawn` is those rows' columns as the engine fills them, when a
        caller drew them already (`Blocks`).

        The engine numbers its chunks from the offset, so the same rows come
        back whatever stretch a call asks for."""
        if drawn is None:
            drawn = _drawn_columns(
                self.spec, rows, self.seed, offset, frame_rows=self.frame_rows
            )
        return _passed(_Window(self, offset), drawn)

    def coverage(self, rows: int) -> tuple[Call, pl.DataFrame]:
        """The rows a cartesian frame opens with: the coverage set, padded to
        `rows` where it is smaller. It is a property of the spec, not of a
        window, so it can hold more rows than were asked for; the call
        returned knows the frame that makes, and reads the rows past it."""
        drawn = generate_cartesian(dict(self.spec.columns), rows, self.seed)
        call = dataclasses.replace(self, frame_rows=max(self.frame_rows, drawn.height))
        return call, _passed(_Window(call, 0, coverage=True), drawn)


def check_shared_out(call: Call) -> None:
    """Refuses, before a row is made, a key whose rows cannot be shared out as
    it says: fewer of them than `every_parent` needs, or a hierarchy's."""
    in_tree = {fk.name for fk in hierarchy_keys(call.spec) if fk is not None}
    for fk in call.spec.foreign_keys:
        keys = call.parents.keys(fk) if is_shared_out(fk) else None
        if keys is None:
            continue
        if fk.name in in_tree:
            raise GenerationError(
                f"ForeignKey '{fk.name}' has every_parent or a skew on a column "
                f"{call.spec.name}'s __hierarchy__ writes, which gives its nodes "
                "children by its own branching. Drop them, or the hierarchy."
            )
        call.shared_out(fk, keys.height)


@dataclass(frozen=True)
class _Window:
    """Where a call is being read, and the seeds its passes take there."""

    call: Call
    offset: int
    coverage: bool = False

    @cached_property
    def columns(self) -> dict[str, ColSpec]:
        return dict(self.call.spec.columns)

    def frame_seed(self, key: str) -> int:
        """The seed of a pass drawn as a window onto the whole frame: a batch
        holds what the frame holds there."""
        return pass_seed(self.call.seed, key)

    def own_seed(self, key: str) -> int:
        """The seed of a pass drawn afresh in each window, keyed by where it
        starts, so no two repeat each other's draws."""
        seed = self.call.seed
        if self.offset:
            seed = pass_seed(seed, f"window:{self.offset}")
        return pass_seed(seed, key)


def _passed(window: _Window, df: pl.DataFrame) -> pl.DataFrame:
    """`df`, a window's columns as drawn, with the pins over them and every
    pass run, in dependency order.

    A pin replaces its column before the passes, so a pass reading a pinned
    column reads the pin. Each pass is seeded from the frame seed and a key
    naming what it is for -- a rules column's seed name, a foreign key's
    name, a composite key's members -- so neither the order the passes run
    in nor the columns declared around them change the values any one of
    them samples.
    """
    call = window.call
    if call.pins.values:
        pins = call.pins.window(window.offset, df.height)
        df = df.with_columns(pins.values())
    runners: dict[str, Runner] = {}
    for passes in (
        _rules,
        _derivations,
        _hierarchy,
        _foreign_keys,
        _polymorphic_keys,
        _composite_keys,
    ):
        runners.update(passes(window))
    for step in ordered_passes(call.spec):
        df = runners[step.key](df)
    return df


# One function a kind of pass, each yielding its passes by the key
# `pass_order` gives them. One that `pass_order` leaves out -- a key the
# hierarchy's pass writes, a composite key already distinct -- is not run.


def _rules(window: _Window) -> Iterator[tuple[str, Runner]]:
    for name, col in window.columns.items():
        if col.rules:
            yield (
                f"rules:{name}",
                partial(
                    apply_column_rules,
                    name=name,
                    spec=col,
                    seed=window.frame_seed(f"rules:{col.seed_name or name}"),
                    row_offset=window.offset,
                ),
            )


def _derivations(window: _Window) -> Iterator[tuple[str, Runner]]:
    for name, col in window.columns.items():
        if col.derive is not None:
            # Computed, not drawn: no seed.
            yield f"derive:{name}", partial(apply_derived, name=name, spec=col)


def _hierarchy(window: _Window) -> Iterator[tuple[str, Runner]]:
    call, hierarchy = window.call, window.call.spec.hierarchy
    if hierarchy is None:
        return
    damage = {"cycles": call.cycles, "self_references": call.self_references}
    if hierarchy.layout == "whole":
        run = partial(
            apply_hierarchy,
            columns=window.columns,
            hierarchy=hierarchy,
            seed=window.own_seed("hierarchy"),
            **damage,
        )
        yield "hierarchy", run
        return
    parent_fk, child_fk = hierarchy_keys(call.spec)
    tree_key = hierarchy_polymorphic(call.spec)
    parent_keys = call.parents.supplied(parent_fk)
    # A polymorphic key on the child column (2.3): each kind's leaves from
    # its branch's table, and the parent side from the parent key -- or,
    # without one, from the internal kind's branch.
    branches = {} if tree_key is None else call.parents.branches(tree_key)
    internal = branches.pop(hierarchy.internal, None)
    run = partial(
        apply_windowed_hierarchy,
        columns=window.columns,
        hierarchy=hierarchy,
        seed=window.frame_seed("hierarchy"),
        frame_rows=call.frame_rows,
        row_offset=window.offset,
        keyed=parent_fk is not None or child_fk is not None or tree_key is not None,
        parent_keys=parent_keys if parent_keys is not None else internal,
        child_keys=call.parents.supplied(child_fk),
        branch_keys=branches,
        **damage,
    )
    yield "hierarchy", run


def _foreign_keys(window: _Window) -> Iterator[tuple[str, Runner]]:
    call = window.call
    for fk in call.spec.foreign_keys:
        name = f"fk:{fk.name}"
        if windowed_self_key(call, fk):
            yield (
                name,
                partial(
                    apply_windowed_self_key,
                    columns=window.columns,
                    fk=fk,
                    frame_seed=call.seed,
                    key_seed=window.frame_seed(name),
                    frame_rows=call.frame_rows,
                    row_offset=window.offset,
                ),
            )
        elif fk.references == "self":
            yield name, partial(_self_keyed, window=window, fk=fk)
        else:
            yield name, partial(_keyed, window=window, fk=fk)


def _keyed(df: pl.DataFrame, *, window: _Window, fk: ForeignKey) -> pl.DataFrame:
    """`fk` drawn from its parent, as a window onto the whole frame's draw;
    a key whose parent was not given leaves its columns as drawn."""
    keys = window.call.parents.keys(fk) if df.height else None
    if keys is None:
        return df
    if is_shared_out(fk):
        shared = window.call.shared_out(fk, keys.height)
        return apply_shared_out(df, fk, keys, shared, row_offset=window.offset)
    name = f"fk:{fk.name}"
    return apply_foreign_key(
        df,
        window.columns,
        fk,
        keys,
        window.own_seed(name),
        row_offset=window.offset,
        key_seed=window.frame_seed(name),
    )


def _self_keyed(df: pl.DataFrame, *, window: _Window, fk: ForeignKey) -> pl.DataFrame:
    """A key into the spec's own rows, drawn from this window's as they stand
    when the pass runs."""
    if df.height == 0:
        return df
    seed = window.own_seed(f"fk:{fk.name}")
    return apply_foreign_key(df, window.columns, fk, parent_keys_of(fk, df), seed)


def windowed_self_key(call: Call, fk: ForeignKey) -> bool:
    """Whether a key into the spec's own rows is drawn from the whole frame
    (`apply_windowed_self_key`): a one-column key whose referenced column is
    one the engine draws and nothing changes after -- `readable_at` reads
    it, no pass rewrites it, no pin replaces it, and the frame is not
    cartesian. Any other self key draws from its window's own rows."""
    spec = call.spec
    if fk.references != "self" or call.cartesian or len(fk.columns) != 1:
        return False
    ref = fk.ref_columns[0]
    if (
        ref in call.pins.values
        or ref == drawn_column(spec)
        or not readable_at(spec.columns[ref])
    ):
        # A drawn order's column is not the engine's draw, which is what
        # `unique_at` reads.
        return False
    return not any(ref in p.writes for p in passes_of(spec))


def _polymorphic_keys(window: _Window) -> Iterator[tuple[str, Runner]]:
    call = window.call
    tree_key = hierarchy_polymorphic(call.spec)
    for key in call.spec.polymorphic_keys:
        if key is not tree_key:
            yield f"poly:{key.name}", _polymorphic(window, key)


def _polymorphic(window: _Window, key: PolymorphicKey) -> Runner:
    call = window.call
    branches = call.parents.branches(key)
    return partial(
        apply_polymorphic_key,
        columns=window.columns,
        key=key,
        branch_keys={value: got.values for value, got in branches.items()},
        seed=window.frame_seed(f"poly:{key.name}"),
        spec_name=call.spec.name,
        distinct=ranks_branches(call.spec, key),
        row_offset=window.offset,
        frame_rows=call.frame_rows,
    )


def _composite_keys(window: _Window) -> Iterator[tuple[str, Runner]]:
    for index, group in enumerate(window.call.spec.unique_together):
        name = f"unique_together:{','.join(sorted(group))}"
        yield (
            f"unique_together:{index}",
            partial(
                apply_unique_together,
                columns=window.columns,
                members=tuple(group),
                rewritable=rewritable_members(window.call.spec, group),
                seed=window.own_seed(name),
                # The permutation is keyed by the whole frame, so a window
                # takes the combinations the whole frame takes there. A
                # coverage set keeps its combinations: only repeats move.
                key_seed=window.frame_seed(name),
                row_offset=window.offset,
                jointly=not window.coverage,
            ),
        )


def _drawn_columns(
    spec: TableSpec, n: int, frame_seed: int, row_offset: int, *, frame_rows: int
) -> pl.DataFrame:
    """Rows `[row_offset, row_offset + n)` of every column as drawn, before
    any pass: the engine's, and a drawn order's column in order over the
    `frame_rows` the frame holds. Every column is seeded by its own name,
    so leaving the drawn one out of the engine's call moves no other."""
    in_order = drawn_column(spec)
    if in_order is None:
        return generate_random(dict(spec.columns), n, frame_seed, row_offset)
    engine = {k: v for k, v in spec.columns.items() if k != in_order}
    df = generate_random(engine, n, frame_seed, row_offset)
    values = drawn_values(
        in_order,
        spec.columns[in_order],
        frame_seed,
        frame_rows=frame_rows,
        row_offset=row_offset,
        rows=n,
        descending=spec.descending[0],
    )
    # With no other column the engine drew a frame of no rows, which takes
    # no column of `n`: the drawn one is then the frame.
    df = df.with_columns(values) if df.width else values.to_frame()
    return df.select(frames.columns(list(spec.columns)))


# The most a block of batch rows holds, in bytes, by `estimated_size`: enough
# whole chunks to fill every core for a narrow spec, few enough to bound the
# memory of a wide one.
BLOCK_BYTES = 64 * 1024**2


class Blocks:
    """A stream's engine columns, drawn a block of whole chunks at a time.

    The engine seeds each chunk of a column by its index, so a window that
    starts inside a chunk fills the chunk from its start and drops the head,
    and a window of one chunk fills it on one thread. A block starts on a
    chunk and spans many, filled in parallel, and each window is a slice of
    it: the rows the window would have drawn itself, without the waste.
    Every column is a window onto the frame -- a list's elements too, since
    2.0 -- and so is a drawn order's (2.2), so every column is blocked.
    """

    def __init__(self, call: Call, n: int, batch_size: int) -> None:
        self._call, self._n = call, n
        chunk = self._chunk = chunk_size()
        rows = chunk
        if columns := dict(call.spec.columns):
            per_chunk = estimated_size(TableSpec("block", columns), chunk)
            rows = max(chunk, BLOCK_BYTES // max(per_chunk, 1) * chunk)
        # Never fewer rows than a window, so a window is one slice of one block.
        self._rows = max(rows, -(-batch_size // chunk) * chunk)
        self._block: pl.DataFrame | None = None
        self._start = 0

    def window(self, offset: int, n: int) -> pl.DataFrame:
        """Rows `[offset, offset + n)`'s engine columns, in declaration order."""
        end = offset + n
        block = self._block
        if block is None or offset < self._start or end > self._start + block.height:
            start = offset - offset % self._chunk
            stop = min(
                self._n, max(start + self._rows, -(-end // self._chunk) * self._chunk)
            )
            block = self._block = _drawn_columns(
                self._call.spec,
                stop - start,
                self._call.seed,
                start,
                frame_rows=self._call.frame_rows,
            )
            self._start = start
        return block.slice(offset - self._start, n)
