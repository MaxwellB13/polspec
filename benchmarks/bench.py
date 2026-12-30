"""Measuring polspec's generator, reproducibly.

Two jobs, one harness:

- ``compare`` reproduces the table in ``docs/explanation/comparison.md``: the
  same four-column frame built by polspec, by hand-vectorised NumPy, and by a
  pure-Python loop.
- ``record`` and ``check`` guard against regressions: every case below is
  measured and written to JSON, and a later run is compared against it.

Three things make the numbers worth trusting, each of them a lesson from a
measurement that lied:

- **Every measurement gets its own process.** Generating twenty million
  strings leaves the allocator and the page cache in a state that makes the
  *next* measurement in the same process read differently -- an ``int64``
  column measured 0.0100s after a string benchmark and 0.0060s on its own.
- **Every measurement is repeated**, and reported as a minimum alongside its
  spread. One timed run of the four-column case varies by around 25% between
  runs, which is wider than most changes worth detecting.
- **Every run records the machine and the build.** ``codegen-units = 1`` alone
  moves the ``unique`` path by 2.1x, so a number without its cargo profile
  beside it cannot be compared against a number from last week.

That last point is a warning as much as a feature: ``check`` compares against a
baseline recorded on *some* machine, and only a baseline from *this* machine,
at this build profile, means anything. It says so when they disagree.

A baseline is therefore local, not committed. The workflow is to record one
before touching anything and compare against it afterwards:

    uv run --group bench python benchmarks/bench.py record   # before
    ... make the change, rebuild ...
    uv run --group bench python benchmarks/bench.py check    # after

`check` exits non-zero if any case regressed by more than `--tolerance`.
While iterating, `--suite quick` covers one case per engine branch, and
`--only NAME ...` narrows further.

The published comparison table comes from:

    uv run --group bench python benchmarks/bench.py compare
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import polspec
from polspec import (
    Bound,
    Check,
    ColRule,
    ColSpec,
    ForeignKey,
    FrameSpec,
    Hierarchy,
    PolymorphicKey,
    col,
)

ROOT = Path(__file__).resolve().parent.parent
BASELINE = Path(__file__).resolve().parent / "baseline.json"
SEED = 42

# A case has to regress by more than this before `check` calls it a regression.
# Generous on purpose: below it the harness is measuring the machine.
DEFAULT_TOLERANCE = 0.20

# A fast case keeps repeating until it has spent this long in total, so that
# its minimum settles rather than tracking whatever else the scheduler did.
MIN_SAMPLE_SECONDS = 0.5
MAX_REPEAT = 50


# ---------------------------------------------------------------------------
# The specs each case generates from
# ---------------------------------------------------------------------------

CATEGORIES = ["mammal", "reptile", "insect"]
NULL_P = 0.1
INT_LO, INT_HI = -100, 100
FLOAT_LO, FLOAT_HI = -2_000.0, 2_000.0
STR_MIN_LEN, STR_MAX_LEN = 5, 15
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


class DataSource(FrameSpec):
    """The four-column frame the published comparison table is built from."""

    string_1 = ColSpec(pl.String, nullable=False)
    enum_1 = ColSpec(pl.Enum(CATEGORIES), nullable=True, null_probability=NULL_P)
    int_1 = ColSpec(
        pl.Int64, bounds=Bound(INT_LO, INT_HI), nullable=True, null_probability=NULL_P
    )
    float_1 = ColSpec(
        pl.Float64,
        bounds=(FLOAT_LO, FLOAT_HI),
        nullable=True,
        null_probability=NULL_P,
    )


class OneString(FrameSpec):
    c = ColSpec(pl.String, string_length=(STR_MIN_LEN, STR_MAX_LEN))


class OnePattern(FrameSpec):
    """A pattern with classes, a repeat and an alternation: the walk through
    its automaton, since 1.4."""

    c = ColSpec(pl.String, pattern=r"^[A-Z]{2}-\d{4,6}(-(EU|US|UK))?$")


class UniquePattern(FrameSpec):
    """A unique pattern: each value decoded from its index in the pattern's
    numbering, through a keyed permutation."""

    c = ColSpec(pl.String, pattern=r"^[A-Z]{2}-[0-9]{6}$", unique=True)


class Derived(FrameSpec):
    """Two columns and one computed from them: the derive pass, since 1.4."""

    qty = ColSpec(pl.Int64, bounds=(1, 20))
    price = ColSpec(pl.Float64, bounds=(0.5, 100))
    total = ColSpec(pl.Float64, derive=col("qty") * col("price"))


class OneInt(FrameSpec):
    c = ColSpec(
        pl.Int64, bounds=Bound(INT_LO, INT_HI), nullable=True, null_probability=NULL_P
    )


class OneFloat(FrameSpec):
    c = ColSpec(
        pl.Float64,
        bounds=(FLOAT_LO, FLOAT_HI),
        nullable=True,
        null_probability=NULL_P,
    )


class OneEnum(FrameSpec):
    c = ColSpec(pl.Enum(CATEGORIES), nullable=True, null_probability=NULL_P)


class OneBool(FrameSpec):
    c = ColSpec(pl.Boolean, nullable=True, null_probability=NULL_P)


class OneDatetime(FrameSpec):
    """Temporal columns cross the boundary as integers and are cast back."""

    c = ColSpec(pl.Datetime("us"))


# Two unique cases, because the engine takes a different branch for each: a
# roomy domain draws and rejects, a crowded one uses Floyd's algorithm. A
# change that speeds one up and ruins the other is invisible with only one.
class UniqueRoomy(FrameSpec):
    c = ColSpec(pl.Int64, bounds=(0, 10_000_000_000), unique=True)


class UniqueCrowded(FrameSpec):
    c = ColSpec(pl.Int64, bounds=(0, 12_000_000), unique=True)


class UniqueString(FrameSpec):
    c = ColSpec(pl.String, string_length=(8, 12), unique=True)


class UniqueNullable(FrameSpec):
    """A unique key with nulls: each null spends no value, so a batch has to
    know how many nulls came before it."""

    c = ColSpec(
        pl.Int64,
        bounds=(0, 10_000_000_000),
        unique=True,
        nullable=True,
        null_probability=0.2,
    )


class Wide(FrameSpec):
    __columns__ = {f"c{i}": ColSpec(pl.Int64, bounds=(0, 1000)) for i in range(200)}


class Coverage(FrameSpec):
    """Small enough that the cartesian product is padding, not an explosion."""

    status = ColSpec(pl.Enum(["NEW", "PAID", "SHIPPED"]))
    flag = ColSpec(pl.Boolean)
    amount = ColSpec(pl.Int64, bounds=(-50, 50), nullable=True)


class Ruled(FrameSpec):
    """A post-generation pass: rules rewrite the rows their condition matches."""

    region = ColSpec(pl.Enum(["UK", "US", "EU"]))
    carrier = ColSpec(
        pl.String,
        choices=["RM", "UPS", "DHL"],
        rules=(
            ColRule(when=col("region") == "UK", choices=["RM"]),
            ColRule(when=col("region").is_in(["US", "EU"]), choices=["UPS", "DHL"]),
        ),
    )


class RuledRanges(FrameSpec):
    """Rules that give a range, and a value where one must be."""

    kind = ColSpec(pl.Enum(["sale", "refund", "fee"]))
    amount = ColSpec(
        pl.Int64,
        bounds=(-500, 500),
        nullable=True,
        rules=(
            ColRule(when=col("kind") == "refund", bounds=(None, -1)),
            ColRule(when=col("kind") == "sale", bounds=(1, None), nullable=False),
        ),
    )


class SelfKeyed(FrameSpec):
    """A self-referencing foreign key, sampled from the frame as it stands."""

    id = ColSpec(pl.Int64, unique=True, bounds=(0, 100_000_000))
    manager_id = ColSpec(pl.Int64, nullable=True)
    __foreign_keys__ = [ForeignKey("manager_id", references="self", ref_columns="id")]


class Linked(FrameSpec):
    """A link table: one pool of references wired into a forest of depth 5."""

    PARENT_REF = ColSpec(pl.String)
    CHILD_REF = ColSpec(pl.String)
    __hierarchy__ = Hierarchy(child="CHILD_REF", parent="PARENT_REF", max_depth=5)


class LinkedInt(FrameSpec):
    """`Linked` with integer references: no strings to draw, so the layout
    itself is most of the time (2.2.0 took 16.7 ms a million, 2.0 10.9)."""

    node = ColSpec(pl.Int64, unique=True)
    parent = ColSpec(pl.Int64, nullable=True)
    __hierarchy__ = Hierarchy(child="node", parent="parent", max_depth=5)


class LinkedKind(FrameSpec):
    """`LinkedInt` with its layout fixed by position (2.3): levels by share,
    and a kind column written with the links."""

    node = ColSpec(pl.Int64, unique=True)
    parent = ColSpec(pl.Int64, nullable=True)
    kind = ColSpec(
        pl.Enum(["file", "link", "folder"]),
        choices={"file": 0.8, "link": 0.15, "folder": 0.05},
    )
    __hierarchy__ = Hierarchy(
        child="node",
        parent="parent",
        max_depth=5,
        levels=[0.6, 0.2, 0.1, 0.06, 0.04],
        kind="kind",
        internal="folder",
    )


class FolderKey(FrameSpec):
    folder = ColSpec(pl.Int64, bounds=(10**9, 2 * 10**9), unique=True)


class LinkedKeyed(LinkedKind):
    """`LinkedKind` over another table (2.3): its folders -- roots, nodes
    with children and empty folders -- drawn from `FolderKey`'s keys."""

    __foreign_keys__ = [
        ForeignKey("parent", references=FolderKey, ref_columns="folder")
    ]


@functools.cache
def _folder_keys(n: int) -> pl.DataFrame:
    return FolderKey.generate(n, seed=SEED)


def _hierarchy_keyed(n: int) -> None:
    LinkedKeyed.generate(n, seed=SEED, references={FolderKey: _folder_keys(500_000)})


class FileKey(FrameSpec):
    file = ColSpec(pl.Int64, bounds=(3 * 10**9, 4 * 10**9), unique=True)


class LinkKey(FrameSpec):
    link = ColSpec(pl.Int64, bounds=(5 * 10**9, 6 * 10**9), unique=True)


_ITEM_TARGETS = {
    "file": (FileKey, "file"),
    "link": (LinkKey, "link"),
    "folder": (FolderKey, "folder"),
}


class Item(FrameSpec):
    """A key into the table its kind names (2.3), drawn with replacement."""

    kind = ColSpec(
        pl.Enum(["file", "link", "folder"]),
        choices={"file": 0.8, "link": 0.15, "folder": 0.05},
    )
    item = ColSpec(pl.Int64)
    __foreign_keys__ = [PolymorphicKey("item", on="kind", targets=_ITEM_TARGETS)]


class ItemUnique(Item):
    """`Item` holding each key once: the kind written in exact shares, each
    kind's rows a permutation of its table's keys."""

    item = ColSpec(pl.Int64, unique=True)


class LinkedPolymorphic(LinkedKind):
    """`LinkedKind` over three tables (2.3): its folders from `FolderKey`,
    its files and links from theirs."""

    __foreign_keys__ = [
        ForeignKey("parent", references=FolderKey, ref_columns="folder"),
        PolymorphicKey("node", on="kind", targets=_ITEM_TARGETS),
    ]


@functools.cache
def _item_tables() -> dict:
    return {
        FolderKey: _folder_keys(1_000_000),
        FileKey: FileKey.generate(1_000_000, seed=SEED),
        LinkKey: LinkKey.generate(1_000_000, seed=SEED),
    }


def _referencing(spec: type[FrameSpec]) -> Callable[[int], None]:
    def run(n: int) -> None:
        spec.generate(n, seed=SEED, references=_item_tables())

    return run


class LinkedWhole(Linked):
    """`Linked` laid out over the whole frame at once: 2.0's builder, which
    2.1's windowed default is measured against."""

    __hierarchy__ = Hierarchy(
        child="CHILD_REF", parent="PARENT_REF", max_depth=5, layout="whole"
    )


class Ordered(FrameSpec):
    """An event log in time order: a timestamp and four columns beside it,
    sorted once the frame is drawn."""

    TS = ColSpec(pl.Datetime("us"))
    USER = ColSpec(pl.Int64, bounds=(1, 100_000))
    AMOUNT = ColSpec(pl.Float64, distribution="lognormal")
    KIND = ColSpec(pl.Enum(["view", "click", "buy"]))
    NOTE = ColSpec(pl.String, string_length=(5, 12))
    __order_by__ = "TS"


class OrderedDrawn(Ordered):
    """`Ordered` with its timestamp drawn in order (2.2), nothing sorted."""

    __order__ = "drawn"


class Composite(FrameSpec):
    """A composite key, whose repair resamples the rows that repeat."""

    a = ColSpec(pl.Int64, bounds=(0, 5_000))
    b = ColSpec(pl.Int64, bounds=(0, 5_000))
    __unique_together__ = ["a", "b"]


# ---------------------------------------------------------------------------
# The reference implementations, for `compare`
# ---------------------------------------------------------------------------


def generate_numpy(n: int) -> pl.DataFrame:
    """Hand-vectorised NumPy.

    The string column uses a fixed width where polspec's is ragged 5-15:
    NumPy has no efficient way to vectorise per-row lengths, and writing the
    slow version would not be the fair comparison either. Strings dominate this
    frame's cost, so read the headline ratio with that in mind.
    """
    import numpy as np

    rng = np.random.default_rng(SEED)
    charset = np.frombuffer(CHARSET.encode("ascii"), dtype=np.uint8)

    idx = rng.integers(0, len(charset), size=(n, STR_MAX_LEN), dtype=np.uint8)
    string_1 = np.char.decode(charset[idx].view(f"S{STR_MAX_LEN}").reshape(-1), "ascii")

    enum_1 = rng.choice(np.array(CATEGORIES, dtype=object), size=n)
    enum_1[rng.random(n) < NULL_P] = None

    int_1 = rng.integers(INT_LO, INT_HI + 1, size=n).astype(np.float64)
    int_1[rng.random(n) < NULL_P] = np.nan

    float_1 = rng.uniform(FLOAT_LO, FLOAT_HI, size=n)
    float_1[rng.random(n) < NULL_P] = np.nan

    df = pl.DataFrame(
        {"string_1": string_1, "enum_1": enum_1, "int_1": int_1, "float_1": float_1}
    )
    return df.with_columns(
        pl.col("enum_1").cast(pl.Enum(CATEGORIES)),
        pl.col("int_1").cast(pl.Int64, strict=False),
    )


def generate_python(n: int) -> pl.DataFrame:
    """A pure-Python loop over `random`, the version most people would write."""
    import random

    rng = random.Random(SEED)
    string_1: list[str | None] = [None] * n
    enum_1: list[str | None] = [None] * n
    int_1: list[int | None] = [None] * n
    float_1: list[float | None] = [None] * n

    for i in range(n):
        length = rng.randint(STR_MIN_LEN, STR_MAX_LEN)
        string_1[i] = "".join(rng.choices(CHARSET, k=length))
        enum_1[i] = None if rng.random() < NULL_P else rng.choice(CATEGORIES)
        int_1[i] = None if rng.random() < NULL_P else rng.randint(INT_LO, INT_HI)
        float_1[i] = None if rng.random() < NULL_P else rng.uniform(FLOAT_LO, FLOAT_HI)

    df = pl.DataFrame(
        {
            "string_1": pl.Series("string_1", string_1, dtype=pl.String),
            "enum_1": pl.Series("enum_1", enum_1, dtype=pl.String),
            "int_1": pl.Series("int_1", int_1, dtype=pl.Int64),
            "float_1": pl.Series("float_1", float_1, dtype=pl.Float64),
        }
    )
    return df.with_columns(pl.col("enum_1").cast(pl.Enum(CATEGORIES)))


def _validate_cyclic_hierarchy(n: int) -> None:
    """Validating a frame built to contain cycles.

    Its own case because the walk is the part with a cliff in it: advancing a
    lazy frame along itself nests its plan, and an implementation that slipped
    back into doing so took half a minute over fifty thousand rows rather than
    the twenty milliseconds it takes now.
    """
    from polspec import inspect as inspect_frame

    inspect_frame(Linked.spec, Linked.generate(n, seed=SEED, cycles=10))


# The verbs around generation: a foreign key drawn from a large parent, in
# one frame and in batches; profiling, of typed data and of the same data as
# text; validation; and importing polspec at all. Each frame a case reads is
# built once per process, by the warm-up, so it is not what is timed.


class Account(FrameSpec):
    account_id = ColSpec(pl.Int64, bounds=(1, 10_000_000), unique=True)


class Payment(FrameSpec):
    payment_id = ColSpec(pl.Int64, bounds=(1, 100_000_000), unique=True)
    account_id = ColSpec(pl.Int64, bounds=(1, 10_000_000))
    amount = ColSpec(pl.Float64, bounds=(0.0, 1_000.0))
    __foreign_keys__ = [ForeignKey("account_id", references=Account)]


class EveryPayment(FrameSpec):
    """`Payment`, but every account has one, and the rest are shared out."""

    payment_id = ColSpec(pl.Int64, bounds=(1, 100_000_000), unique=True)
    account_id = ColSpec(pl.Int64, bounds=(1, 10_000_000))
    amount = ColSpec(pl.Float64, bounds=(0.0, 1_000.0))
    __foreign_keys__ = [ForeignKey("account_id", references=Account, every_parent=True)]


class SkewedPayment(FrameSpec):
    """`Payment`, but a few accounts make most of them."""

    payment_id = ColSpec(pl.Int64, bounds=(1, 100_000_000), unique=True)
    account_id = ColSpec(pl.Int64, bounds=(1, 10_000_000))
    amount = ColSpec(pl.Float64, bounds=(0.0, 1_000.0))
    __foreign_keys__ = [ForeignKey("account_id", references=Account, skew=1.0)]


@functools.cache
def _accounts(n: int) -> pl.DataFrame:
    return Account.generate(n, seed=SEED)


def _foreign_key_parent(n: int) -> None:
    Payment.generate(n, seed=SEED, references={Account: _accounts(1_000_000)})


def _foreign_key_every_parent(n: int) -> None:
    EveryPayment.generate(n, seed=SEED, references={Account: _accounts(500_000)})


def _foreign_key_skew(n: int) -> None:
    SkewedPayment.generate(n, seed=SEED, references={Account: _accounts(500_000)})


def _foreign_key_batches(n: int) -> None:
    parent = {Account: _accounts(1_000_000)}
    for _ in Payment.generate_batches(
        n, batch_size=10_000, seed=SEED, references=parent
    ):
        pass


@functools.cache
def _profiled_frame(n: int, *, text: bool) -> pl.DataFrame:
    frame = DataSource.generate(n, seed=SEED)
    return frame.select(pl.all().cast(pl.String)) if text else frame


def _profile(n: int) -> None:
    polspec.profile(_profiled_frame(n, text=False))


def _profile_text(n: int) -> None:
    polspec.profile(_profiled_frame(n, text=True))


class Product(FrameSpec):
    sku = ColSpec(pl.String, pattern=r"^SKU-[0-9]{6}$", unique=True)
    price = ColSpec(pl.Float64, bounds=(0.5, 500.0))


class Sale(FrameSpec):
    sale_id = ColSpec(pl.Int64, bounds=(1, 100_000_000), unique=True)
    account_id = ColSpec(pl.Int64, bounds=(1, 10_000_000), nullable=True)
    product_sku = ColSpec(pl.String)
    qty = ColSpec(pl.Int64, bounds=(1, 20))
    __foreign_keys__ = [
        ForeignKey("account_id", references=Account),
        ForeignKey("product_sku", references=Product, ref_columns="sku"),
    ]


@functools.cache
def _related(n: int) -> dict[str, pl.DataFrame]:
    """Three tables: `n` sales of 10,000 products to 100,000 accounts."""
    registry = polspec.Registry(Account, Product, Sale)
    sizes = {"Account": 100_000, "Product": 10_000, "Sale": n}
    return registry.generate_all(sizes, seed=SEED)


def _profile_all(n: int) -> None:
    """Profiling three tables, and the containment checks between them."""
    polspec.profile_all(_related(n))


def _synthesize_all(n: int) -> None:
    """The same three tables profiled, then a tenth of each generated."""
    polspec.synthesize_all(_related(n), scale=0.1, seed=SEED)


def _validate(n: int) -> None:
    DataSource.validate(_profiled_frame(n, text=False))


# What 1.6 speeds up, each recorded on 1.5 first: batches small enough that
# each is a fraction of an engine chunk; a scan of a frame with every kind of
# column a pass rewrites; the nested and decimal columns; an Enum validated;
# and the columns profiling reads slowest.


class Mixed11(FrameSpec):
    """Eleven columns: one of every kind a realistic table holds."""

    id = ColSpec(pl.Int64, bounds=(1, 100_000_000), unique=True)
    ref = ColSpec(pl.String, pattern=r"^ORD-[0-9]{6}$")
    status = ColSpec(pl.String, choices={"NEW": 0.2, "PAID": 0.5, "SHIPPED": 0.3})
    country = ColSpec(pl.Enum(["UK", "US", "DE"]))
    qty = ColSpec(pl.Int64, bounds=(1, 20))
    price = ColSpec(pl.Float64, bounds=(0.0, 500.0), nullable=True)
    total = ColSpec(pl.Float64, derive=col("qty") * col("price"), nullable=True)
    placed = ColSpec(pl.Date, bounds=(dt.date(2025, 1, 1), dt.date(2026, 1, 1)))
    email = ColSpec(pl.String, format="email")
    note = ColSpec(pl.String, string_length=(0, 40), nullable=True)
    tags = ColSpec(pl.List(pl.String), nullable=True)


class OneListInt(FrameSpec):
    values = ColSpec(pl.List(pl.Int64))


class OneListString(FrameSpec):
    values = ColSpec(pl.List(pl.String), nullable=True)


class OneDecimal(FrameSpec):
    amount = ColSpec(pl.Decimal(12, 2), bounds=(0, 1_000))


class OneUuid(FrameSpec):
    id = ColSpec(pl.String, format="uuid4")


def _batches(batch_size: int) -> Callable[[int], None]:
    def run(n: int) -> None:
        for _ in DataSource.generate_batches(n, batch_size=batch_size, seed=SEED):
            pass

    return run


def _scan_mixed(n: int) -> None:
    Mixed11.scan(n, seed=SEED).collect()


@functools.cache
def _frame_of(spec: type[FrameSpec], n: int) -> pl.DataFrame:
    return spec.generate(n, seed=SEED)


def _validate_enum(n: int) -> None:
    OneEnumOnly.validate(_frame_of(OneEnumOnly, n))


class OneEnumOnly(FrameSpec):
    """An Enum with no nulls: the column whose check 1.6 drops."""

    country = ColSpec(pl.Enum(["UK", "US", "DE"]))


def _validate_mixed(n: int) -> None:
    Mixed11.validate(_frame_of(Mixed11, n))


@functools.cache
def _spoilt(n: int) -> pl.DataFrame:
    """A `Mixed11` frame one claim in three fails, a row in a thousand."""
    return _frame_of(Mixed11, n).with_columns(
        pl.when(pl.int_range(pl.len()) % 1_000 == 0)
        .then(None)
        .otherwise(pl.col(name))
        .alias(name)
        for name in ("id", "qty", "email")
    )


def _inspect_failing(n: int) -> None:
    polspec.inspect(Mixed11, _spoilt(n))


def _validate_small(n: int) -> None:
    """`n` validations of a hundred rows: a test suite's use of it."""
    frame = _frame_of(Mixed11, 100)
    for _ in range(n):
        Mixed11.validate(frame)


def _profile_mixed(n: int) -> None:
    polspec.profile(_frame_of(Mixed11, n))


def _drift_mixed(n: int) -> None:
    polspec.drift(Mixed11, _frame_of(Mixed11, n))


class LowText(FrameSpec):
    """Text of a few values, which profiles to an Enum."""

    status = ColSpec(pl.String, choices={"NEW": 0.2, "PAID": 0.5, "SHIPPED": 0.3})


class FreeText(FrameSpec):
    """Text of no format or shape, every value distinct."""

    note = ColSpec(pl.String, string_length=(20, 40))


def _profile_of(spec: type[FrameSpec]) -> Callable[[int], None]:
    def run(n: int) -> None:
        polspec.profile(_frame_of(spec, n))

    return run


def _profile_uuid(n: int) -> None:
    polspec.profile(_frame_of(OneUuid, n))


def _import(_n: int) -> None:
    """A fresh interpreter importing Polars and then polspec: Polars is
    the larger share, and the same in every run, so a change is polspec's."""
    subprocess.run([sys.executable, "-c", "import polars, polspec"], check=True)


def _sink_parquet(n: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        DataSource.sink_parquet(Path(tmp) / "out.parquet", n, batch_size=100_000)


# What 2.0's engine is measured against (PLAN-2.0.0.md, pass 1), recorded on
# 1.7.0 first: frames of fixture size on 1, 4 and every thread, which one
# 65,536-row chunk per column holds to one thread each; small batches; lists
# in batches; 200 weighted categories; and checks kept at two reject rates.

# A case's thread count is set in its process's environment: Polars reads
# POLARS_MAX_THREADS, and the extension's own rayon pool RAYON_NUM_THREADS.
THREADS = (1, 4)
FIXTURE_SIZES = (1_000, 10_000, 65_536, 1_000_000, 20_000_000)


class Five(FrameSpec):
    """Five columns, one per base sampler: the 2.0 exit criteria's frame."""

    string_1 = ColSpec(pl.String, string_length=(STR_MIN_LEN, STR_MAX_LEN))
    enum_1 = ColSpec(pl.Enum(CATEGORIES), nullable=True, null_probability=NULL_P)
    int_1 = ColSpec(pl.Int64, bounds=(INT_LO, INT_HI), nullable=True)
    float_1 = ColSpec(pl.Float64, bounds=(FLOAT_LO, FLOAT_HI), nullable=True)
    bool_1 = ColSpec(pl.Boolean)


class Weighted3(FrameSpec):
    """Three weighted categories: the narrowest weighted draw."""

    c = ColSpec(pl.String, choices={"NEW": 0.2, "PAID": 0.5, "SHIPPED": 0.3})


class Weighted200(FrameSpec):
    """An Enum of 200 categories, weighted as a profiled one is: the
    sampler's search over cumulative weights, at its widest."""

    c = ColSpec(
        pl.String,
        choices={f"c{i:03d}": 1.0 / (i + 1) for i in range(200)},
    )


class Kept10(Mixed11):
    """Mixed11 with a check that rejects 10% of rows: two of qty's twenty."""

    __checks__ = [Check(col("qty") > 2, name="qty_above_2")]


class Kept50(Mixed11):
    """Mixed11 with a check that rejects half the rows."""

    __checks__ = [Check(col("qty") > 10, name="qty_above_10")]


def _batches_of(
    spec: type[FrameSpec], batch_size: int, **kw: Any
) -> Callable[[int], None]:
    def run(n: int) -> None:
        for _ in spec.generate_batches(n, batch_size=batch_size, seed=SEED, **kw):
            pass

    return run


# ---------------------------------------------------------------------------
# The case registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """One thing to measure, at one or more row counts.

    `suite` decides when it runs: "compare" cases build the published table,
    "regression" cases guard the engine. `run` takes a row count and does the
    work being timed, setup included -- if a caller has to pay for it, it is
    part of the measurement.
    """

    name: str
    suite: str
    sizes: tuple[int, ...]
    run: Callable[[int], Any]
    threads: int | None = None  # None: every thread the machine has


def _threaded(
    name: str, sizes: tuple[int, ...], run: Callable[[int], Any]
) -> tuple[Case, ...]:
    """The same work on every thread, and on each count in `THREADS`."""
    return (
        Case(name, "regression", sizes, run),
        *(Case(f"{name}_t{t}", "regression", sizes, run, threads=t) for t in THREADS),
    )


def _polspec(spec: type[FrameSpec], **kwargs: Any) -> Callable[[int], Any]:
    return lambda n: spec.generate(n, seed=SEED, **kwargs)


CASES: tuple[Case, ...] = (
    # The published comparison: one frame, three implementations.
    Case(
        "compare:polspec",
        "compare",
        (1_000, 10_000, 100_000, 1_000_000, 5_000_000, 20_000_000),
        _polspec(DataSource),
    ),
    Case(
        "compare:numpy",
        "compare",
        (1_000, 10_000, 100_000, 1_000_000, 5_000_000, 20_000_000),
        generate_numpy,
    ),
    Case(
        "compare:python",
        "compare",
        (1_000, 10_000, 100_000, 1_000_000),
        generate_python,
    ),
    # One column at a time, so a regression names the kind that caused it.
    Case("string", "regression", (20_000_000,), _polspec(OneString)),
    Case("pattern", "regression", (1_000_000,), _polspec(OnePattern)),
    Case("int64", "regression", (20_000_000,), _polspec(OneInt)),
    Case("float64", "regression", (20_000_000,), _polspec(OneFloat)),
    Case("enum", "regression", (20_000_000,), _polspec(OneEnum)),
    Case("bool", "regression", (20_000_000,), _polspec(OneBool)),
    Case("datetime", "regression", (20_000_000,), _polspec(OneDatetime)),
    # Whole frames.
    Case("mixed", "regression", (1_000_000, 20_000_000), _polspec(DataSource)),
    Case("wide_200_cols", "regression", (1_000, 100_000), _polspec(Wide)),
    # Draws without replacement: one case per branch of the engine.
    Case("unique_roomy", "regression", (1_000_000, 10_000_000), _polspec(UniqueRoomy)),
    Case(
        "unique_crowded", "regression", (1_000_000, 10_000_000), _polspec(UniqueCrowded)
    ),
    Case("unique_string", "regression", (1_000_000,), _polspec(UniqueString)),
    Case("unique_pattern", "regression", (1_000_000,), _polspec(UniquePattern)),
    # The passes that rewrite a frame after the engine has filled it.
    Case(
        "cartesian", "regression", (1_000_000,), _polspec(Coverage, method="cartesian")
    ),
    Case("rules", "regression", (1_000_000,), _polspec(Ruled)),
    Case("rules_ranged", "regression", (1_000_000,), _polspec(RuledRanges)),
    Case("derived", "regression", (1_000_000,), _polspec(Derived)),
    Case("foreign_key_self", "regression", (1_000_000,), _polspec(SelfKeyed)),
    Case(
        "foreign_key_self_batches_10k",
        "regression",
        (1_000_000,),
        _batches_of(SelfKeyed, 10_000),
    ),
    Case("unique_together", "regression", (1_000_000,), _polspec(Composite)),
    Case("hierarchy", "regression", (100_000, 1_000_000), _polspec(Linked)),
    Case("hierarchy_whole", "regression", (100_000, 1_000_000), _polspec(LinkedWhole)),
    Case("hierarchy_int", "regression", (100_000, 1_000_000), _polspec(LinkedInt)),
    Case("hierarchy_kind", "regression", (100_000, 1_000_000), _polspec(LinkedKind)),
    Case("hierarchy_keyed", "regression", (100_000, 1_000_000), _hierarchy_keyed),
    Case(
        "hierarchy_polymorphic",
        "regression",
        (100_000, 1_000_000),
        _referencing(LinkedPolymorphic),
    ),
    Case("polymorphic", "regression", (1_000_000,), _referencing(Item)),
    Case("polymorphic_unique", "regression", (1_000_000,), _referencing(ItemUnique)),
    Case(
        "hierarchy_batches_10k",
        "regression",
        (1_000_000,),
        _batches_of(Linked, 10_000),
    ),
    Case("ordered_sorted", "regression", (100_000, 1_000_000), _polspec(Ordered)),
    Case("ordered_drawn", "regression", (100_000, 1_000_000), _polspec(OrderedDrawn)),
    Case(
        "ordered_drawn_batches_10k",
        "regression",
        (1_000_000,),
        _batches_of(OrderedDrawn, 10_000),
    ),
    Case(
        "hierarchy_validate_cyclic",
        "regression",
        (100_000,),
        _validate_cyclic_hierarchy,
    ),
    # Streaming to disk, which no other case exercises.
    Case("sink_parquet", "regression", (1_000_000,), _sink_parquet),
    # Around generation.
    Case("foreign_key_parent", "regression", (1_000,), _foreign_key_parent),
    Case(
        "foreign_key_every_parent",
        "regression",
        (1_000_000,),
        _foreign_key_every_parent,
    ),
    Case("foreign_key_skew", "regression", (1_000_000,), _foreign_key_skew),
    Case("foreign_key_batches", "regression", (1_000_000,), _foreign_key_batches),
    Case("profile", "regression", (1_000_000,), _profile),
    Case("profile_text", "regression", (1_000_000,), _profile_text),
    Case("profile_all", "regression", (1_000_000,), _profile_all),
    Case("synthesize_all", "regression", (1_000_000,), _synthesize_all),
    Case("validate", "regression", (1_000_000,), _validate),
    Case("import", "regression", (1,), _import),
    # What 1.6 speeds up, against which its exit criteria are measured.
    Case("batches_10k", "regression", (1_000_000,), _batches(10_000)),
    Case("batches_1k", "regression", (1_000_000,), _batches(1_000)),
    Case("generate_mixed11", "regression", (1_000_000,), _polspec(Mixed11)),
    Case("scan_mixed11", "regression", (1_000_000,), _scan_mixed),
    Case("list_int", "regression", (1_000_000,), _polspec(OneListInt)),
    Case("list_string", "regression", (1_000_000,), _polspec(OneListString)),
    Case("decimal", "regression", (1_000_000,), _polspec(OneDecimal)),
    Case("validate_enum", "regression", (1_000_000,), _validate_enum),
    Case("validate_mixed11", "regression", (1_000_000,), _validate_mixed),
    Case("inspect_failing", "regression", (1_000_000,), _inspect_failing),
    Case("validate_small", "regression", (100,), _validate_small),
    Case("profile_mixed11", "regression", (1_000, 1_000_000), _profile_mixed),
    Case("drift_mixed11", "regression", (1_000, 1_000_000), _drift_mixed),
    Case("profile_uuid", "regression", (1_000_000,), _profile_uuid),
    Case("profile_low_text", "regression", (1_000_000,), _profile_of(LowText)),
    Case("profile_free_text", "regression", (1_000_000,), _profile_of(FreeText)),
    # What 2.0 speeds up, against which its exit criteria are measured.
    *_threaded("five", FIXTURE_SIZES, _polspec(Five)),
    Case("string_t1", "regression", (1_000_000,), _polspec(OneString), threads=1),
    Case(
        "unique_int64_t1", "regression", (1_000_000,), _polspec(UniqueRoomy), threads=1
    ),
    Case(
        "unique_string_t1",
        "regression",
        (1_000_000,),
        _polspec(UniqueString),
        threads=1,
    ),
    Case("unique_nullable", "regression", (1_000_000,), _polspec(UniqueNullable)),
    Case(
        "unique_nullable_batches_1k",
        "regression",
        (1_000_000,),
        _batches_of(UniqueNullable, 1_000),
    ),
    Case("batches_100", "regression", (100_000,), _batches_of(DataSource, 100)),
    Case("batches_mixed11_1k", "regression", (1_000_000,), _batches_of(Mixed11, 1_000)),
    Case("list_batches_1k", "regression", (1_000_000,), _batches_of(OneListInt, 1_000)),
    Case("weighted_200", "regression", (1_000_000,), _polspec(Weighted200)),
    Case(
        "weighted_200_t1", "regression", (1_000_000,), _polspec(Weighted200), threads=1
    ),
    Case("weighted_3_t1", "regression", (1_000_000,), _polspec(Weighted3), threads=1),
    Case("list_int_t1", "regression", (1_000_000,), _polspec(OneListInt), threads=1),
    Case("checks_10", "regression", (1_000_000,), _polspec(Kept10, checks=True)),
    Case("checks_50", "regression", (1_000_000,), _polspec(Kept50, checks=True)),
    Case(
        "checks_10_batches",
        "regression",
        (1_000_000,),
        _batches_of(Kept10, 100_000, checks=True),
    ),
    Case(
        "checks_50_batches",
        "regression",
        (1_000_000,),
        _batches_of(Kept50, 100_000, checks=True),
    ),
)

BY_NAME = {case.name: case for case in CASES}

# `quick` is the subset worth running while iterating: one per engine branch.
QUICK = {"mixed", "string", "int64", "unique_roomy", "unique_crowded"}


# ---------------------------------------------------------------------------
# Measuring, in a process of its own
# ---------------------------------------------------------------------------


def peak_rss_mb() -> float | None:
    """Peak resident set of *this* process, which is why each case gets one."""
    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes as wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        get_info = ctypes.windll.kernel32.K32GetProcessMemoryInfo
        get_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        get_info.restype = wintypes.BOOL
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if not get_info(handle, ctypes.byref(counters), counters.cb):
            return None
        return counters.PeakWorkingSetSize / 1e6

    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes.
    return peak / 1e3 if sys.platform.startswith("linux") else peak / 1e6


def measure(case: Case, n: int, repeat: int) -> dict[str, Any]:
    """One case at one size: a discarded warm-up, then repeated timed runs.

    The warm-up runs the real workload rather than a token one -- a
    thousand-row call warms the imports and the thread pool but not the
    allocation path a twenty-million-row call actually takes.

    `repeat` is a floor, not a count. A case that finishes in ten milliseconds
    has a spread of about 20% over three runs, which is wider than the
    threshold `check` is trying to enforce and would report a regression that
    is only the scheduler. So a fast case keeps running until it has spent
    `MIN_SAMPLE_SECONDS` in total, which costs almost nothing and brings the
    minimum somewhere near the true floor. A slow case is already stable and
    stops at `repeat`.
    """
    case.run(n)
    times = []
    total = 0.0
    while len(times) < repeat or (
        total < MIN_SAMPLE_SECONDS and len(times) < MAX_REPEAT
    ):
        start = time.perf_counter()
        case.run(n)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        total += elapsed
    return {
        "case": case.name,
        "n": n,
        "runs": len(times),
        "min": min(times),
        "median": statistics.median(times),
        "max": max(times),
        "peak_rss_mb": peak_rss_mb(),
        "threads": pl.thread_pool_size(),
    }


# ---------------------------------------------------------------------------
# What was measured, and on what
# ---------------------------------------------------------------------------


def cargo_profile() -> dict[str, Any]:
    """The `[profile.release]` table the extension was (probably) built with.

    Read from `Cargo.toml` rather than from the binary, which does not carry
    it. So this records intent, not proof -- but a profile change is the
    single likeliest reason two runs disagree, and an unrecorded one is
    invisible.
    """
    try:
        manifest = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return manifest.get("profile", {}).get("release", {})


def refuse_debug_build() -> None:
    """Exits when the extension is a debug build, whose every generation case
    would read as a regression of several times."""
    from polspec import _polspec

    # An extension from before 2.5 does not say.
    if getattr(_polspec, "DEBUG_BUILD", False):
        raise SystemExit(
            "The Rust extension is a debug build (a `uv sync` or `uv run` leaves "
            "one), several times slower than a release. Rebuild it first:\n"
            "    uv run --no-sync maturin develop --release"
        )


def extension_fingerprint() -> dict[str, Any]:
    """Size and mtime of the built extension, to tell two builds apart."""
    try:
        from polspec import _polspec
    except ImportError:
        return {"built": False}
    path = Path(_polspec.__file__)
    stat = path.stat()
    return {
        "built": True,
        "bytes": stat.st_size,
        "modified": dt.datetime.fromtimestamp(stat.st_mtime, dt.UTC).isoformat(),
    }


def metadata() -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as package_version

    try:
        polspec_version = package_version("polspec")
    except PackageNotFoundError:
        polspec_version = "unknown"

    return {
        "timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "polars": pl.__version__,
        "polspec": polspec_version,
        "polars_threads": pl.thread_pool_size(),
        "cargo_profile": cargo_profile(),
        "extension": extension_fingerprint(),
    }


def comparable(baseline: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """The metadata differences that make two runs not worth comparing."""
    interesting = ("processor", "polars_threads", "polars", "cargo_profile")
    return [
        f"{key}: baseline {baseline.get(key)!r} vs now {current.get(key)!r}"
        for key in interesting
        if baseline.get(key) != current.get(key)
    ]


# ---------------------------------------------------------------------------
# Driving it
# ---------------------------------------------------------------------------


def run_isolated(names: list[str], repeat: int) -> list[dict[str, Any]]:
    """Runs each (case, size) in a fresh interpreter and collects the JSON.

    The isolation is the point: a large case leaves the allocator and the page
    cache warm, and the next case in the same process reads faster or slower
    for reasons that have nothing to do with the code under test.
    """
    results: list[dict[str, Any]] = []
    for name in names:
        case = BY_NAME[name]
        for n in case.sizes:
            argv = [
                sys.executable,
                str(Path(__file__).resolve()),
                "_measure",
                "--case",
                name,
                "--size",
                str(n),
                "--repeat",
                str(repeat),
            ]
            env = dict(os.environ)
            if case.threads is not None:
                env["POLARS_MAX_THREADS"] = env["RAYON_NUM_THREADS"] = str(case.threads)
            completed = subprocess.run(  # noqa: S603 - fixed argv from this file's own case registry, no shell
                argv, capture_output=True, text=True, check=False, env=env
            )
            if completed.returncode != 0:
                print(f"  {name} n={n:,}: FAILED", file=sys.stderr)
                print(completed.stderr.strip()[-2000:], file=sys.stderr)
                continue
            result = json.loads(completed.stdout.strip().splitlines()[-1])
            results.append(result)
            # How far the typical run sits above the floor, which is what says
            # whether the floor is well determined. Not max/min: over dozens of
            # samples that reports the worst thing the scheduler ever did.
            lift = (
                (result["median"] - result["min"]) / result["min"]
                if result["min"]
                else 0
            )
            print(
                f"  {name:<22} n={n:>12,}  {result['min']:>9.4f}s"
                f"  ({result['runs']:>2} runs, median +{lift * 100:.1f}%)"
            )
    return results


def select(suite: str, only: list[str] | None) -> list[str]:
    if only:
        unknown = [name for name in only if name not in BY_NAME]
        if unknown:
            raise SystemExit(f"unknown case(s): {unknown}. Known: {sorted(BY_NAME)}")
        return only
    if suite == "quick":
        return [c.name for c in CASES if c.name in QUICK]
    return [c.name for c in CASES if c.suite == suite]


def print_comparison_table(results: list[dict[str, Any]]) -> None:
    """The markdown table `docs/explanation/comparison.md` publishes."""
    engines = ["polspec", "numpy", "python"]
    by_key = {(r["case"], r["n"]): r["min"] for r in results}
    sizes = sorted({r["n"] for r in results})

    print("\n| n_rows     | polspec (Rust) |     NumPy |    Python |")
    print("|-----------:|---------------:|----------:|----------:|")
    for n in sizes:
        cells = []
        for engine in engines:
            seconds = by_key.get((f"compare:{engine}", n))
            cells.append(f"{seconds:.4f}s" if seconds is not None else "skipped")
        print(f"| {n:>10,} | {cells[0]:>14} | {cells[1]:>9} | {cells[2]:>9} |")


def check(results: list[dict[str, Any]], tolerance: float) -> int:
    if not BASELINE.exists():
        raise SystemExit(
            f"no baseline at {BASELINE}. Record one on this machine first:\n"
            "    uv run --group bench python benchmarks/bench.py record"
        )
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    current_meta = metadata()

    differences = comparable(baseline["metadata"], current_meta)
    if differences:
        print("\nWARNING: the baseline was recorded under different conditions.")
        for line in differences:
            print(f"  - {line}")
        print("  Treat what follows as indicative only.\n")

    prior = {(r["case"], r["n"]): r["min"] for r in baseline["results"]}
    regressions: list[str] = []
    print(f"\n{'case':<22} {'n':>12} {'baseline':>10} {'now':>10} {'change':>9}")
    print("-" * 68)
    for result in results:
        was = prior.get((result["case"], result["n"]))
        if was is None:
            print(
                f"{result['case']:<22} {result['n']:>12,} {'-':>10} "
                f"{result['min']:>10.4f} {'new':>9}"
            )
            continue
        ratio = result["min"] / was
        flag = ""
        if ratio > 1 + tolerance:
            flag = "  REGRESSED"
            regressions.append(
                f"{result['case']} n={result['n']:,}: "
                f"{was:.4f}s -> {result['min']:.4f}s ({(ratio - 1) * 100:+.0f}%)"
            )
        elif ratio < 1 - tolerance:
            flag = "  improved"
        print(
            f"{result['case']:<22} {result['n']:>12,} {was:>10.4f} "
            f"{result['min']:>10.4f} {(ratio - 1) * 100:>8.0f}%{flag}"
        )

    if regressions:
        print(f"\n{len(regressions)} regression(s) beyond {tolerance:.0%}:")
        for line in regressions:
            print(f"  - {line}")
        return 1
    print(f"\nNo case regressed by more than {tolerance:.0%}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command",
        choices=["compare", "record", "check", "run", "_measure"],
        help=(
            "compare: the published table. record: write a baseline. "
            "check: compare against the baseline. run: measure without comparing."
        ),
    )
    parser.add_argument("--case", help="internal, or a single case to run")
    parser.add_argument("--size", type=int, help="internal: one row count")
    parser.add_argument("--repeat", type=int, default=3, help="timed runs per case")
    parser.add_argument(
        "--suite",
        default="regression",
        choices=["regression", "compare", "quick"],
        help="which cases to run (default: regression)",
    )
    parser.add_argument("--only", nargs="+", help="run only these named cases")
    parser.add_argument("--output", type=Path, help="write results as JSON here")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    args = parser.parse_args()

    # The child half of the isolation: measure one case and print one JSON line.
    if args.command == "_measure":
        print(json.dumps(measure(BY_NAME[args.case], args.size, args.repeat)))
        return 0

    refuse_debug_build()
    suite = "compare" if args.command == "compare" else args.suite
    names = select(suite, args.only)
    print(
        f"Measuring {len(names)} case(s), {args.repeat} timed run(s) each, "
        "one process per measurement.\n"
    )
    results = run_isolated(names, args.repeat)
    payload = {"metadata": metadata(), "results": results}

    if args.command == "compare":
        print_comparison_table(results)
    if args.output:
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.output}")
    if args.command == "record":
        BASELINE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nbaseline written to {BASELINE}")
    if args.command == "check":
        return check(results, args.tolerance)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
