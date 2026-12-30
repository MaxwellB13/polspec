"""The frame plumbing every verb shares.

`generate`, `validate`, the sinks and the `FrameSpec` facade all take the same
two things -- a `references=` mapping of parent frames, and a `method=` -- and
all move frames between the eager and lazy forms. Each module used to declare
its own copy of both aliases and its own coercer, which is four places to
agree with each other the day `references=` learns to take a path, or
`method=` gains a third value.

Internal: not part of the public API.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import polars as pl
import polars.selectors as cs

__all__ = [
    "Frame",
    "Method",
    "References",
    "column",
    "columns",
    "every",
    "for_each",
    "fresh",
    "is_pattern",
    "pieces",
    "plain",
    "to_eager",
    "to_lazy",
    "value_counts",
]

Frame = pl.DataFrame | pl.LazyFrame

#: Parent frames for foreign keys, keyed by the spec, its `FrameSpec` class,
#: or its name. `polspec.tablespec.resolve_references` turns any of the three
#: into a name.
References = Mapping[Any, Frame] | None

#: How `generate` draws its rows. See `polspec.generation.generate`.
Method = Literal["random", "cartesian"]


def column(name: str) -> pl.Expr:
    """A reference to the column named `name`, exactly.

    `pl.col("*")` is every column and `pl.col("^id$")` a regular expression,
    so a column named either is out of reach of `pl.col`. Those names are
    selected by name instead; every other name is the `pl.col` it always
    was, so the expressions validation compiles are unchanged for it.
    """
    return cs.by_name(name).as_expr() if is_pattern(name) else pl.col(name)


def plain(series: pl.Series) -> pl.Series:
    """`series`, renamed when its name is a pattern.

    Many `Series` methods run as a selection of the Series by its own name,
    so one named `^c$` -- a pattern that does not match itself -- loses
    itself: `fill_null`, `is_null`, `unique` and `explode` all fail on it.
    Code that measures a column's values, rather than naming
    it, takes the Series through here first.
    """
    return series.alias(PLAIN) if is_pattern(series.name) else series


#: The name a Series named as a pattern is measured, or drawn, under.
PLAIN = "__polspec_value"

#: The name of `value_counts`' count column, beside `PLAIN`: Polars' own
#: default, `count`, is a name a column of data can have.
COUNT = "__polspec_count"


def value_counts(series: pl.Series) -> pl.DataFrame:
    """`series`' distinct values and how often each occurs, as the columns
    `PLAIN` and `COUNT` -- whatever the series is named, `count` included."""
    return series.alias(PLAIN).value_counts(name=COUNT)


# The fewest rows worth a slice of their own, and the most slices made:
# past sixteen, more threads read no faster.
_SLICE_MIN = 16_384
_SLICES = 16


def pieces(size: int) -> list[tuple[int, int]]:
    """`size` rows as slices, each an offset and a length, to be read at
    once: one slice for a frame too small to gain, or on one thread."""
    count = max(1, min(_SLICES, pl.thread_pool_size(), size // _SLICE_MIN))
    step = -(-size // count)
    return [(i * step, step) for i in range(count)]


def every(values: pl.Series, holds: Callable[[pl.Expr], pl.Expr]) -> bool:
    """Whether `holds`, a condition on one value, is true of every one of
    `values`; a null answer is not held against it.

    Polars runs one expression over one column on one thread, so a pattern
    over a long column is asked of slices of it, which run at once."""
    answers = (
        values.alias(PLAIN)
        .to_frame()
        .select(
            holds(pl.col(PLAIN).slice(offset, length)).all().alias(str(i))
            for i, (offset, length) in enumerate(pieces(len(values)))
        )
    )
    return all(answers.row(0))


def for_each[T](
    names: Sequence[str], measure: Callable[[str], T], *, at_once: bool
) -> list[T]:
    """`measure` of each of a frame's columns, in the order named: `at_once`
    on a pool of threads, since Polars releases the GIL while it works, and
    otherwise one after another -- which is quicker for columns that take
    less time than a thread takes to start."""
    if not at_once or len(names) < 2:
        return [measure(name) for name in names]
    with ThreadPoolExecutor(max_workers=min(len(names), os.cpu_count() or 1)) as pool:
        return list(pool.map(measure, names))


def fresh(base: str, taken: Iterable[str]) -> str:
    """`base`, or `base_1`, `base_2`... -- the first not in `taken`. A helper
    column polspec adds beside the data's own takes its name from here, so
    no name is reserved from the data."""
    taken = set(taken)
    name, n = base, 0
    while name in taken:
        n += 1
        name = f"{base}_{n}"
    return name


def is_pattern(name: str) -> bool:
    """Whether Polars reads `name`, given as a column name, as a pattern: `*`
    for every column, or `^...$` for a regular expression."""
    return name == "*" or (name.startswith("^") and name.endswith("$"))


def columns(names: Iterable[str]) -> list[pl.Expr]:
    """`column` for each of `names`, for a `select` or a `struct` -- which,
    given the names as strings, would read them as patterns too."""
    return [column(name) for name in names]


def to_lazy(frame: Frame) -> pl.LazyFrame:
    """`frame` as a LazyFrame, leaving one that already is alone."""
    return frame.lazy() if isinstance(frame, pl.DataFrame) else frame


def to_eager(frame: Frame) -> pl.DataFrame:
    """`frame` as a DataFrame, collecting one that is lazy."""
    return frame.collect() if isinstance(frame, pl.LazyFrame) else frame


def sample_rows(frame: pl.DataFrame, n: int | None, seed: int = 0) -> pl.DataFrame:
    """`n` of `frame`'s rows, drawn at random from a fixed `seed` -- or the
    whole frame, when `n` is None or not fewer rows. The rows come back in
    the order they had in `frame`: a sorted file's sample is sorted too, so
    a profile can still see its order, and a sample read by eye reads in
    file order.

    Never the first `n`: a file is often sorted, by date or by key, and its
    head is not a sample of it.
    """
    if n is None:
        return frame
    if n <= 0:
        raise ValueError(f"sample must be a positive row count, got {n}")
    if n >= frame.height:
        return frame
    position = fresh("__polspec_position", frame.columns)
    return (
        frame.with_row_index(position)
        .sample(n, seed=seed)
        .sort(position)
        .drop(position)
    )


def out_of_order(columns: Sequence[str], descending: Sequence[bool]) -> pl.Expr:
    """Each row that belongs before the row above it, as `DataFrame.sort(by,
    descending, nulls_last=True)` orders rows -- what `order_by` claims, so
    validation and the profiler test it alike.

    Each column becomes its dense rank, which orders values exactly as that
    sort does -- NaN, categories and every dtype alike -- with a null ranked
    after every value. The ranks then compare as tuples, the first column
    the major key: a row is out of order when the tuple above it is greater.
    """
    ranks = [
        column(name).rank("dense", descending=desc).fill_null(pl.len() + 1)
        for name, desc in zip(columns, descending, strict=True)
    ]
    later = pl.lit(False)
    for rank in reversed(ranks):
        above = rank.shift(1)
        later = (above > rank) | ((above == rank) & later)
    return later.fill_null(False)


def text_format_casts(columns: Mapping[str, Any]) -> list[pl.Expr]:
    """The casts that write each date, datetime or time with a
    `text_format` as that text -- for `with_columns`, before a frame goes to
    a text file (CSV, NDJSON) -- so the file holds them as its source did.
    `columns` are a spec's, by name."""
    return [
        column(name).dt.strftime(spec.text_format).alias(name)
        for name, spec in columns.items()
        if getattr(spec, "text_format", None) is not None
    ]


def json_casts(schema: Mapping[str, Any], *, error: type[Exception]) -> list[pl.Expr]:
    """The casts that make a frame of `schema` one Polars' JSON writers can
    write -- for `with_columns` -- or `error` naming the column they cannot.

    JSON holds a category as its text, so an `Enum` or `Categorical` -- at
    any depth -- is cast to `String` first: the file is the same, and a list
    of them no longer panics Polars' writer (it does past a few hundred
    values). JSON has no bytes, and a `Binary` column panics the
    writer outright, so it is refused before anything is written.
    """
    casts = []
    for name, dtype in schema.items():
        if _holds(dtype, pl.Binary):
            raise error(
                f"Column {name!r} is {dtype}, and JSON has no bytes: write it "
                "to Parquet or Arrow IPC instead"
            )
        text = _categories_as_text(dtype)
        if text != dtype:
            casts.append(column(name).cast(text))
    return casts


def _holds(dtype: Any, kind: Any) -> bool:
    """Whether `dtype` is `kind` or holds one, at any depth."""
    if dtype == kind:
        return True
    if isinstance(dtype, (pl.List, pl.Array)):
        return _holds(dtype.inner, kind)
    if isinstance(dtype, pl.Struct):
        return any(_holds(f.dtype, kind) for f in dtype.fields)
    return False


def _categories_as_text(dtype: Any) -> Any:
    """`dtype` with every `Enum` and `Categorical` in it as `String`."""
    if isinstance(dtype, (pl.Enum, pl.Categorical)) or dtype in (
        pl.Enum,
        pl.Categorical,
    ):
        return pl.String
    if isinstance(dtype, pl.List):
        return pl.List(_categories_as_text(dtype.inner))
    if isinstance(dtype, pl.Array):
        return pl.Array(_categories_as_text(dtype.inner), dtype.size)
    if isinstance(dtype, pl.Struct):
        return pl.Struct(
            [pl.Field(f.name, _categories_as_text(f.dtype)) for f in dtype.fields]
        )
    return dtype
