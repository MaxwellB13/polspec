"""The case catalogue the contract tests share, said once.

`COLUMN_CASES` is one declared column per case, covering every field a
column can carry; `EVERY_DTYPE` is every Polars dtype that holds data,
nested to any depth. `contracts/test_roundtrip.py` holds each to the
round-trip property through `generate()`, and `contracts/test_streaming.py`
through `generate_batches()` and `scan()` -- one list, so a case added for
one is held to both.

On `pythonpath` (see `[tool.pytest.ini_options]`), like `helpers`.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import polars as pl
from polspec import (
    Check,
    ColRule,
    ColSpec,
    ForeignKey,
    Hierarchy,
    PolymorphicKey,
    TableSpec,
    col,
)

# ---------------------------------------------------------------------------
# Column matrix -- one declared column per case, round-tripped in isolation.
# ---------------------------------------------------------------------------

COLUMN_CASES: dict[str, ColSpec] = {
    # integers
    "int8": ColSpec(pl.Int8),
    "int16": ColSpec(pl.Int16),
    "int32": ColSpec(pl.Int32),
    "int64": ColSpec(pl.Int64),
    "uint8": ColSpec(pl.UInt8),
    "uint16": ColSpec(pl.UInt16),
    "uint32": ColSpec(pl.UInt32),
    "uint64": ColSpec(pl.UInt64),
    "int64_bounded": ColSpec(pl.Int64, bounds=(-100, 100)),
    "int64_nullable": ColSpec(pl.Int64, nullable=True, null_probability=0.3),
    "int64_always_null": ColSpec(pl.Int64, nullable=True, null_probability=1.0),
    "int64_lower_open": ColSpec(pl.Int64, bounds=(0, None)),
    "int64_upper_open": ColSpec(pl.Int64, bounds=(None, 0)),
    "int64_lower_open_nullable": ColSpec(pl.Int64, bounds=(0, None), nullable=True),
    # floats
    "float32": ColSpec(pl.Float32),
    "float64": ColSpec(pl.Float64),
    "float32_bounded": ColSpec(pl.Float32, bounds=(-1.0, 1.0)),
    "float64_bounded": ColSpec(pl.Float64, bounds=(-2.5, 2.5)),
    "float64_lower_open": ColSpec(pl.Float64, bounds=(0.0, None)),
    # NaN on a share of the present values; bounds and choices say nothing of it
    "float64_nan": ColSpec(pl.Float64, nan_probability=0.2),
    "float64_always_nan": ColSpec(pl.Float64, nan_probability=1.0),
    "float32_nan_bounded_nullable": ColSpec(
        pl.Float32,
        bounds=(-1.0, 1.0),
        nullable=True,
        null_probability=0.2,
        nan_probability=0.3,
    ),
    "float64_nan_choices": ColSpec(
        pl.Float64, choices=[0.5, 1.5], nan_probability=0.25
    ),
    "float16_nan": ColSpec(pl.Float16, nan_probability=0.5),
    # decimals: drawn as the physical integer, scaled back to the declared type
    "decimal": ColSpec(pl.Decimal(10, 2)),
    "decimal_bounded": ColSpec(pl.Decimal(10, 2), bounds=(0, "99.99")),
    "decimal_wide": ColSpec(pl.Decimal(38, 6), bounds=(-1, 1), nullable=True),
    "decimal_no_scale": ColSpec(pl.Decimal(5, 0), bounds=(None, 100)),
    "decimal_choices": ColSpec(
        pl.Decimal(4, 1), choices=[Decimal("0.5"), Decimal("1.5")]
    ),
    # lists and arrays: the value fields describe each element
    "list_int": ColSpec(pl.List(pl.Int64)),
    "list_int_bounded": ColSpec(pl.List(pl.Int64), bounds=(-5, 5), list_length=(1, 4)),
    "list_empty_only": ColSpec(pl.List(pl.Int64), list_length=(0, 0)),
    "list_nullable": ColSpec(pl.List(pl.Float64), nullable=True, null_probability=0.4),
    "list_float_nan": ColSpec(
        pl.List(pl.Float64), nan_probability=0.3, element_null_probability=0.1
    ),
    "array_float_nan": ColSpec(pl.Array(pl.Float32, 3), nan_probability=0.4),
    "list_enum": ColSpec(pl.List(pl.Enum(["x", "y"]))),
    "list_choices_weighted": ColSpec(pl.List(pl.String), choices={"a": 1.0, "b": 3.0}),
    "list_format": ColSpec(pl.List(pl.String), format="uuid4", list_length=(2, 2)),
    "list_string_len": ColSpec(pl.List(pl.String), string_length=(1, 3)),
    "list_date": ColSpec(
        pl.List(pl.Date), bounds=(dt.date(2020, 1, 1), dt.date(2020, 12, 31))
    ),
    "list_decimal": ColSpec(pl.List(pl.Decimal(6, 2)), bounds=(0, 10)),
    "list_bool": ColSpec(pl.List(pl.Boolean), choices={False: 0.2, True: 0.8}),
    "list_binary": ColSpec(pl.List(pl.Binary), string_length=(2, 2)),
    "list_categorical": ColSpec(pl.List(pl.Categorical), choices=["p", "q"]),
    "list_distribution": ColSpec(
        pl.List(pl.Float64), distribution="normal", bounds=(0.0, 1.0)
    ),
    "array_float": ColSpec(pl.Array(pl.Float64, 3), bounds=(0.0, 1.0)),
    "array_nullable": ColSpec(
        pl.Array(pl.Int64, 2), nullable=True, null_probability=0.3
    ),
    "array_enum": ColSpec(pl.Array(pl.Enum(["a", "b"]), 4)),
    # boolean
    "bool": ColSpec(pl.Boolean),
    "bool_weighted": ColSpec(pl.Boolean, choices={False: 0.3, True: 0.7}),
    # text and bytes
    "string": ColSpec(pl.String),
    "string_len": ColSpec(pl.String, string_length=(3, 8)),
    "string_choices": ColSpec(pl.String, choices=["a", "b", "c"]),
    "string_choices_weighted": ColSpec(pl.String, choices={"a": 1.0, "b": 2.0}),
    "binary": ColSpec(pl.Binary),
    "binary_len": ColSpec(pl.Binary, string_length=(2, 4)),
    # formats: a String column generated to satisfy its own validator
    "format_uuid4": ColSpec(pl.String, format="uuid4"),
    "format_email": ColSpec(pl.String, format="email"),
    "format_ipv4": ColSpec(pl.String, format="ipv4"),
    "format_ipv6": ColSpec(pl.String, format="ipv6"),
    "format_mac": ColSpec(pl.String, format="mac"),
    "format_hostname": ColSpec(pl.String, format="hostname"),
    "format_iso_country": ColSpec(pl.String, format="iso_country"),
    "format_iso_currency": ColSpec(pl.String, format="iso_currency"),
    "format_uuid7": ColSpec(pl.String, format="uuid7"),
    "format_ulid": ColSpec(pl.String, format="ulid"),
    "format_url": ColSpec(pl.String, format="url"),
    "format_iso_country3": ColSpec(pl.String, format="iso_country3"),
    # patterns: generated from since 1.4, and one that keeps its plain text
    "pattern": ColSpec(pl.String, pattern=r"^[A-Z]{2}-\d{4,6}(-(EU|US))?$"),
    "pattern_unique": ColSpec(pl.String, pattern=r"^ID\d{6}$", unique=True),
    "pattern_kept": ColSpec(pl.String, pattern=r"^[A-Za-z0-9]+$"),
    "format_nullable": ColSpec(
        pl.String, format="email", nullable=True, null_probability=0.3
    ),
    # a format widened with the values a column holds beside it
    "format_extended_finite": ColSpec(
        pl.String, format="iso_country", extra_values=["UK (ISO)", "UK (ISLANDS)"]
    ),
    "format_extended_template": ColSpec(
        pl.String, format="ipv4", extra_values={"NOT AVAILABLE": 0.05, "INVALID": 0.01}
    ),
    "format_extended_nullable": ColSpec(
        pl.String,
        format="email",
        extra_values=["n/a"],
        nullable=True,
        null_probability=0.3,
    ),
    "list_format_extended": ColSpec(
        pl.List(pl.String), format="uuid4", extra_values=["none"], list_length=(1, 3)
    ),
    "format_with_validator": ColSpec(
        pl.String, format="email", validators=[col("c").str.contains("@")]
    ),
    # temporal
    "date": ColSpec(pl.Date),
    "date_bounded": ColSpec(
        pl.Date, bounds=(dt.date(2020, 1, 1), dt.date(2021, 12, 31))
    ),
    "date_lower_open": ColSpec(pl.Date, bounds=(dt.date(2020, 1, 1), None)),
    "time": ColSpec(pl.Time),
    "datetime_us": ColSpec(pl.Datetime("us")),
    "datetime_ns": ColSpec(pl.Datetime("ns")),
    "datetime_bounded": ColSpec(
        pl.Datetime("us"),
        bounds=(dt.datetime(2020, 1, 1), dt.datetime(2021, 1, 1)),
    ),
    "duration_ms": ColSpec(pl.Duration("ms")),
    "duration_us": ColSpec(pl.Duration("us")),
    # enum / categorical
    "enum": ColSpec(pl.Enum(["x", "y", "z"])),
    "enum_weighted": ColSpec(
        pl.Enum(["x", "y", "z"]), choices={"x": 1.0, "y": 2.0, "z": 3.0}
    ),
    "enum_nullable": ColSpec(pl.Enum(["x", "y"]), nullable=True),
    "enum_choices_subset": ColSpec(pl.Enum(["x", "y", "z"]), choices=["x", "y"]),
    "categorical": ColSpec(pl.Categorical),
    "categorical_choices": ColSpec(pl.Categorical, choices=["p", "q"]),
    "categorical_u8": ColSpec(
        pl.Categorical(pl.Categories("roundtrip_u8", physical=pl.UInt8))
    ),
    "categorical_u16": ColSpec(
        pl.Categorical(pl.Categories("roundtrip_u16", physical=pl.UInt16))
    ),
    # distributions (each bounded, so validate has something to check)
    "int64_normal": ColSpec(
        pl.Int64,
        bounds=(0, 1_000),
        distribution="normal",
        distribution_params={"mean": 500.0, "std": 100.0},
    ),
    "int64_poisson": ColSpec(
        pl.Int64,
        bounds=(0, 100),
        distribution="poisson",
        distribution_params={"lambda": 4.0},
    ),
    "float64_uniform": ColSpec(pl.Float64, bounds=(0.0, 1.0), distribution="uniform"),
    "float64_lognormal": ColSpec(
        pl.Float64,
        bounds=(0.0, 100.0),
        distribution="lognormal",
        distribution_params={"mean": 1.0, "std": 0.5},
    ),
    "float64_exponential": ColSpec(
        pl.Float64,
        bounds=(0.0, 50.0),
        distribution="exponential",
        distribution_params={"rate": 0.5},
    ),
    "float64_gamma": ColSpec(
        pl.Float64,
        bounds=(0.0, 100.0),
        distribution="gamma",
        distribution_params={"shape": 2.0, "scale": 2.0},
    ),
    "float64_beta": ColSpec(
        pl.Float64,
        bounds=(0.0, 1.0),
        distribution="beta",
        distribution_params={"alpha": 2.0, "beta": 5.0},
    ),
    # a column validator that the declared bounds already imply
    "validator_implied_by_bounds": ColSpec(
        pl.Int64, bounds=(1, 10), validators=[pl.col("c") > 0]
    ),
    # bounds beyond 2**53 cross the boundary as integers, so nothing rounds
    "int64_bounds_above_2_53": ColSpec(
        pl.Int64, bounds=(9_007_199_254_740_990, 9_007_199_254_740_999)
    ),
    "uint64_bounds_at_the_maximum": ColSpec(
        pl.UInt64, bounds=(18_446_744_073_709_551_600, 18_446_744_073_709_551_615)
    ),
    # typed choices: no string round-trip on the way back from the engine
    "datetime_choices": ColSpec(
        pl.Datetime("us"),
        choices=[dt.datetime(2024, 1, 1, 12), dt.datetime(2025, 6, 30, 8, 30)],
    ),
    "binary_choices": ColSpec(pl.Binary, choices=[b"\x00\x01", b"\xff"]),
    # unique columns are drawn without replacement, from a domain with room
    "unique_int": ColSpec(pl.Int16, unique=True),
    "unique_bounded": ColSpec(pl.Int64, bounds=(1, 1_000), unique=True),
    "unique_string": ColSpec(pl.String, unique=True),
    "unique_choices": ColSpec(
        pl.String, choices=[f"c{i}" for i in range(400)], unique=True
    ),
    "unique_nullable": ColSpec(
        pl.Int32, bounds=(1, 400), unique=True, nullable=True, null_probability=0.3
    ),
    "unique_format": ColSpec(pl.String, format="uuid4", unique=True),
}


# ---------------------------------------------------------------------------
# Every dtype that holds data, nested to any depth -- and the census in
# `test_roundtrip.py` fails the day Polars adds a dtype this list does not
# name, which is how Int128, UInt128 and Float16 went unnoticed through 0.9.0.
# ---------------------------------------------------------------------------

EVERY_DTYPE = [
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.Int128,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.UInt128,
    pl.Float16,
    pl.Float32,
    pl.Float64,
    pl.Decimal(10, 2),
    pl.Boolean,
    pl.String,
    pl.Binary,
    pl.Date,
    pl.Time,
    pl.Datetime("us"),
    pl.Duration("ms"),
    pl.Enum(["a", "b"]),
    pl.Categorical,
    pl.List(pl.Int64),
    pl.Array(pl.Float64, 3),
    pl.Struct({"a": pl.Int64, "b": pl.String}),
    pl.Struct({}),
    # Nested to two levels, every way round.
    pl.List(pl.List(pl.Int64)),
    pl.List(pl.Struct({"a": pl.Int64})),
    pl.Array(pl.Struct({"a": pl.Int64}), 2),
    pl.Struct({"xs": pl.List(pl.Int64)}),
    pl.Struct({"inner": pl.Struct({"a": pl.Int64})}),
]
EVERY_DTYPE += [
    pl.Map(pl.String, pl.Int64),
    pl.Map(pl.Int64, pl.Struct({"a": pl.List(pl.Int8)})),
    pl.List(pl.Map(pl.Boolean, pl.String)),
]


# ---------------------------------------------------------------------------
# Table cases: specs whose passes rewrite the frame, in the seeded catalogue
# ---------------------------------------------------------------------------

d1, d2 = dt.date(2020, 1, 1), dt.date(2020, 1, 2)
TABLE_CASES: dict[str, TableSpec] = {
    "rules": TableSpec(
        "R",
        {
            "d": ColSpec(pl.Date, choices=[d1, d2]),
            "k": ColSpec(pl.Enum(["a", "b", "c"])),
            "v": ColSpec(
                pl.Int64,
                choices=[1, 2, 3],
                rules=[
                    ColRule(when=col("d").is_in([d1]), choices=[1]),
                    ColRule(when=col("k") == "b", choices=[2, 3]),
                ],
            ),
        },
    ),
    "rules_ranged": TableSpec(
        "RR",
        {
            "k": ColSpec(pl.Enum(["a", "b", "c"])),
            "v": ColSpec(
                pl.Int64,
                bounds=(-500, 500),
                nullable=True,
                null_probability=0.3,
                rules=[
                    ColRule(when=col("k") == "a", bounds=(None, -1)),
                    ColRule(when=col("k") == "b", nullable=False),
                ],
            ),
            "s": ColSpec(
                pl.String,
                format="email",
                nullable=True,
                null_probability=0.5,
                rules=[ColRule(when=col("k") == "c", nullable=False)],
            ),
        },
    ),
    "self_key": TableSpec(
        "N",
        {
            "ref": ColSpec(pl.String, unique=True, string_length=(8, 8)),
            "parent": ColSpec(pl.String, nullable=True, null_probability=0.2),
        },
        foreign_keys=[ForeignKey("parent", references="self", ref_columns="ref")],
    ),
    # A self key whose referenced column has nulls, so a row's value cannot
    # be read where a child points: drawn from each batch's own rows.
    "self_key_per_batch": TableSpec(
        "M",
        {
            "ref": ColSpec(
                pl.String,
                unique=True,
                string_length=(8, 8),
                nullable=True,
                null_probability=0.1,
            ),
            "parent": ColSpec(pl.String, nullable=True, null_probability=0.2),
        },
        foreign_keys=[ForeignKey("parent", references="self", ref_columns="ref")],
    ),
    "hierarchy": TableSpec(
        "H",
        {"child": ColSpec(pl.String), "parent": ColSpec(pl.String)},
        hierarchy=Hierarchy(child="child", parent="parent", max_depth=4),
    ),
    # 2.0's builder, kept for its frame: the digest 2.0 recorded for
    # `table/hierarchy` (2.1 made the windowed layout the default).
    "hierarchy_whole": TableSpec(
        "H",
        {"child": ColSpec(pl.String), "parent": ColSpec(pl.String)},
        hierarchy=Hierarchy(
            child="child", parent="parent", max_depth=4, layout="whole"
        ),
    ),
    # 2.3: which children have children fixed by position, levels by share,
    # and a kind column written with the links.
    "hierarchy_positional": TableSpec(
        "H",
        {
            "child": ColSpec(pl.String),
            "parent": ColSpec(pl.String),
            "kind": ColSpec(
                pl.Enum(["leaf", "branch"]), choices={"leaf": 0.9, "branch": 0.1}
            ),
        },
        hierarchy=Hierarchy(
            child="child",
            parent="parent",
            max_depth=3,
            levels=[0.6, 0.3, 0.1],
            kind="kind",
            internal="branch",
        ),
    ),
    "derived": TableSpec(
        "D",
        {
            "qty": ColSpec(pl.Int64, bounds=(1, 20)),
            "price": ColSpec(pl.Float64, bounds=(0.5, 100), nullable=True),
            "total": ColSpec(
                pl.Float64, derive=col("qty") * col("price"), nullable=True
            ),
        },
    ),
    "unique_together": TableSpec(
        "U",
        {
            "a": ColSpec(pl.Int8, bounds=(0, 50)),
            "b": ColSpec(pl.Int8, bounds=(0, 50)),
        },
        unique_together=[("a", "b")],
    ),
    "extras": TableSpec(
        "X",
        {"c": ColSpec(pl.String, format="iso_country", extra_values={"UK (ISO)": 0.2})},
    ),
    # An order drawn, not sorted (2.2): the first column in order from each
    # row's position, nulls last, and a column beside it seeded as ever.
    "drawn_order": TableSpec(
        "O",
        {
            "ts": ColSpec(
                pl.Datetime("us"),
                bounds=(dt.datetime(2025, 1, 1), dt.datetime(2026, 1, 1)),
                nullable=True,
                null_probability=0.1,
            ),
            "user": ColSpec(pl.Int64, bounds=(1, 1_000)),
        },
        order_by="ts",
        order="drawn",
    ),
}

# Checks kept by filtering: about half the free rows fail, so a kept
# frame is a longer read's passing rows -- whole, and batch by batch.
KEPT = TableSpec(
    "K",
    {
        "subtotal": ColSpec(pl.Float64, bounds=(0, 100)),
        "total": ColSpec(pl.Float64, bounds=(0, 110)),
        "status": ColSpec(pl.Enum(["NEW", "PAID"])),
    },
    checks=[Check(col("total") >= col("subtotal"), name="total_covers")],
)

# Batches and a scan across the engine's first chunk boundary, at 65,536
# rows: the column cases above stay inside one chunk. One column of
# every kind a window draws, a list among them, with a rule, a derived
# column and a foreign key, so the passes run on every window too.
STREAMED_PARENT = TableSpec(
    "P", {"id": ColSpec(pl.Int64, bounds=(1, 500), unique=True)}
)
STREAMED = TableSpec(
    "S",
    {
        "id": ColSpec(pl.Int64, bounds=(1, 10**8), unique=True),
        "ref": ColSpec(pl.String, pattern=r"^ORD-[0-9]{6}$"),
        "status": ColSpec(pl.String, choices={"NEW": 0.2, "PAID": 0.8}),
        "region": ColSpec(pl.Enum(["UK", "US"])),
        "carrier": ColSpec(
            pl.Enum(["RM", "UPS"]),
            rules=[ColRule(when=col("region") == "UK", choices=["RM"])],
        ),
        "qty": ColSpec(pl.Int64, bounds=(1, 20)),
        "price": ColSpec(pl.Float64, bounds=(0.5, 100), nullable=True),
        "total": ColSpec(pl.Float64, derive=col("qty") * col("price"), nullable=True),
        "placed": ColSpec(pl.Date, bounds=(dt.date(2025, 1, 1), dt.date(2026, 1, 1))),
        "email": ColSpec(pl.String, format="email"),
        "tags": ColSpec(pl.List(pl.String), nullable=True),
        "pair": ColSpec(pl.Struct({"a": pl.Int32, "b": pl.Boolean}), nullable=True),
        "account": ColSpec(pl.Int64, bounds=(1, 500)),
    },
    foreign_keys=[ForeignKey("account", references="P", ref_columns="id")],
)

# 2.5: a key every parent has a row by, the rest shared out, nulls counted.
SHARED = TableSpec(
    "SO",
    {
        "account": ColSpec(
            pl.Int64, bounds=(1, 500), nullable=True, null_probability=0.1
        ),
        "qty": ColSpec(pl.Int64, bounds=(1, 20)),
    },
    foreign_keys=[
        ForeignKey("account", references="P", ref_columns="id", every_parent=True)
    ],
)

# 2.5: keys whose parents share the rows by a skew, with the nulls drawn, and
# past a row each.
SKEWED = TableSpec(
    "SK",
    {
        "account": ColSpec(
            pl.Int64, bounds=(1, 500), nullable=True, null_probability=0.1
        ),
        "payer": ColSpec(pl.Int64, bounds=(1, 500)),
    },
    foreign_keys=[
        ForeignKey("account", references="P", ref_columns="id", skew=1.0),
        ForeignKey(
            "payer", references="P", ref_columns="id", skew=0.6, every_parent=True
        ),
    ],
)

# 2.3: a hierarchy over another table, its parent column keyed to it -- the
# nodes with children drawn from the parent's keys, the others from the
# child column's declaration.
KEYED_TREE_PARENT = TableSpec(
    "F", {"id": ColSpec(pl.String, unique=True, pattern=r"^F[0-9]{6}$")}
)
KEYED_TREE = TableSpec(
    "K",
    {
        "child": ColSpec(pl.String, unique=True),
        "parent": ColSpec(pl.String),
        "kind": ColSpec(
            pl.Enum(["leaf", "branch"]), choices={"leaf": 0.9, "branch": 0.1}
        ),
    },
    hierarchy=Hierarchy(
        child="child", parent="parent", max_depth=3, kind="kind", internal="branch"
    ),
    foreign_keys=[ForeignKey("parent", references="F", ref_columns="id")],
)

# A polymorphic key (2.3): alone, drawn with replacement by the drawn kind,
# and unique -- or unique with its kind -- its kind written in exact shares;
# then on a hierarchy's child column, each kind's leaves from its branch's
# table.
POLY_DOCS = TableSpec(
    "D", {"id": ColSpec(pl.String, unique=True, pattern=r"^D[0-9]{6}$")}
)
POLY_IMAGES = TableSpec(
    "I", {"id": ColSpec(pl.String, unique=True, pattern=r"^I[0-9]{6}$")}
)
_POLY_KINDS = ColSpec(
    pl.Enum(["doc", "image", "link"]), choices={"doc": 0.5, "image": 0.3, "link": 0.2}
)
_POLY_TARGETS = {"doc": ("D", "id"), "image": ("I", "id"), "link": None}
POLY_KEY = TableSpec(
    "P",
    {"kind": _POLY_KINDS, "ref": ColSpec(pl.String, nullable=True)},
    foreign_keys=[PolymorphicKey("ref", on="kind", targets=_POLY_TARGETS)],
)
POLY_UNIQUE = TableSpec(
    "U",
    {"kind": _POLY_KINDS, "ref": ColSpec(pl.String, unique=True)},
    foreign_keys=[PolymorphicKey("ref", on="kind", targets=_POLY_TARGETS)],
)
POLY_PAIR = TableSpec(
    "Q",
    {"kind": _POLY_KINDS, "ref": ColSpec(pl.String)},
    foreign_keys=[PolymorphicKey("ref", on="kind", targets=_POLY_TARGETS)],
    unique_together=[("kind", "ref")],
)
POLY_TREE = TableSpec(
    "T",
    {
        "child": ColSpec(pl.String, unique=True),
        "parent": ColSpec(pl.String),
        "kind": ColSpec(
            pl.Enum(["doc", "folder"]), choices={"doc": 0.9, "folder": 0.1}
        ),
    },
    hierarchy=Hierarchy(
        child="child", parent="parent", max_depth=3, kind="kind", internal="folder"
    ),
    foreign_keys=[
        PolymorphicKey(
            "child", on="kind", targets={"doc": ("D", "id"), "folder": ("F", "id")}
        )
    ],
)

# Table cases a stream cannot hold to the whole frame: a hierarchy laid out
# whole is not batched at all, and a key into the spec's own rows whose
# referenced column cannot be read at a row is drawn per batch (Known
# limitations).
PER_BATCH = frozenset({"hierarchy_whole", "self_key_per_batch"})
