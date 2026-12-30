"""`ForeignKey`: declaration-time checks, YAML persistence, and generation that
samples keys from a parent frame.

Validation of foreign keys against data lives in `test_validation.py`.
"""

import dataclasses

import polars as pl
import pytest
from polspec import (
    Check,
    ColRule,
    ColSpec,
    ForeignKey,
    FrameSpec,
    GenerationError,
    SpecError,
    TableSpec,
    ValidationError,
    col,
    diff,
    drift,
    from_dict,
    generate,
    generate_batches,
    inspect,
    scan,
    to_dict,
    to_markdown,
    to_mermaid,
)

# ---------------------------------------------------------------------------
# declaration
# ---------------------------------------------------------------------------


class CustomerFkSpec(FrameSpec):
    id = ColSpec(pl.Int64, unique=True)
    # A finite domain, so a child column with one of its own can reference it:
    # a key fills its column from the parent, which has to fit.
    code = ColSpec(pl.String, choices=["A", "B"])


def test_foreign_key_declaration_variations():
    # Single column, ref_columns defaults to the same name
    class SameNameFk(FrameSpec):
        id = ColSpec(pl.Int64)
        __foreign_keys__ = [ForeignKey("id", references=CustomerFkSpec)]

    fk = SameNameFk.spec.foreign_keys[0]
    assert fk.columns == ("id",)
    assert fk.ref_columns == ("id",)
    assert fk.references == "CustomerFkSpec"
    assert fk.target is CustomerFkSpec.spec
    assert fk.name == "fk_id__CustomerFkSpec"

    # Explicit ref_columns and name
    class RenamedFk(FrameSpec):
        customer_id = ColSpec(pl.Int64)
        __foreign_keys__ = [
            ForeignKey(
                "customer_id",
                references=CustomerFkSpec,
                ref_columns="id",
                name="customer_fk",
            )
        ]

    fk2 = RenamedFk.spec.foreign_keys[0]
    assert fk2.columns == ("customer_id",)
    assert fk2.ref_columns == ("id",)
    assert fk2.name == "customer_fk"

    # Composite key
    class CompositeFk(FrameSpec):
        a = ColSpec(pl.Int64)
        b = ColSpec(pl.String)
        __foreign_keys__ = [
            ForeignKey(
                ["a", "b"], references=CustomerFkSpec, ref_columns=["id", "code"]
            )
        ]

    fk3 = CompositeFk.spec.foreign_keys[0]
    assert fk3.columns == ("a", "b")
    assert fk3.ref_columns == ("id", "code")

    # Self reference
    class SelfFk(FrameSpec):
        id = ColSpec(pl.Int64, unique=True)
        parent_id = ColSpec(pl.Int64, nullable=True)
        __foreign_keys__ = [
            ForeignKey("parent_id", references="self", ref_columns="id")
        ]

    fk4 = SelfFk.spec.foreign_keys[0]
    assert fk4.references == "self"
    assert fk4.name == "fk_parent_id__self"


def test_foreign_key_mismatched_ref_columns_length_raises():
    with pytest.raises(SpecError, match="must have the same length"):
        ForeignKey(["a", "b"], references=CustomerFkSpec, ref_columns=["id"])


def test_foreign_key_rejects_invalid_references_type():
    with pytest.raises(SpecError, match="must be a FrameSpec subclass"):
        ForeignKey("a", references=123)  # type: ignore[arg-type]


def test_foreign_key_declaration_rejects_unknown_local_column():
    with pytest.raises(SpecError, match="unknown local column 'missing'"):

        class BadLocal(FrameSpec):
            a = ColSpec(pl.Int64)
            __foreign_keys__ = [ForeignKey("missing", references=CustomerFkSpec)]


def test_foreign_key_declaration_rejects_unknown_ref_column():
    with pytest.raises(SpecError, match="unknown column 'missing' on 'CustomerFkSpec'"):

        class BadRef(FrameSpec):
            a = ColSpec(pl.Int64)
            __foreign_keys__ = [
                ForeignKey("a", references=CustomerFkSpec, ref_columns="missing")
            ]


def test_foreign_key_declaration_rejects_dtype_mismatch():
    with pytest.raises(SpecError, match="not dtype-compatible"):

        class BadDtype(FrameSpec):
            a = ColSpec(pl.String)
            __foreign_keys__ = [
                ForeignKey("a", references=CustomerFkSpec, ref_columns="id")
            ]


def test_foreign_key_declaration_allows_string_enum_categorical_bucket():
    # String/Enum/Categorical are treated as one compatible domain bucket.
    class EnumChild(FrameSpec):
        code = ColSpec(pl.Enum(["A", "B"]))
        __foreign_keys__ = [
            ForeignKey("code", references=CustomerFkSpec, ref_columns="code")
        ]

    assert EnumChild.spec.foreign_keys[0].columns == ("code",)


def test_foreign_key_declaration_rejects_duplicate_names():
    with pytest.raises(SpecError, match="Duplicate ForeignKey name 'dup'"):

        class DupFk(FrameSpec):
            a = ColSpec(pl.Int64)
            b = ColSpec(pl.String)
            __foreign_keys__ = [
                ForeignKey(
                    "a", references=CustomerFkSpec, ref_columns="id", name="dup"
                ),
                ForeignKey(
                    "b", references=CustomerFkSpec, ref_columns="code", name="dup"
                ),
            ]


def test_foreign_key_inheritance_deduplicates_and_accumulates():
    class BaseFkSpec(FrameSpec):
        a = ColSpec(pl.Int64)
        __foreign_keys__ = [
            ForeignKey("a", references=CustomerFkSpec, ref_columns="id")
        ]

    class ExtendedFkSpec(BaseFkSpec):
        b = ColSpec(pl.String)
        __foreign_keys__ = [
            ForeignKey("b", references=CustomerFkSpec, ref_columns="code")
        ]

    assert len(ExtendedFkSpec.spec.foreign_keys) == 2
    fk_names = [fk.name for fk in ExtendedFkSpec.spec.foreign_keys]
    assert fk_names == ["fk_a__CustomerFkSpec", "fk_b__CustomerFkSpec"]


# ---------------------------------------------------------------------------
# YAML persistence
# ---------------------------------------------------------------------------


def test_foreign_key_yaml_roundtrip_self_reference(tmp_path):
    class HierarchySpec(FrameSpec):
        id = ColSpec(pl.Int64, unique=True)
        parent_id = ColSpec(pl.Int64, nullable=True)
        __foreign_keys__ = [
            ForeignKey("parent_id", references="self", ref_columns="id")
        ]

    yaml_path = tmp_path / "hierarchy_spec.yaml"
    HierarchySpec.to_yaml(yaml_path)
    assert "foreign_keys" in yaml_path.read_text()

    Loaded = FrameSpec.from_yaml(yaml_path)
    assert Loaded.spec.foreign_keys == (
        ForeignKey("parent_id", references="self", ref_columns="id"),
    )

    df_valid = pl.DataFrame({"id": [1, 2, 3], "parent_id": [None, 1, 1]})
    assert Loaded.validate(df_valid).height == 3

    df_invalid = pl.DataFrame({"id": [1, 2], "parent_id": [1, 999]})
    with pytest.raises(ValidationError, match="ForeignKey"):
        Loaded.validate(df_invalid)


def test_to_yaml_persists_foreign_keys_to_other_specs_by_name(tmp_path, recwarn):
    class Orders(FrameSpec):
        order_id = ColSpec(pl.Int64, unique=True)
        customer_id = ColSpec(pl.Int64)
        __foreign_keys__ = [
            ForeignKey("customer_id", references=CustomerFkSpec, ref_columns="id")
        ]

    path = tmp_path / "orders.yaml"
    Orders.to_yaml(path)
    assert [w for w in recwarn if "ForeignKey" in str(w.message)] == []
    assert "references: CustomerFkSpec" in path.read_text()

    loaded = FrameSpec.from_yaml(path)
    fk = loaded.spec.foreign_keys[0]
    assert fk.references == "CustomerFkSpec"
    assert fk.ref_columns == ("id",)
    assert fk.target is None  # a name, until a spec of that name is supplied
    parent = CustomerFkSpec.generate(20, seed=1)
    child = loaded.generate(50, seed=2, references={"CustomerFkSpec": parent})
    assert set(child["customer_id"].to_list()) <= set(parent["id"].to_list())
    loaded.validate(child, references={CustomerFkSpec: parent})


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------


class GenCustomerSpec(FrameSpec):
    id = ColSpec(pl.Int64, unique=True)
    name = ColSpec(pl.String)


class GenOrderSpec(FrameSpec):
    order_id = ColSpec(pl.Int64, unique=True)
    customer_id = ColSpec(pl.Int64, nullable=True, null_probability=0.3)
    __foreign_keys__ = [
        ForeignKey("customer_id", references=GenCustomerSpec, ref_columns="id")
    ]


def test_generate_foreign_key_samples_from_parent_when_references_supplied():
    customers = GenCustomerSpec.generate(5, seed=1)
    customer_ids = set(customers["id"].to_list())

    orders = GenOrderSpec.generate(200, seed=2, references={GenCustomerSpec: customers})
    non_null = [v for v in orders["customer_id"].to_list() if v is not None]

    assert non_null  # sanity: at least some non-null rows given the sample size
    assert all(v in customer_ids for v in non_null)
    # No validation error against the very parent it was sampled from.
    GenOrderSpec.validate(orders, references={GenCustomerSpec: customers})


def test_generate_foreign_key_is_reproducible_for_a_seed():
    customers = GenCustomerSpec.generate(50, seed=1)
    first = GenOrderSpec.generate(500, seed=2, references={GenCustomerSpec: customers})
    again = GenOrderSpec.generate(500, seed=2, references={GenCustomerSpec: customers})
    assert first.equals(again)


def test_generate_foreign_key_accepts_lazyframe_reference():
    customers = GenCustomerSpec.generate(5, seed=1)
    customer_ids = set(customers["id"].to_list())

    orders = GenOrderSpec.generate(
        50, seed=2, references={GenCustomerSpec: customers.lazy()}
    )
    non_null = [v for v in orders["customer_id"].to_list() if v is not None]
    assert non_null
    assert all(v in customer_ids for v in non_null)


def test_generate_foreign_key_without_references_uses_free_generation():
    # No `references` supplied: runs fine and behaves exactly as if the FK
    # weren't declared (deterministic given the same seed).
    orders_a = GenOrderSpec.generate(50, seed=2)
    orders_b = GenOrderSpec.generate(50, seed=2)
    assert orders_a.height == 50
    assert orders_a.equals(orders_b)


def test_generate_foreign_key_respects_null_probability():
    customers = GenCustomerSpec.generate(5, seed=1)
    orders = GenOrderSpec.generate(
        2_000, seed=7, references={GenCustomerSpec: customers}
    )
    null_frac = orders["customer_id"].null_count() / orders.height
    # null_probability=0.3 on a 2000-row sample; loose tolerance for randomness.
    assert 0.2 < null_frac < 0.4


def test_generate_foreign_key_self_reference():
    class EmployeeGenSpec(FrameSpec):
        id = ColSpec(pl.Int64, unique=True)
        manager_id = ColSpec(pl.Int64, nullable=True, null_probability=0.3)
        __foreign_keys__ = [
            ForeignKey("manager_id", references="self", ref_columns="id")
        ]

    emps = EmployeeGenSpec.generate(100, seed=3)
    ids = set(emps["id"].to_list())
    non_null_mgrs = [v for v in emps["manager_id"].to_list() if v is not None]
    assert non_null_mgrs
    assert all(v in ids for v in non_null_mgrs)


class _Employees(FrameSpec):
    id = ColSpec(pl.Int64, bounds=(1, 10**9), unique=True)
    manager_id = ColSpec(pl.Int64, nullable=True, null_probability=0.3)
    __foreign_keys__ = [ForeignKey("manager_id", references="self", ref_columns="id")]


@pytest.mark.parametrize("batch_size", [1, 77, 1_000])
def test_a_self_key_streams_as_its_whole_frame(batch_size):
    """2.1: a key into the spec's own rows is drawn from the whole frame, so
    its batches -- and a scan -- are `generate()`'s rows."""
    whole = _Employees.generate(3_000, seed=4)
    batches = _Employees.generate_batches(3_000, batch_size=batch_size, seed=4)
    assert pl.concat(list(batches)).equals(whole)
    assert _Employees.scan(3_000, seed=4, batch_size=batch_size).collect().equals(whole)
    _Employees.validate(whole)


@pytest.mark.parametrize("rows", [1, 5, 4_097])
def test_a_scans_head_holds_the_whole_frames_self_key(rows):
    """The self key is drawn from all `n` rows even when a `head` reads few."""
    whole = _Employees.generate(10_000, seed=4)
    head = _Employees.scan(10_000, seed=4).head(rows).collect()
    assert head.equals(whole.head(rows))


def test_a_batchs_children_point_anywhere_in_the_frame():
    """2.0 drew a batch's parents from that batch alone."""
    first = next(iter(_Employees.generate_batches(3_000, batch_size=300, seed=4)))
    own = set(first["id"].to_list())
    managers = [m for m in first["manager_id"].to_list() if m is not None]
    assert any(m not in own for m in managers)


def test_a_unique_self_key_is_unique_across_batches():
    class Chain(FrameSpec):
        id = ColSpec(pl.Int64, bounds=(1, 10**9), unique=True)
        next_id = ColSpec(pl.Int64, unique=True)
        __foreign_keys__ = [ForeignKey("next_id", references="self", ref_columns="id")]

    frame = pl.concat(list(Chain.generate_batches(2_000, batch_size=150, seed=8)))
    assert frame["next_id"].n_unique() == 2_000
    assert set(frame["next_id"].to_list()) == set(frame["id"].to_list())
    assert frame.equals(Chain.generate(2_000, seed=8))


def test_a_self_key_into_a_column_with_nulls_still_draws_per_batch():
    """A referenced column whose value at a row depends on the rows before
    it cannot be read where a child points: such a key draws from its own
    batch's rows, and every key still finds its parent."""

    class Nullable(FrameSpec):
        id = ColSpec(pl.Int64, unique=True, nullable=True, null_probability=0.1)
        manager_id = ColSpec(pl.Int64, nullable=True, null_probability=0.3)
        __foreign_keys__ = [
            ForeignKey("manager_id", references="self", ref_columns="id")
        ]

    for batch in Nullable.generate_batches(1_000, batch_size=200, seed=2):
        Nullable.validate(batch)


def test_generate_foreign_key_composite_samples_jointly():
    class RegionGenSpec(FrameSpec):
        tenant = ColSpec(pl.Int64)
        region_id = ColSpec(pl.Int64)
        __unique_together__ = [("tenant", "region_id")]

    class StoreGenSpec(FrameSpec):
        tenant = ColSpec(pl.Int64)
        region_id = ColSpec(pl.Int64)
        __foreign_keys__ = [
            ForeignKey(
                ["tenant", "region_id"],
                references=RegionGenSpec,
                ref_columns=["tenant", "region_id"],
            )
        ]

    regions = pl.DataFrame({"tenant": [1, 1, 2], "region_id": [10, 20, 10]})
    valid_pairs = {(1, 10), (1, 20), (2, 10)}

    stores = StoreGenSpec.generate(100, seed=4, references={RegionGenSpec: regions})
    pairs = set(
        zip(stores["tenant"].to_list(), stores["region_id"].to_list(), strict=True)
    )
    assert pairs <= valid_pairs
    StoreGenSpec.validate(stores, references={RegionGenSpec: regions})


def test_generate_foreign_key_unique_column_samples_without_replacement():
    class ProfileGenSpec(FrameSpec):
        user_id = ColSpec(pl.Int64, unique=True)
        __foreign_keys__ = [
            ForeignKey("user_id", references=GenCustomerSpec, ref_columns="id")
        ]

    customers = GenCustomerSpec.generate(10, seed=1)
    customer_ids = set(customers["id"].to_list())

    # Parent has exactly as many rows as requested: a clean one-to-one mapping
    # should come out as a permutation of the parent ids, with no duplicates.
    profiles = ProfileGenSpec.generate(
        10, seed=5, references={GenCustomerSpec: customers}
    )
    uids = profiles["user_id"].to_list()
    assert len(set(uids)) == len(uids)
    assert set(uids) == customer_ids


def test_generate_foreign_key_empty_parent_raises():
    empty_customers = pl.DataFrame({"id": pl.Series([], dtype=pl.Int64)})
    with pytest.raises(GenerationError, match="cannot generate values"):
        GenOrderSpec.generate(10, references={GenCustomerSpec: empty_customers})


def test_generate_foreign_key_parent_with_nulls_filters_them():
    parent_df = pl.DataFrame({"id": [1, None, 2, None, 3]})

    class ChildGenSpec(FrameSpec):
        id = ColSpec(pl.Int64, unique=True)
        customer_id = ColSpec(pl.Int64, nullable=False)
        __foreign_keys__ = [
            ForeignKey("customer_id", references=GenCustomerSpec, ref_columns="id")
        ]

    df = ChildGenSpec.generate(20, seed=42, references={GenCustomerSpec: parent_df})
    assert df["customer_id"].null_count() == 0
    assert set(df["customer_id"].to_list()).issubset({1, 2, 3})


def test_generate_foreign_key_parent_all_nulls_raises():
    all_null_parent = pl.DataFrame({"id": [None, None]})

    class ChildGenSpec(FrameSpec):
        id = ColSpec(pl.Int64, unique=True)
        customer_id = ColSpec(pl.Int64, nullable=False)
        __foreign_keys__ = [
            ForeignKey("customer_id", references=GenCustomerSpec, ref_columns="id")
        ]

    with pytest.raises(GenerationError, match="cannot generate values"):
        ChildGenSpec.generate(10, references={GenCustomerSpec: all_null_parent})


def test_generate_batches_and_sink_thread_foreign_key_references(tmp_path):
    customers = GenCustomerSpec.generate(5, seed=1)
    customer_ids = set(customers["id"].to_list())

    batches = list(
        GenOrderSpec.generate_batches(
            50, batch_size=10, seed=6, references={GenCustomerSpec: customers}
        )
    )
    all_vals = [v for b in batches for v in b["customer_id"].to_list() if v is not None]
    assert all_vals
    assert all(v in customer_ids for v in all_vals)

    out_path = tmp_path / "orders.csv"
    GenOrderSpec.sink_csv(out_path, 30, seed=6, references={GenCustomerSpec: customers})
    sunk = pl.read_csv(out_path)
    sunk_vals = [v for v in sunk["customer_id"].to_list() if v is not None]
    assert sunk_vals
    assert all(v in customer_ids for v in sunk_vals)


# ---------------------------------------------------------------------------
# A unique foreign key is a permutation of the parent's keys
# ---------------------------------------------------------------------------


class Account(FrameSpec):
    id = ColSpec(pl.Int64, unique=True)


class Profile(FrameSpec):
    """One profile per account: a unique column filled by a foreign key."""

    account_id = ColSpec(pl.Int64, unique=True)
    score = ColSpec(pl.Int64, bounds=(0, 9))
    __foreign_keys__ = [ForeignKey("account_id", references=Account, ref_columns="id")]


# Every size gives more than one batch of the 60,000 rows.
@pytest.mark.parametrize("batch_size", [997, 20_000, 45_000])
def test_a_unique_foreign_key_is_a_window_onto_the_whole_frame(batch_size):
    """Each batch's rows take the parent keys the whole frame's rows take
    there, so the column is unique across batches, not only within one."""
    accounts = Account.generate(80_000, seed=1)
    refs = {Account: accounts}
    whole = Profile.generate(60_000, seed=5, references=refs)
    batched = pl.concat(
        list(
            Profile.generate_batches(
                60_000, batch_size=batch_size, seed=5, references=refs
            )
        )
    )
    assert batched["account_id"].equals(whole["account_id"])
    assert whole["account_id"].n_unique() == 60_000
    assert whole["account_id"].is_in(accounts["id"].implode()).all()
    Profile.validate(batched, references=refs)


def test_a_parent_too_small_is_refused_before_the_first_batch():
    """Not when a later batch runs past it, halfway through writing a file."""
    refs = {Account: Account.generate(50, seed=1)}
    batches = Profile.generate_batches(60, batch_size=10, seed=5, references=refs)
    with pytest.raises(GenerationError, match="offers only 50 distinct value"):
        next(batches)
    with pytest.raises(GenerationError, match="for 60 row"):
        Profile.generate(60, seed=5, references=refs)


def test_a_many_to_one_foreign_key_is_a_window_onto_the_whole_frame():
    """With replacement, a key's draw is a window too: a batch's rows take
    the parent keys the whole frame's rows take there."""
    refs = {GenCustomerSpec: GenCustomerSpec.generate(50, seed=1)}
    whole = GenOrderSpec.generate(3_000, seed=5, references=refs)
    batched = pl.concat(
        list(
            GenOrderSpec.generate_batches(
                3_000, batch_size=1_000, seed=5, references=refs
            )
        )
    )
    assert batched.equals(whole)
    GenOrderSpec.validate(batched, references=refs)


# ---------------------------------------------------------------------------
# every_parent: each parent has at least one row
# ---------------------------------------------------------------------------

_ORDERS = TableSpec(
    "Orders",
    {
        "id": ColSpec(pl.Int64, bounds=(1, 1_000_000), unique=True),
        "ref": ColSpec(pl.String, format="email", unique=True),
    },
)
_KNOWN = {"Orders": generate(_ORDERS, 500, seed=1)}


def _lines(order: ColSpec | None = None, **given) -> TableSpec:
    """Order lines keyed to `_ORDERS`, every order having one."""
    key = {"columns": "order", "references": _ORDERS, "ref_columns": "id"}
    key |= {"every_parent": True, **given.pop("key", {})}
    columns = {
        "order": order or ColSpec(pl.Int64, bounds=(1, 1_000_000)),
        "ref": ColSpec(pl.String),
        "qty": ColSpec(pl.Int64, bounds=(1, 9)),
    }
    return TableSpec("Lines", columns, foreign_keys=[ForeignKey(**key)], **given)


_ID = ColSpec(pl.Int64, bounds=(1, 1_000_000))
_EVERY = {
    "plain": (_lines(), 5_000),
    "one_each": (_lines(), 500),
    "one_spare": (_lines(), 501),
    "nullable": (
        _lines(dataclasses.replace(_ID, nullable=True, null_probability=0.3)),
        5_000,
    ),
    "nullable_exactly": (
        _lines(dataclasses.replace(_ID, nullable=True, null_probability=0.3)),
        714,
    ),
    "unique": (_lines(dataclasses.replace(_ID, unique=True)), 500),
    "text": (_lines(key={"columns": "ref", "ref_columns": "ref"}), 5_000),
    "composite": (
        _lines(key={"columns": ["order", "ref"], "ref_columns": ["id", "ref"]}),
        5_000,
    ),
}


@pytest.mark.parametrize("case", _EVERY)
def test_every_parent_has_a_row(case):
    spec, rows = _EVERY[case]
    key = spec.foreign_keys[0]
    frame = generate(spec, rows, seed=1, references=_KNOWN)
    assert inspect(spec, frame, references=_KNOWN).passed
    keys = frame.select(key.columns).drop_nulls()
    assert keys.n_unique() == 500
    # Nulls at the declared rate, to the row.
    column = spec.columns[key.columns[0]]
    nulls = round(rows * (column.null_probability if column.nullable else 0.0))
    assert rows - keys.height == nulls
    assert drift(spec, frame).unchanged
    # A window is the whole frame's there, however it is read.
    batches = generate_batches(spec, rows, batch_size=333, seed=1, references=_KNOWN)
    assert pl.concat(batches).equals(frame)
    lazy = scan(spec, rows, seed=1, references=_KNOWN)
    assert lazy.head(100).collect().equals(frame.head(100))
    assert from_dict(to_dict(spec)) == spec


def test_the_rows_past_one_each_are_shared_out_evenly_at_random():
    """As drawing each on its own would: a mean of 20, and a variance near
    it, not every parent the same."""
    frame = generate(_lines(), 21 * 500, seed=1, references=_KNOWN)
    extra = frame.group_by("order").len()["len"].cast(pl.Float64) - 1
    assert extra.mean() == 20
    assert extra.var() == pytest.approx(20, rel=0.25)
    # Nor are the parents' first rows at the top of the frame.
    assert 300 < frame["order"].head(500).n_unique() < 400


def test_every_parent_under_cartesian_and_an_order():
    spec = _lines(order_by=["order", "qty"])
    frame = generate(spec, 2_000, seed=1, references=_KNOWN)
    assert inspect(spec, frame, references=_KNOWN).passed
    # The coverage set is larger than the rows asked for, and enough.
    flags = {f"f{i}": ColSpec(pl.Boolean) for i in range(9)}
    covered = _lines().with_columns(flags)
    frame = generate(covered, 1, method="cartesian", seed=1, references=_KNOWN)
    assert inspect(covered, frame, references=_KNOWN).passed


def test_no_rows_and_no_parent_frame_ask_nothing_of_the_parents():
    assert generate(_lines(), 0, seed=1, references=_KNOWN).height == 0
    assert generate(_lines(), 5, seed=1).height == 5


_NULLABLE = dataclasses.replace(_ID, nullable=True, null_probability=0.3)


@pytest.mark.parametrize(
    ("spec", "rows", "why"),
    [
        (_lines(), 499, "ask for at least 500,"),
        (_lines(_NULLABLE), 600, "hold 420 key.* at least 714,"),
        (_lines(dataclasses.replace(_ID, unique=True)), 501, "exactly one row"),
        (
            _lines(
                dataclasses.replace(
                    _NULLABLE, rules=[ColRule(when=col("qty") > 3, nullable=False)]
                )
            ),
            5_000,
            "the column's rules say so too",
        ),
        (
            _lines(
                _NULLABLE,
                key={"columns": ["order", "ref"], "ref_columns": ["id", "ref"]},
            ),
            5_000,
            "of which .'order'. are nullable",
        ),
    ],
)
def test_parents_that_cannot_each_have_a_row_are_refused_first(spec, rows, why):
    with pytest.raises(GenerationError, match=why):
        generate(spec, rows, references=_KNOWN)
    with pytest.raises(GenerationError, match=why):
        next(generate_batches(spec, rows, batch_size=10, references=_KNOWN))


def test_the_fewest_rows_named_are_enough():
    spec = _lines(_NULLABLE)
    generate(spec, 714, seed=1, references=_KNOWN)
    with pytest.raises(GenerationError):
        generate(spec, 713, seed=1, references=_KNOWN)


def test_a_key_into_its_own_rows_cannot_reach_every_one():
    with pytest.raises(SpecError, match="none could come last"):
        ForeignKey("a", references="self", every_parent=True)
    with pytest.raises(SpecError, match="must be True or False"):
        ForeignKey("a", references="P", every_parent=1)


def test_a_childless_parent_is_a_finding_of_the_whole_frame():
    spec = _lines()
    frame = generate(spec, 5_000, seed=1, references=_KNOWN)
    gone = sorted(_KNOWN["Orders"]["id"].head(7))
    held = frame.filter(~pl.col("order").is_in(gone))
    for given in (held, held.lazy()):
        (finding,) = inspect(spec, given, references=_KNOWN).findings
        assert finding.code == "childless_parent"
        assert finding.details["parents"] == 7
        assert len(finding.samples) == 5
        assert set(finding.samples) <= set(gone)
        assert finding.count is None and not finding.row_level
    assert inspect(spec, held, references=_KNOWN, foreign_keys=False).passed
    # A parent the parent table repeats, or leaves null, is asked for once or
    # not at all.
    parents = pl.concat([_KNOWN["Orders"]] * 2)
    parents = parents.vstack(parents.head(1).with_columns(id=pl.lit(None, pl.Int64)))
    assert inspect(spec, frame, references={"Orders": parents}).passed


def test_a_parent_the_local_dtype_cannot_hold_is_childless():
    parents = TableSpec("P", {"id": ColSpec(pl.Int64)})
    spec = TableSpec(
        "C",
        {"p": ColSpec(pl.Int8)},
        foreign_keys=[
            ForeignKey("p", references="P", ref_columns="id", every_parent=True)
        ],
    )
    known = {parents.name: pl.DataFrame({"id": [1, 1_000]})}
    frame = pl.DataFrame({"p": [1]}, schema={"p": pl.Int8})
    (finding,) = inspect(spec, frame, references=known).findings
    assert finding.samples == (1_000,)


def test_passing_rows_are_refused_where_they_leave_a_parent_childless():
    spec = _lines()
    frame = generate(spec, 5_000, seed=1, references=_KNOWN)
    order = frame["order"][0]
    spoilt = pl.when(pl.col("order") == order).then(99).otherwise("qty").alias("qty")
    report = inspect(spec, frame.with_columns(spoilt), references=_KNOWN)
    assert [f.code for f in report.findings] == ["bounds"]
    with pytest.raises(ValueError, match="1 have none"):
        report.passing_rows()
    # One row of a parent with others is taken, and what is left passes.
    twice = frame.with_row_index().filter(pl.col("order").is_duplicated())["index"][0]
    spoilt = pl.when(pl.int_range(pl.len()) == twice).then(99).otherwise("qty")
    report = inspect(spec, frame.with_columns(spoilt.alias("qty")), references=_KNOWN)
    kept = report.passing_rows().collect()
    assert kept.height == 4_999
    assert inspect(spec, kept, references=_KNOWN).passed


def test_checks_beside_every_parent_are_left_to_validation():
    spec = _lines(checks=[Check(col("qty") > 1, name="several")])
    with pytest.warns(UserWarning, match="could leave a parent with none"):
        generate(spec, 5_000, seed=1, references=_KNOWN)
    with pytest.raises(SpecError, match="every_parent=True"):
        generate(spec, 5_000, seed=1, references=_KNOWN, checks=True)


def test_every_parent_is_a_claim_of_its_own_to_diff_and_the_diagram():
    bare, every = _lines(key={"every_parent": False}), _lines()
    assert [(f.key, f.severity) for f in diff(bare, every)] == [
        ("every_parent:fk_order__Orders", "breaking")
    ]
    assert [f.severity for f in diff(every, bare)] == ["compatible"]
    assert "Orders ||--|{ Lines" in to_mermaid(every)
    assert "Orders ||--o{ Lines" in to_mermaid(bare)
    assert "every parent at least once" in to_markdown(every)


# ---------------------------------------------------------------------------
# skew: a few parents have most of the rows
# ---------------------------------------------------------------------------


def _skewed(skew: float, order: ColSpec | None = None, **given) -> TableSpec:
    return _lines(order, key={"every_parent": False, "skew": skew}, **given)


_SKEWED = {
    "by_rank": (_skewed(1.0), 20_000),
    "slight": (_skewed(0.5), 20_000),
    "steep": (_skewed(2.5), 20_000),
    "fewer_rows_than_parents": (_skewed(1.0), 100),
    "every_parent": (_lines(key={"skew": 1.0}), 20_000),
    "nullable": (_skewed(1.0, _NULLABLE), 20_000),
    "nullable_with_a_rule": (
        _skewed(
            1.0,
            dataclasses.replace(
                _NULLABLE, rules=[ColRule(when=col("qty") > 3, nullable=False)]
            ),
        ),
        20_000,
    ),
    "composite": (
        _lines(
            _NULLABLE,
            key={
                "columns": ["order", "ref"],
                "ref_columns": ["id", "ref"],
                "every_parent": False,
                "skew": 1.0,
            },
        ),
        20_000,
    ),
    # One row in nine passes, so rows are read well past the frame's own.
    "checked": (_skewed(1.0, checks=[Check(col("qty") > 8, name="big")]), 5_000),
}


@pytest.mark.parametrize("case", _SKEWED)
def test_a_skewed_key_is_one_frame_however_it_is_read(case):
    spec, rows = _SKEWED[case]
    frame = generate(spec, rows, seed=1, references=_KNOWN)
    assert inspect(spec, frame, references=_KNOWN).passed
    assert drift(spec, frame).unchanged
    batches = generate_batches(spec, rows, batch_size=997, seed=1, references=_KNOWN)
    assert pl.concat(batches).equals(frame)
    lazy = scan(spec, rows, seed=1, references=_KNOWN)
    assert lazy.head(90).collect().equals(frame.head(90))
    assert from_dict(to_dict(spec)) == spec


def _per_order(frame: pl.DataFrame) -> list[int]:
    return frame["order"].drop_nulls().unique_counts().sort(descending=True).to_list()


@pytest.mark.parametrize("skew", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("every", [False, True])
def test_the_parent_of_rank_k_has_rows_in_proportion_to_k_to_the_minus_skew(
    skew, every
):
    rows = 200_000
    spec = _lines(key={"skew": skew, "every_parent": every})
    counts = _per_order(generate(spec, rows, seed=1, references=_KNOWN))
    first = 500 if every else 0
    whole = sum(k**-skew for k in range(1, 501))
    for rank in (1, 2, 5):
        wanted = (rows - first) * rank**-skew / whole + every
        assert counts[rank - 1] == pytest.approx(wanted, rel=0.06)


def test_which_parents_are_busy_is_random_and_the_seeds():
    def busiest(seed: int) -> int:
        frame = generate(_skewed(1.5), 5_000, seed=seed, references=_KNOWN)
        return frame["order"].mode()[0]

    assert busiest(1) == busiest(1)
    assert len({busiest(seed) for seed in range(8)}) > 5


@pytest.mark.parametrize("skew", [-1, float("inf"), float("nan"), True, "1"])
def test_a_skew_is_a_number_from_zero_up(skew):
    with pytest.raises(SpecError, match="skew must be a number"):
        ForeignKey("a", references="P", skew=skew)


def test_a_skew_is_refused_where_no_parent_can_have_more():
    with pytest.raises(SpecError, match="skew on a unique column"):
        _skewed(1.0, dataclasses.replace(_ID, unique=True))
    with pytest.raises(SpecError, match="declare a Hierarchy"):
        ForeignKey("a", references="self", skew=1)


def test_drift_reports_a_skew_that_moved_and_validation_does_not():
    for declared, actual in ((1.0, 0.0), (1.0, 0.5), (0.5, 1.2)):
        spec = _skewed(declared)
        frame = generate(_skewed(actual), 20_000, seed=1, references=_KNOWN)
        assert inspect(spec, frame, references=_KNOWN).passed
        (finding,) = drift(spec, frame).findings
        assert (finding.code, finding.severity) == ("skew_moved", "compatible")
        assert finding.key == "foreign_key:fk_order__Orders__skew"
        assert finding.details["new"] == pytest.approx(actual, abs=0.06)
        assert drift(spec, frame, skew_tolerance=1.0).unchanged
        # A key that claims none is held to none.
        assert drift(_skewed(0), frame).unchanged


def test_too_few_rows_say_nothing_of_a_skew():
    frame = generate(_skewed(0), 20_000, seed=1, references=_KNOWN)
    for rows in (0, 1, 2):
        assert drift(_skewed(1.0), frame.head(rows)).unchanged


def test_a_skew_changed_is_a_field_changed_to_diff():
    (finding,) = diff(_skewed(0), _skewed(1)).findings
    assert (finding.code, finding.severity) == ("field_changed", "compatible")
    assert finding.details == {"field": "skew", "old": 0.0, "new": 1.0}
    assert "skew 1" in to_markdown(_skewed(1))


# ---------------------------------------------------------------------------
# a rule whose choices the key overwrites
# ---------------------------------------------------------------------------


def _ruled_key(rule: ColRule) -> TableSpec:
    order = dataclasses.replace(_ID, nullable=True, rules=[rule])
    return _lines(order, key={"every_parent": False})


def test_a_rule_choosing_a_keyed_columns_values_warns_when_generated():
    spec = _ruled_key(ColRule(when=col("qty") > 3, choices=[7]))
    with pytest.warns(UserWarning, match="rule on 'order' chooses its values") as got:
        generate(spec, 50, seed=1, references=_KNOWN)
    assert [w.filename for w in got] == [__file__]
    with pytest.warns(UserWarning, match="chooses its values") as got:
        list(generate_batches(spec, 50, batch_size=10, references=_KNOWN))
    assert len(got) == 1


def test_a_rule_the_key_keeps_does_not_warn(recwarn):
    kept = ColRule(when=col("qty") > 3, choices=[None])
    generate(_ruled_key(kept), 50, seed=1, references=_KNOWN)
    # Nor does one whose key is not filled.
    generate(_ruled_key(ColRule(when=col("qty") > 3, choices=[7])), 50, seed=1)
    assert not recwarn.list
