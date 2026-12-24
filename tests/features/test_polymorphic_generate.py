"""`PolymorphicKey`, generated (2.3): each row's key drawn from the table
its `on` column names -- alone, and on a hierarchy's child column.

Attachments point at documents and images, or at links not modelled yet;
a file store's contents are documents, images and folders, a folder
holding the rest.
"""

import polars as pl
import polspec
import pytest
from polspec import (
    Check,
    ColRule,
    ColSpec,
    ForeignKey,
    FrameSpec,
    GenerationError,
    Hierarchy,
    PolymorphicKey,
    Registry,
    SpecError,
    TableSpec,
    col,
    generate,
    generate_batches,
    validate,
)

SEED = 11


class Folder(FrameSpec):
    folder_id = ColSpec(pl.String, unique=True, pattern=r"F[0-9]{6}")


class Document(FrameSpec):
    doc_id = ColSpec(pl.String, unique=True, pattern=r"D[0-9]{6}")


class Image(FrameSpec):
    image_id = ColSpec(pl.String, unique=True, pattern=r"I[0-9]{6}")


KINDS = pl.Enum(["document", "image", "link"])
SHARES = {"document": 0.6, "image": 0.3, "link": 0.1}
TARGETS = {
    "document": (Document, "doc_id"),
    "image": (Image, "image_id"),
    "link": None,
}


class Attachment(FrameSpec):
    item_kind = ColSpec(KINDS, choices=SHARES)
    item_id = ColSpec(pl.String, nullable=True, string_length=(7, 7))
    __foreign_keys__ = [PolymorphicKey("item_id", on="item_kind", targets=TARGETS)]


class Pinned(FrameSpec):
    """Each document or image attached once."""

    item_kind = ColSpec(KINDS, choices=SHARES)
    item_id = ColSpec(pl.String, unique=True, string_length=(7, 7))
    __foreign_keys__ = [PolymorphicKey("item_id", on="item_kind", targets=TARGETS)]


class Contents(FrameSpec):
    folder_id = ColSpec(pl.String)
    item_kind = ColSpec(
        pl.Enum(["document", "image", "folder"]),
        choices={"document": 0.80, "image": 0.18, "folder": 0.02},
    )
    item_id = ColSpec(pl.String, unique=True)
    __hierarchy__ = Hierarchy(
        child="item_id",
        parent="folder_id",
        max_depth=4,
        kind="item_kind",
        internal="folder",
        levels=[0.90, 0.07, 0.02, 0.01],
    )
    __foreign_keys__ = [
        ForeignKey("folder_id", references="Folder"),
        PolymorphicKey(
            "item_id",
            on="item_kind",
            targets={
                "document": ("Document", "doc_id"),
                "image": ("Image", "image_id"),
                "folder": ("Folder", "folder_id"),
            },
        ),
    ]


@pytest.fixture(scope="module")
def tables() -> dict[str, pl.DataFrame]:
    return {
        "Folder": Folder.generate(3_000, seed=1),
        "Document": Document.generate(6_000, seed=2),
        "Image": Image.generate(3_000, seed=3),
    }


def _held(frame: pl.DataFrame, tables, column="item_id", on="item_kind") -> None:
    """Each branch's keys are its table's; a link's are the column's own."""
    every = pl.concat(
        [tables["Document"]["doc_id"], tables["Image"]["image_id"]]
    ).implode()
    links = frame.filter(pl.col(on) == "link")[column].drop_nulls()
    assert not links.is_in(every).any()
    for kind, table, ref in (
        ("document", "Document", "doc_id"),
        ("image", "Image", "image_id"),
        ("folder", "Folder", "folder_id"),
    ):
        if table not in tables:
            continue
        keys = frame.filter(pl.col(on) == kind)[column].drop_nulls()
        assert keys.is_in(tables[table][ref].implode()).all(), kind


# ---------------------------------------------------------------------------
# Alone, not unique
# ---------------------------------------------------------------------------


def test_each_row_draws_from_the_table_its_kind_names(tables):
    frame = Attachment.generate(4_000, seed=SEED, references=tables)
    Attachment.validate(frame, references=tables)
    _held(frame, tables)
    assert frame["item_id"].null_count() > 0  # nulls are the column's own


def test_without_its_tables_the_column_is_drawn_and_left_to_validation():
    frame = Attachment.generate(500, seed=SEED)
    report = Attachment.inspect(frame)
    assert {f.code for f in report.findings} == {"foreign_key_unresolved"}


def test_a_branch_added_moves_no_other(tables):
    class Bookmark(FrameSpec):
        url = ColSpec(pl.String, unique=True, pattern=r"U[0-9]{6}")

    class Linked(FrameSpec):
        item_kind = ColSpec(KINDS, choices=SHARES)
        item_id = ColSpec(pl.String, nullable=True, string_length=(7, 7))
        __foreign_keys__ = [
            PolymorphicKey(
                "item_id",
                on="item_kind",
                targets={**TARGETS, "link": (Bookmark, "url")},
            )
        ]

    given = {**tables, "Bookmark": Bookmark.generate(100, seed=4)}
    before = Attachment.generate(2_000, seed=SEED, references=tables)
    after = Linked.generate(2_000, seed=SEED, references=given)
    kept = pl.col("item_kind") != "link"
    assert before.filter(kept).equals(after.filter(kept))
    assert after.filter(~kept)["item_id"].drop_nulls().str.starts_with("U").all()


@pytest.mark.parametrize("batch_size", [1, 97, 1_000, 5_000])
def test_batches_are_the_frame(tables, batch_size):
    whole = Attachment.generate(3_000, seed=SEED, references=tables)
    batches = Attachment.generate_batches(
        3_000, batch_size=batch_size, seed=SEED, references=tables
    )
    assert pl.concat(batches).equals(whole)
    scanned = Attachment.scan(
        3_000, seed=SEED, batch_size=batch_size, references=tables
    )
    assert scanned.collect().equals(whole)


def test_a_registry_generates_every_branchs_table_first():
    frames = Registry(Attachment, Document, Image).generate_all(
        {"Document": 200, "Image": 200, "Attachment": 1_000}, seed=SEED
    )
    Attachment.validate(frames["Attachment"], references=frames)
    _held(frames["Attachment"], frames)


# ---------------------------------------------------------------------------
# Alone, unique: `on` written in exact shares
# ---------------------------------------------------------------------------


def test_a_unique_key_writes_its_kind_in_exact_shares(tables):
    frame = Pinned.generate(5_000, seed=SEED, references=tables)
    Pinned.validate(frame, references=tables)
    _held(frame, tables)
    counts = dict(frame["item_kind"].value_counts().iter_rows())
    assert counts == {"document": 3_000, "image": 1_500, "link": 500}
    assert frame["item_id"].is_unique().all()


@pytest.mark.parametrize("batch_size", [1, 333, 5_000])
def test_a_unique_keys_batches_are_the_frame(tables, batch_size):
    whole = Pinned.generate(2_500, seed=SEED, references=tables)
    batches = Pinned.generate_batches(
        2_500, batch_size=batch_size, seed=SEED, references=tables
    )
    assert pl.concat(batches).equals(whole)
    head = Pinned.scan(2_500, seed=SEED, batch_size=batch_size, references=tables)
    assert head.head(700).collect().equals(whole.head(700))


def test_a_nullable_kind_takes_its_null_share():
    spec = TableSpec(
        "Flagged",
        {
            "is_image": ColSpec(
                pl.Boolean,
                choices={False: 0.25, True: 0.75},
                nullable=True,
                null_probability=0.2,
            ),
            "ref": ColSpec(pl.String, unique=True, pattern=r"X[0-9]{6}"),
        },
        foreign_keys=[
            PolymorphicKey(
                "ref",
                on="is_image",
                targets={True: (Image, "image_id"), False: (Document, "doc_id")},
            )
        ],
    )
    given = {
        "Image": Image.generate(900, seed=2),
        "Document": Document.generate(300, seed=3),
    }
    frame = polspec.generate(spec, 1_000, seed=SEED, references=given)
    assert frame["is_image"].null_count() == 200
    assert frame["is_image"].sum() == 600
    images = frame.filter(pl.col("is_image"))["ref"]
    assert images.is_in(given["Image"]["image_id"].implode()).all()
    # A row with no kind names no table: its key is the column's own.
    assert frame.filter(pl.col("is_image").is_null())["ref"].str.starts_with("X").all()


def test_a_table_too_small_for_its_branch_is_refused_before_any_batch(tables):
    small = {**tables, "Image": Image.generate(1_000, seed=3)}
    message = (
        r"needs 1,500 distinct Image keys for item_kind='image', and Image offers 1,000"
    )
    with pytest.raises(GenerationError, match=message):
        Pinned.generate(5_000, seed=SEED, references=small)
    batches = Pinned.generate_batches(
        5_000, batch_size=100, seed=SEED, references=small
    )
    with pytest.raises(GenerationError, match=message):
        next(batches)


def test_tables_sharing_keys_are_refused_with_a_count():
    class Left(FrameSpec):
        id = ColSpec(pl.Int64, unique=True, bounds=(0, 999))

    class Right(FrameSpec):
        id = ColSpec(pl.Int64, unique=True, bounds=(500, 1_499))

    class Either(FrameSpec):
        side = ColSpec(pl.Enum(["left", "right"]))
        ref = ColSpec(pl.Int64, unique=True)
        __foreign_keys__ = [
            PolymorphicKey(
                "ref", on="side", targets={"left": (Left, "id"), "right": (Right, "id")}
            )
        ]

    given = {
        "Left": Left.generate(1_000, seed=1),
        "Right": Right.generate(1_000, seed=2),
    }
    with pytest.raises(
        GenerationError, match="500 of their keys appear in more than one"
    ):
        Either.generate(100, seed=SEED, references=given)
    with pytest.raises(GenerationError, match="unique_together"):
        next(Either.generate_batches(100, seed=SEED, references=given))


class Left(FrameSpec):
    id = ColSpec(pl.Int64, unique=True, bounds=(0, 999))


class Right(FrameSpec):
    id = ColSpec(pl.Int64, unique=True, bounds=(500, 1_499))


class Pair(FrameSpec):
    """Known by side and key together, as the overlap refusal advises."""

    side = ColSpec(pl.Enum(["left", "right"]), choices={"left": 0.7, "right": 0.3})
    ref = ColSpec(pl.Int64)
    note = ColSpec(pl.String, string_length=(1, 1))
    __unique_together__ = [("side", "ref")]
    __foreign_keys__ = [
        PolymorphicKey(
            "ref", on="side", targets={"left": (Left, "id"), "right": (Right, "id")}
        )
    ]


@pytest.fixture(scope="module")
def sides() -> dict[str, pl.DataFrame]:
    return {
        "Left": Left.generate(1_000, seed=1),
        "Right": Right.generate(1_000, seed=2),
    }


def test_a_key_unique_with_its_kind_draws_each_branch_distinct(sides):
    frame = Pair.generate(1_400, seed=SEED, references=sides)
    assert frame.select("side", "ref").is_unique().all()
    assert not frame["ref"].is_unique().all()  # the tables overlap
    assert frame["side"].value_counts().sort("side")["count"].to_list() == [980, 420]
    Pair.validate(frame, references=sides)
    streamed = Pair.generate_batches(1_400, batch_size=333, seed=SEED, references=sides)
    assert pl.concat(list(streamed)).equals(frame)


def test_a_key_unique_with_its_kind_needs_enough_of_each(sides):
    with pytest.raises(
        GenerationError,
        match=r"needs 1,050 distinct Left keys for side='left', and Left offers 1,000",
    ):
        Pair.generate(1_500, seed=SEED, references=sides)


def _known_by_side(ref: ColSpec, right=None) -> TableSpec:
    return TableSpec(
        "Known",
        {"side": Pair.side, "ref": ref},
        foreign_keys=[
            PolymorphicKey(
                "ref", on="side", targets={"left": (Left, "id"), "right": right}
            )
        ],
        unique_together=[("side", "ref")],
    )


@pytest.mark.parametrize("right", [None, (Right, "id")], ids=["no_table", "not_given"])
def test_a_branch_with_no_table_is_distinct_with_its_kind_too(sides, right):
    """Its rows take distinct values of the column's own declaration: here
    420 of them, which drawn freely from 1,500 would repeat."""
    spec = _known_by_side(ColSpec(pl.Int64, bounds=(0, 1_499), nullable=True), right)
    given = {"Left": sides["Left"]}
    frame = generate(spec, 1_400, seed=SEED, references=given)
    keyed = frame.drop_nulls("ref")
    assert keyed.select("side", "ref").is_unique().all()
    assert frame["ref"].null_count() > 0
    streamed = generate_batches(
        spec, 1_400, batch_size=333, seed=SEED, references=given
    )
    assert pl.concat(list(streamed)).equals(frame)


@pytest.mark.parametrize(
    "ref",
    [
        ColSpec(pl.Int64),
        ColSpec(pl.String),
        ColSpec(pl.String, choices={"x": 0.98, "y": 0.01, "z": 0.01}),
        ColSpec(pl.String, format="iso_country", extra_values={"ZZ": 0.5}),
        ColSpec(pl.Date),
    ],
    ids=["int", "text", "weighted_choices", "extras", "date"],
)
def test_a_branch_with_no_table_is_distinct_whatever_the_column(ref):
    spec = TableSpec(
        "Bare",
        {"side": ColSpec(pl.Enum(["left", "right"])), "ref": ref},
        foreign_keys=[
            PolymorphicKey("ref", on="side", targets={"left": None, "right": None})
        ],
        unique_together=[("side", "ref")],
    )
    rows = 6 if ref.choices else 300
    frame = generate(spec, rows, seed=SEED)
    assert frame.select("side", "ref").is_unique().all()
    validate(spec, frame)


def test_a_branch_with_no_table_needs_a_column_with_enough_values(sides):
    spec = _known_by_side(ColSpec(pl.Int64, bounds=(0, 999), nullable=False))
    given = {"Left": sides["Left"]}
    assert generate(spec, 1_000, seed=SEED, references=given).height == 1_000
    narrow = TableSpec(
        "Narrow",
        {"side": Pair.side, "ref": ColSpec(pl.Int64, bounds=(0, 9))},
        foreign_keys=[
            PolymorphicKey("ref", on="side", targets={"left": None, "right": None})
        ],
        unique_together=[("side", "ref")],
    )
    with pytest.raises(GenerationError, match=r"'left' .*its 70 rows take distinct"):
        generate(narrow, 100, seed=SEED)


def test_a_wider_composite_key_beside_a_polymorphic_key_is_repaired(sides):
    """A group holding the key and its kind with another column: the repair
    rewrites the other column only, after the key is drawn."""

    class Wider(FrameSpec):
        side = Pair.side
        ref = Pair.ref
        note = Pair.note
        __unique_together__ = [("side", "ref", "note")]
        __foreign_keys__ = Pair.spec.polymorphic_keys

    frame = Wider.generate(2_000, seed=SEED, references=sides)
    Wider.validate(frame, references=sides)


def test_a_key_unique_with_its_kind_writes_its_kind():
    with pytest.raises(SpecError, match=r"unique together with 'kind'.*it is unique"):
        TableSpec(
            "T",
            {"kind": ColSpec(KINDS, unique=True), "item": ColSpec(pl.String)},
            foreign_keys=[PolymorphicKey("item", on="kind", targets=TARGETS)],
            unique_together=[("kind", "item")],
        )


def test_a_unique_key_cannot_keep_checks(tables):
    class Checked(Pinned):
        __checks__ = [Check(col("item_kind") != "link", name="no_links")]

    with pytest.raises(SpecError, match="shares its `on` column out exactly"):
        Checked.generate(100, seed=SEED, references=tables, checks=True)


def test_a_unique_keys_kind_is_its_own():
    """It writes `on`, so nothing else may: a rule, a derivation, another
    key; and an `on` declared unique cannot name many rows."""

    def declare(kind: ColSpec) -> None:
        TableSpec(
            "T",
            {"kind": kind, "item": ColSpec(pl.String, unique=True), "x": pl.String},
            foreign_keys=[PolymorphicKey("item", on="kind", targets=TARGETS)],
        )

    rule = ColRule(when=col("x") == "a", choices=["link"])
    with pytest.raises(SpecError, match="it carries rules"):
        declare(ColSpec(KINDS, choices=list(SHARES), rules=[rule]))
    with pytest.raises(SpecError, match="it is unique"):
        declare(ColSpec(KINDS, unique=True))
    # Not unique: it reads the kind, rules and all.
    TableSpec(
        "T",
        {
            "kind": ColSpec(KINDS, choices=list(SHARES), rules=[rule]),
            "item": ColSpec(pl.String),
            "x": pl.String,
        },
        foreign_keys=[PolymorphicKey("item", on="kind", targets=TARGETS)],
    )


def test_a_rule_on_the_kind_is_read_by_a_key_that_is_not_unique(tables):
    class Ruled(FrameSpec):
        source = ColSpec(pl.Enum(["scan", "upload"]))
        item_kind = ColSpec(
            KINDS,
            choices=SHARES,
            rules=[ColRule(when=col("source") == "scan", choices=["image"])],
        )
        item_id = ColSpec(pl.String, string_length=(7, 7))
        __foreign_keys__ = [PolymorphicKey("item_id", on="item_kind", targets=TARGETS)]

    frame = Ruled.generate(2_000, seed=SEED, references=tables)
    Ruled.validate(frame, references=tables)
    _held(frame, tables)


# ---------------------------------------------------------------------------
# On a hierarchy's child column
# ---------------------------------------------------------------------------


def test_a_tree_of_folders_holds_its_kinds_and_keys(tables):
    frame = Contents.generate(5_000, seed=SEED, references=tables)
    Contents.validate(frame, references=tables)
    _held(frame, tables)
    parents = frame["folder_id"].drop_nulls()
    assert parents.is_in(tables["Folder"]["folder_id"].implode()).all()
    # Every node with children is a folder.
    with_children = frame.filter(pl.col("item_id").is_in(parents.implode()))
    assert (with_children["item_kind"] == "folder").all()
    assert frame["item_id"].is_unique().all()


@pytest.mark.parametrize("batch_size", [1, 251, 5_000])
def test_a_trees_batches_are_the_frame(tables, batch_size):
    whole = Contents.generate(3_000, seed=SEED, references=tables)
    batches = Contents.generate_batches(
        3_000, batch_size=batch_size, seed=SEED, references=tables
    )
    assert pl.concat(batches).equals(whole)


def _contents(*keys) -> TableSpec:
    spec = Contents.spec
    return TableSpec(
        "Contents", dict(spec.columns), hierarchy=spec.hierarchy, foreign_keys=keys
    )


def test_without_a_parent_key_the_internal_branch_supplies_the_parents(tables):
    spec = _contents(*Contents.spec.polymorphic_keys)
    assert spec.foreign_keys == ()
    frame = polspec.generate(spec, 3_000, seed=SEED, references=tables)
    polspec.validate(spec, frame, references=tables)
    parents = frame["folder_id"].drop_nulls()
    assert parents.is_in(tables["Folder"]["folder_id"].implode()).all()
    batches = polspec.generate_batches(
        spec, 3_000, batch_size=400, seed=SEED, references=tables
    )
    assert pl.concat(batches).equals(frame)


def test_a_kind_not_modelled_draws_from_the_column(tables):
    key = PolymorphicKey(
        "item_id",
        on="item_kind",
        targets={
            "document": ("Document", "doc_id"),
            "image": None,
            "folder": ("Folder", "folder_id"),
        },
    )
    spec = _contents(Contents.spec.foreign_keys[0], key)
    frame = polspec.generate(spec, 3_000, seed=SEED, references=tables)
    polspec.validate(spec, frame, references=tables)
    images = frame.filter(pl.col("item_kind") == "image")["item_id"]
    assert not images.is_in(tables["Image"]["image_id"].implode()).any()


def test_a_tree_needs_enough_of_each_kind(tables):
    small = {**tables, "Document": Document.generate(3_000, seed=2)}
    with pytest.raises(GenerationError, match="of kind 'document' without children"):
        Contents.generate(5_000, seed=SEED, references=small)


def test_a_tree_refuses_damage(tables):
    with pytest.raises(GenerationError, match="Generate without the damage"):
        Contents.generate(2_000, seed=SEED, references=tables, cycles=1)


def test_a_tree_refuses_tables_sharing_keys():
    class Twin(FrameSpec):
        doc_id = ColSpec(pl.String, unique=True, pattern=r"F[0-9]{6}")

    given = {
        "Folder": Folder.generate(2_000, seed=1),
        "Document": Twin.generate(2_000, seed=1),
        "Image": Image.generate(2_000, seed=3),
    }
    with pytest.raises(GenerationError, match="appear in more than one"):
        Contents.generate(1_000, seed=SEED, references=given)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"on": "other"}, "must take its branch from the hierarchy's kind"),
        (
            {"targets": {"folder": ("Image", "image_id")}},
            "point them at the same column",
        ),
    ],
)
def test_a_tree_key_that_cannot_supply_is_refused(change, message):
    columns = {
        **Contents.spec.columns,
        "other": ColSpec(pl.Enum(["document", "image", "folder"])),
    }
    targets = {
        "document": ("Document", "doc_id"),
        "image": ("Image", "image_id"),
        "folder": ("Folder", "folder_id"),
        **change.get("targets", {}),
    }
    with pytest.raises(SpecError, match=message):
        TableSpec(
            "C",
            columns,
            hierarchy=Contents.spec.hierarchy,
            foreign_keys=[
                Contents.spec.foreign_keys[0],
                PolymorphicKey(
                    "item_id", on=change.get("on", "item_kind"), targets=targets
                ),
            ],
        )
