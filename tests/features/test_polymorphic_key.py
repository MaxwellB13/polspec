"""`PolymorphicKey`: one column holding a key of one of several tables, the
table named by another column of the row (2.3).

An attachment points at a document or an image, and `item_kind` says which;
a link is not modelled yet, and is not checked. Each branch is held to its
table as a foreign key over its own rows.
"""

import polars as pl
import polspec
import pytest
import yaml
from polspec import (
    ColRule,
    ColSpec,
    ForeignKey,
    FrameSpec,
    Hierarchy,
    PolymorphicKey,
    Registry,
    RegistryError,
    SerializationError,
    SpecError,
    TableSpec,
    col,
)


class Document(FrameSpec):
    doc_id = ColSpec(pl.String, unique=True, pattern=r"D[0-9]{5}")


class Image(FrameSpec):
    image_id = ColSpec(pl.String, unique=True, pattern=r"I[0-9]{5}")


KINDS = pl.Enum(["document", "image", "link"])


class Attachment(FrameSpec):
    item_kind = ColSpec(KINDS, nullable=True)
    item_id = ColSpec(pl.String, nullable=True)
    __foreign_keys__ = [
        PolymorphicKey(
            "item_id",
            on="item_kind",
            targets={
                "document": (Document, "doc_id"),
                "image": (Image, "image_id"),
                "link": None,
            },
        )
    ]


@pytest.fixture(scope="module")
def parents() -> dict[str, pl.DataFrame]:
    return {
        "Document": Document.generate(50, seed=1),
        "Image": Image.generate(50, seed=2),
    }


def _attachments(rows: list[tuple[str | None, str | None]]) -> pl.DataFrame:
    kinds, ids = zip(*rows, strict=True)
    return pl.DataFrame(
        {"item_kind": pl.Series(kinds, dtype=KINDS), "item_id": list(ids)}
    )


def _good(parents) -> list[tuple[str | None, str | None]]:
    doc, image = parents["Document"]["doc_id"][0], parents["Image"]["image_id"][0]
    return [("document", doc), ("image", image), ("link", "https://example.org")]


def test_it_is_declared_beside_the_foreign_keys_and_held_apart():
    (key,) = Attachment.spec.polymorphic_keys
    assert Attachment.spec.foreign_keys == ()
    assert Attachment.spec.declared_keys == (key,)
    assert key.name == "pk_item_id__item_kind"
    assert set(key.branches) == {"document", "image"}
    assert key.targets["link"] is None


def test_rows_whose_key_their_table_holds_pass(parents):
    Attachment.validate(_attachments(_good(parents)), references=parents)


def test_each_branch_is_a_finding_of_its_own(parents):
    """A document id among the images is missing from `Image`, and a made-up
    id among the documents from `Document`: one finding each, naming its
    branch. A link is not checked."""
    doc = parents["Document"]["doc_id"][0]
    frame = _attachments(
        [*_good(parents), ("image", doc), ("document", "D00000x"), ("link", "x")]
    )
    report = Attachment.inspect(frame, references=parents)
    findings = {f.details["value"]: f for f in report.by_code("foreign_key")}
    assert set(findings) == {"document", "image"}
    image = findings["image"]
    assert image.count == 1
    assert image.columns == ("item_id", "item_kind")
    assert image.details["target"] == "Image"
    assert image.details["key"] == "pk_item_id__item_kind"
    assert "item_id -> Image.image_id (item_kind='image')" in image.message
    assert report.rows(image).collect()["item_id"].to_list() == [doc]


def test_a_null_key_or_branch_is_exempt(parents):
    frame = _attachments([*_good(parents), ("document", None), (None, "anything")])
    Attachment.validate(frame, references=parents)


def test_a_branch_without_its_parent_is_unresolved():
    report = Attachment.inspect(_attachments([("link", "x")]))
    unresolved = report.by_code("foreign_key_unresolved")
    assert {f.details["target"] for f in unresolved} == {"Document", "Image"}


def test_a_registry_orders_every_branchs_table_first(parents):
    registry = Registry(Attachment, Document, Image)
    assert registry.parents(Attachment) == ("Document", "Image")
    assert registry.order()[-1] == "Attachment"
    frames = {**parents, "Attachment": _attachments(_good(parents))}
    registry.validate_all(frames)


def test_a_registry_binds_and_checks_a_branch_named_by_a_string():
    loose = TableSpec(
        "Loose",
        {"kind": ColSpec(pl.Boolean), "ref": ColSpec(pl.String)},
        foreign_keys=[
            PolymorphicKey("ref", on="kind", targets={True: "Counter", False: None})
        ],
    )
    counter = TableSpec("Counter", {"ref": ColSpec(pl.Int64)})
    with pytest.raises(RegistryError, match="not dtype-compatible"):
        Registry(loose, counter).resolve()
    with pytest.raises(RegistryError, match="not in the registry"):
        Registry(loose).resolve()


def test_a_boolean_names_two_branches(parents):
    spec = TableSpec(
        "Flagged",
        {"is_image": ColSpec(pl.Boolean), "ref": ColSpec(pl.String)},
        foreign_keys=[
            PolymorphicKey(
                "ref",
                on="is_image",
                targets={True: (Image, "image_id"), False: (Document, "doc_id")},
            )
        ],
    )
    frame = pl.DataFrame(
        {"is_image": [True, False], "ref": [parents["Image"]["image_id"][0], "D0"]}
    )
    (finding,) = polspec.inspect(spec, frame, references=parents).findings
    assert finding.details["value"] is False


def _declare(**column_changes) -> type[FrameSpec]:
    columns = {
        "kind": ColSpec(KINDS),
        "item": ColSpec(pl.String),
        "plain": ColSpec(pl.String),
        **column_changes,
    }
    targets = column_changes.pop("__targets__", None) or {
        "document": (Document, "doc_id"),
        "image": (Image, "image_id"),
        "link": None,
    }
    return type(
        "Bad",
        (FrameSpec,),
        {
            "__columns__": columns,
            "__foreign_keys__": [PolymorphicKey("item", on="kind", targets=targets)],
        },
    )


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ({"kind": ColSpec(pl.String)}, "no finite set of values"),
        ({"kind": ColSpec(pl.Enum(["document", "image", "link", "x"]))}, "no entry"),
        ({"kind": ColSpec(pl.Enum(["document", "image"]))}, "never takes"),
        ({"item": ColSpec(pl.Int64)}, "not dtype-compatible"),
        (
            {"item": ColSpec(pl.String, choices=["a"]), "plain": ColSpec(pl.String)},
            "where",
        ),
        (
            {
                "item": ColSpec(
                    pl.String,
                    choices=["a"],
                    rules=[ColRule(when=col("plain") == "x", choices=["a"])],
                )
            },
            "carries rules",
        ),
        ({"item": ColSpec(pl.String, derive=col("plain"))}, "is derived"),
    ],
)
def test_a_key_that_cannot_hold_is_refused(columns, message):
    with pytest.raises(SpecError, match=message):
        _declare(**columns)


def test_a_column_another_key_or_the_hierarchy_writes_is_refused():
    columns = {"kind": ColSpec(KINDS), "item": ColSpec(pl.String), "up": pl.String}
    key = PolymorphicKey("item", on="kind", targets=dict.fromkeys(KINDS.categories))
    with pytest.raises(SpecError, match="a foreign key or the hierarchy writes it"):
        TableSpec(
            "T",
            columns,
            foreign_keys=[
                ForeignKey("item", references=Document, ref_columns="doc_id"),
                key,
            ],
        )
    with pytest.raises(
        SpecError, match="must take its branch from the hierarchy's kind"
    ):
        TableSpec(
            "T",
            columns,
            foreign_keys=[key],
            hierarchy=Hierarchy(child="item", parent="up"),
        )
    with pytest.raises(SpecError, match="a foreign key or the hierarchy writes it"):
        TableSpec(
            "T",
            columns,
            foreign_keys=[key],
            hierarchy=Hierarchy(child="up", parent="item"),
        )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"on": "item"}, "same column"),
        ({"targets": {}}, "must map each value"),
        ({"targets": {"document": "self"}}, "own rows"),
        ({"targets": {"document": (Document, "doc_id", "x")}}, "a target is"),
        ({"targets": {"document": 3}}, "references must be"),
    ],
)
def test_a_malformed_key_is_refused(arguments, message):
    given = {"on": "kind", "targets": {"document": None}, **arguments}
    with pytest.raises(SpecError, match=message):
        PolymorphicKey("item", **given)


def test_an_unknown_column_is_refused():
    with pytest.raises(SpecError, match="unknown column 'sort'"):
        TableSpec(
            "T",
            {"item": ColSpec(pl.String)},
            foreign_keys=[PolymorphicKey("item", on="sort", targets={"a": None})],
        )


def test_it_is_inherited_renamed_and_dropped():
    class Child(Attachment):
        note = ColSpec(pl.String)

    assert Child.spec.polymorphic_keys == Attachment.spec.polymorphic_keys
    renamed = Attachment.spec.rename({"item_id": "ref", "item_kind": "sort"})
    (key,) = renamed.polymorphic_keys
    assert (key.column, key.on, key.name) == ("ref", "sort", "pk_ref__sort")
    assert key.branches["image"].references == "Image"
    assert Attachment.spec.drop("item_kind").polymorphic_keys == ()
    assert Attachment.spec.select("item_id").polymorphic_keys == ()


def test_it_survives_a_file_and_python(tmp_path):
    path = tmp_path / "attachment.yaml"
    Attachment.to_yaml(path)
    assert FrameSpec.from_yaml(path).spec == Attachment.spec
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    (entry,) = data["foreign_keys"]
    assert entry["kind"] == "polymorphic"
    assert entry["targets"]["link"] is None
    namespace: dict = {}
    exec(Attachment.to_python(), namespace)
    assert namespace["Attachment"].spec == Attachment.spec


def test_a_hand_written_file_reads_a_bare_on():
    text = """
name: Attachment
columns:
  item_kind: {dtype: {Enum: [document, image, link]}, nullable: true}
  item_id: {dtype: String, nullable: true}
foreign_keys:
- kind: polymorphic
  column: item_id
  on: item_kind
  targets:
    document: {references: Document, ref_column: doc_id}
    image: {references: Image, ref_column: image_id}
    link: null
"""
    assert polspec.from_dict(yaml.safe_load(text)) == Attachment.spec


def test_a_file_naming_another_kind_of_key_is_refused():
    data = polspec.to_dict(Attachment.spec)
    data["foreign_keys"][0]["kind"] = "composite"
    with pytest.raises(SerializationError, match="'polymorphic'"):
        polspec.from_dict(data)


def test_diff_reports_each_branch():
    before = Attachment.spec
    added = TableSpec(
        "Attachment",
        dict(before.columns),
        foreign_keys=[
            PolymorphicKey(
                "item_id",
                on="item_kind",
                targets={
                    "document": (Document, "doc_id"),
                    "image": (Image, "image_id"),
                    "link": ("Link", "url"),
                },
            )
        ],
    )
    findings = polspec.diff(before, added).findings
    assert [(f.code, f.key) for f in findings] == [
        ("constraint_added", "foreign_key:pk_item_id__item_kind:link")
    ]
    removed = polspec.diff(added, before).findings
    assert [f.code for f in removed] == ["constraint_removed"]
    moved = TableSpec(
        "Attachment",
        dict(before.columns),
        foreign_keys=[
            PolymorphicKey(
                "item_id",
                on="item_kind",
                targets={
                    "document": (Document, "doc_id"),
                    "image": (Image, "image_id"),
                    "link": ("Bookmark", "url"),
                },
            )
        ],
    )
    codes = sorted(f.code for f in polspec.diff(added, moved).findings)
    assert codes == ["constraint_added", "constraint_removed"]


def test_markdown_and_mermaid_show_each_branch():
    markdown = Attachment.to_markdown()
    assert "### Polymorphic Keys" in markdown
    assert "`link` -> not checked" in markdown
    mermaid = Registry(Document, Image, Attachment).to_mermaid()
    assert 'Document ||--o{ Attachment : "item_id (item_kind=document)"' in mermaid
    assert 'Image ||--o{ Attachment : "item_id (item_kind=image)"' in mermaid
    assert "item_id FK" in mermaid
