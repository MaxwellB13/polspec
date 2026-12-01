# Hierarchies and link tables

A link table is an edge list: one column holds a reference, the other holds
the reference it points at, and both draw on the same set of values. A child
pointing at its parent, and that parent pointing at its own parent, are the
same row shape — which is why one table holds both.

`Hierarchy` declares that shape, so `generate()` produces a real tree and
`validate()` can say when data is not one.

## Declaring one

```python
import polars as pl
from polspec import ColSpec, FrameSpec, Hierarchy

class Links(FrameSpec):
    PARENT_REF = ColSpec(pl.String)
    CHILD_REF = ColSpec(pl.String)
    __hierarchy__ = Hierarchy(
        child="CHILD_REF",
        parent="PARENT_REF",
        max_depth=5,
    )

df = Links.generate(1_000_000, seed=7)
```

`child` is the column doing the pointing and `parent` the column being
pointed at. A row is an edge, so `n` is the number of rows. Ultimate parents
have nothing to point at and so have no row of their own.

What that gives you:

- **One parent per reference.** Every value in `CHILD_REF` appears exactly
  once, so walking upward from any row reaches exactly one ultimate parent.
- **A known depth.** No chain is longer than `max_depth` hops, and at least one
  chain is exactly that long — so a test of "resolve to the ultimate parent"
  always exercises the boundary rather than whatever the draw happened to give.
- **No cycles**, unless you ask for them.

`branching` controls the shape — the mean number of children a reference has,
and so how many ultimate parents `n` rows imply. `roots` is the same dial from
the other end: give an exact number of ultimate parents instead, and the
branching follows. They are mutually exclusive, and the default is
`branching=3.0`.

```python
Hierarchy(child="CHILD_REF", parent="PARENT_REF", max_depth=5, roots=40)
```

## A link table over other tables

`Links` above draws its references from its own columns. Most real link
tables are edges between the rows of other tables: a file store whose
`Contents` table puts documents, images and other folders inside folders.

```python
from polspec import PolymorphicKey


class Folder(FrameSpec):
    folder_id = ColSpec(pl.String, unique=True, pattern=r"F[0-9]{7}")


class Document(FrameSpec):
    doc_id = ColSpec(pl.String, unique=True, pattern=r"D[0-9]{7}")


class Image(FrameSpec):
    image_id = ColSpec(pl.String, unique=True, pattern=r"I[0-9]{7}")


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
        levels=[0.90, 0.07, 0.02, 0.01],
        kind="item_kind",
        internal="folder",
    )
    __foreign_keys__ = [
        ForeignKey("folder_id", references=Folder),
        PolymorphicKey("item_id", on="item_kind", targets={
            "document": (Document, "doc_id"),
            "image": (Image, "image_id"),
            "folder": (Folder, "folder_id"),
        }),
    ]


tables = {
    Folder: Folder.generate(5_000, seed=1),
    Document: Document.generate(10_000, seed=2),
    Image: Image.generate(3_000, seed=3),
}
contents = Contents.generate(10_000, seed=4, references=tables)
Contents.validate(contents, references=tables)
```

Each part of that declaration is optional, and each says one thing about
the data. They are described below. *All since 2.3.*

### Levels

`levels=` gives each depth's share of the rows, one number per level, summing
to 1. Here 90% of the items sit straight inside a top-level folder and 1% are
four folders deep. Every level holds at least one row, so a chain of exactly
`max_depth` hops still exists. Without `levels`, the level sizes come from
`branching`. With it, `branching` decides only how many nodes on each level
have children: the next level's rows divided by `branching`, rounded up.

### Which nodes have children, and their kind

`kind=` names a column the hierarchy writes along with the links, and
`internal=` is the value it gives every node with children of its own. Every
`item_id` that appears as a `folder_id` is a folder:

```python
parents = contents["folder_id"].implode()
nested = contents.filter(pl.col("item_id").is_in(parents))
assert (nested["item_kind"] == "folder").all()
```

The other nodes take the column's values in exact shares of its weights, so
the counts are known before any row is drawn. A node without children can be
a folder too: an empty one. Validation reports a node with children of
another kind as `hierarchy_kind`.

Declaring `levels`, `kind` or a key on either link column switches on a
layout where which nodes have children depends on their position alone:
every node with children has at least one, and no other node has any. A
hierarchy that declares none of the three generates exactly what it did in
2.2.

### Keys supply the references

A `ForeignKey` on the parent column draws the roots and every node with
children from the key's table, without replacement. Every `folder_id` above
is a `Folder` key, and so is every folder in `item_id`. A key on the child
column draws the nodes without children:

- **A `ForeignKey`** on `item_id` draws every reference from its table.
- **A `PolymorphicKey`**, keyed by the hierarchy's `kind`, draws each kind's
  nodes without children from the table that kind names. Its `internal`
  branch must name the parent key's table. With no parent key, that branch
  supplies the roots and the nodes with children too.

Both keys hold by construction, and validation checks them as it checks any
key. A table with too few keys is refused, with the count needed:

<!-- docs: raises -->
```python
Contents.generate(10_000, seed=4, references={**tables, Image: tables[Image].head(500)})
# GenerationError: PolymorphicKey 'pk_item_id__item_kind' (item_kind='image')
# supplies the hierarchy's 1,740 nodes of kind 'image' without children, ...
```

A [`Registry`](registry.md) generates `Folder`, `Document` and `Image` before
`Contents` and passes each one in. The tables named under one child column
must hold different keys, since `item_id` is unique. Above, the patterns'
prefixes keep them apart. Tables whose keys overlap are refused, with how
many they share.

With a key on the parent column alone, the nodes without children come from
the child column's own declaration, as they do with no key at all. Declare
it so it cannot meet the parent table's keys, for example with another
pattern or range, or key the child column too. Otherwise a node without
children can repeat a folder's key, and the child column's uniqueness fails
validation.

Without `references=`, or without a key's table in it, the column is drawn
from its own declaration, and validation needs the table to check the key.
This is what a plain foreign key does too.

## Generating data that is deliberately broken

Code that walks a hierarchy has to cope with data that is not one. A loop in
the parent chain is the case that matters, because a resolver written without
a visited set does not fail on it: it runs forever.

```python
Links.generate(1_000_000, seed=7, cycles=10)
Links.generate(1_000_000, seed=7, self_references=5)
```

`cycles=n` closes that many chains into loops, each a few hops long and none
overlapping another. `self_references=n` points that many rows straight at
themselves, which is the degenerate loop your resolver most likely tests for
and the one a `child == parent` guard already catches.

Both are exact counts, and the streaming verbs take them too —
`generate_batches()`, `scan()` and every `sink_*` — each batch holding the
breakage the whole frame holds there, so a broken frame too large to hold
goes straight to a file:

<!-- docs: skip -->
```python
Links.sink_parquet("broken.parquet", 50_000_000, seed=7, cycles=10)
```

*On the streaming verbs since 2.1.*

Neither is declared on the spec, because the spec still says the data *should*
be an acyclic forest. That is what makes them useful: `validate()` reports what
was injected, so a test can assert its own resolver and polspec agree.

```python
broken = Links.generate(10_000, seed=7, cycles=3)
report = Links.inspect(broken)

report.passed                                     # False
[f.code for f in report.findings]                 # ['hierarchy_cycle']
report.rows(report.findings[0]).collect().height  # the rows that never terminate
```

## What validation checks

Three findings, on top of everything a column declares for itself:

| code | meaning |
|:--|:--|
| `hierarchy_multi_parent` | a reference appears as a child in more than one row, so it has no single ultimate parent |
| `hierarchy_cycle` | a row's chain of parents never reaches an ultimate parent |
| `hierarchy_depth` | a chain is longer than the declared `max_depth`, without being a loop |
| `hierarchy_kind` | a child with children of its own is not of the `internal` kind (*since 2.3*) |

A row inside a loop is reported as a cycle rather than as a depth violation:
it is both, and the loop is the useful half. `hierarchy_cycle` counts every
row that never terminates, which includes rows hanging *below* a loop — they
do not reach an ultimate parent either.

Both checks are bounded. Depth costs `max_depth` steps; cycle detection walks
by pointer doubling, so it covers a chain of a million rows in about twenty.
Validating cyclic data terminates — which matters, because the whole point of
generating it was to have something that breaks a naive walk.

## Resolving the ultimate parent

The reason to generate this data is to test code that collapses it. The same
bounded walk works in Polars:

```python
links = Links.generate(50_000, seed=7)
resolved = links.select(
    node=pl.col("CHILD_REF"), root=pl.col("PARENT_REF")
)
lookup = links.select(
    pl.col("CHILD_REF").alias("root"), pl.col("PARENT_REF").alias("next")
)
for _ in range(5):  # max_depth
    resolved = (
        resolved.join(lookup, on="root", how="left")
        .with_columns(root=pl.coalesce("next", "root"))
        .drop("next")
    )
```

After `max_depth` rounds every `root` is an ultimate parent, because the spec
promised no chain is longer than that. Run the same loop over a frame from
`cycles=10` and it silently returns a value that is not a root — which is
exactly the bug worth having a fixture for.

## Streaming, and the layout

A hierarchy's forest is laid out from each row's position and the seed, so
`scan()`, `generate_batches()` and the `sink_*` functions stream one, and
every batch is the rows `generate()` makes there:

<!-- docs: skip -->
```python
Links.sink_parquet("links.parquet", 50_000_000, seed=1)
for batch in Links.generate_batches(10_000_000, batch_size=500_000, seed=1):
    process(batch)
```

`layout="whole"` builds the forest over the whole frame at once instead, as
2.0 did. It draws the same shape and generates exactly 2.0's frame for a
seed, and the streaming verbs refuse it. Declare it only to keep a frame
2.0 made:

<!-- docs: skip -->
```python
__hierarchy__ = Hierarchy(child="CHILD_REF", parent="PARENT_REF", max_depth=5,
                          layout="whole")
```

`roots=` is exact under the default layout: every root has a child, so a
frame needs at least `roots + max_depth - 1` rows, and fewer is refused.
Under `layout="whole"` each first-level reference picks its root with
replacement, so a root none picked is not in the data. *Since 2.1, which
made the windowed layout the default and changed a hierarchy's seeded
output once; 2.0 refused to stream one.*

## What it will not do

- **Keep checks.** Generation keeping a spec's checks drops the rows that
  fail, and a kept row's parent may be one that was dropped, so a hierarchy's
  checks are generated unkept, with a warning.
- **The pass owns its columns.** A `null_probability`, `distribution` or
  `weights` on either link column is not what you get: the references have to
  come from one pool for the two columns to join at all. A kind column takes
  its weights, but in exact shares, and it takes no rule, pin or key of its
  own.
- **Break a keyed hierarchy.** `cycles=` and `self_references=` beside a key
  on the parent column alone, or beside a `PolymorphicKey`, are refused: a
  re-pointed parent could be a node its table does not hold. A `ForeignKey`
  on the child column draws every node from one table, so with one there
  the data can be broken and both keys still hold.
- **`layout="whole"` with the 2.3 options.** `levels`, `kind` and the keys
  need the positional layout.
- **One parent, not many.** A reference with two parents is a finding, not a
  supported shape.
