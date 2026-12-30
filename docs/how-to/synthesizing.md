# Fake data from real data

`polspec.synthesize` turns a real dataset into a fake one that looks like
it: the same schema, the same shape of values in each column, the same
category mix and null rates — and none of its rows. It is for the data you
cannot share, cannot copy into a test environment, or cannot keep: hand
over a stand-in instead.

```python
import math

import polars as pl
import polspec
from polspec import ColSpec, FrameSpec


class Orders(FrameSpec):
    order_id = ColSpec(pl.Int64, bounds=(1, 1_000_000), unique=True)
    status   = ColSpec(pl.Enum(["NEW", "PAID", "SHIPPED"]))
    total    = ColSpec(pl.Float64, bounds=(0.0, 5_000.0))

orders = Orders.generate(500, seed=2)

# Stand-in for a real table: a key, a skewed amount, a weighted status,
# and a column of names nobody should see outside production.
real = orders.with_columns(
    amount=pl.Series([round(math.exp(3 + (i % 97) / 40), 2) for i in range(500)]),
    name=pl.Series([f"customer {i % 30}" for i in range(500)]),
)

fake = polspec.synthesize(real, seed=1, replace=["name"])

assert fake.schema == real.schema
assert fake.height == real.height
assert fake["order_id"].is_unique().all()        # a key stays a key
assert not set(fake["name"]) & set(real["name"])  # no real name carried over
```

The source can be a `DataFrame`, a `LazyFrame` — anything Polars can
`scan_*`, a file, a glob, cloud storage — or the path of a data file:

<!-- docs: skip -->
```python
fake = polspec.synthesize("customers.parquet", 1_000_000, seed=1)
fake = polspec.synthesize(pl.scan_parquet("s3://bucket/customers/*.parquet"), seed=1)
```

`n` defaults to as many rows as the source has; ask for more or fewer.

## The spec in between

`synthesize` is two steps: `polspec.profile` describes the source as a
`TableSpec`, and `generate` makes data from it. Take them one at a time when
the description is worth looking at, editing or keeping — a reviewed spec
is a safer thing to share than a function call over real data.
[Infer a spec from data](profiling.md) covers `profile` on its own:

```python
spec = polspec.profile(real, replace=["name"])

assert spec["amount"].distribution == "lognormal"   # the shape was fitted
assert spec["order_id"].unique                      # every value distinct: a key

FrameSpec.from_spec(spec).to_yaml("orders_profile.yaml")
fake = polspec.generate(spec, 10_000, seed=1)
```

## What carries over from the source

Everything a spec can say about a column, and nothing else:

| Carried over | Not carried over |
|:--|:--|
| dtypes, and the schema's column order | any row of the source |
| each column's null rate | any value of a column in `replace=` |
| numeric and temporal extremes | any relationship *between* columns |
| the distribution each numeric or temporal column follows | foreign keys between tables |
| a low-cardinality text column's **values** and how often each occurs | |
| string lengths | |
| which columns are keys | |

Two lines of that table decide what to put in `replace=`:

- **A text column with few distinct values keeps them.** A column of at
  most `max_unique_enum` (50) distinct values, each repeated twice on
  average, becomes an `Enum` of them, so a status column stays
  `NEW`/`PAID`/`SHIPPED` — and a column of thirty customer names, over a
  few hundred rows, stays those thirty names. Name every column whose values
  are sensitive in `replace=`: it is then generated from its lengths alone.
- **Extremes are real values.** The smallest and largest amount, the
  earliest and latest date, become the fake column's bounds. If those are
  sensitive, edit them out of the profiled spec before generating.

## How close the fake data is

Each column is described on its own, so each column on its own looks like
the source:

- **Shape.** A numeric or temporal column's values are fitted against every
  distribution polspec can draw — `normal`, `lognormal`, `gamma`,
  `exponential`, `beta`, `poisson` — by drawing from each and comparing the
  draws with the data. The closest wins if it beats drawing evenly between
  the extremes; otherwise the column stays even. A log-normal amount comes
  out log-normal, a bell-curved age bell-curved, and a count as counts.
  The fitted parameters keep 12 significant digits, so the spec reads
  cleanly and, in practice, profiles the same on every operating system.
- **Keys.** An integer or text column whose values are all distinct, over
  at least a hundred of them, is declared unique, and the fake one is
  distinct too. Asked for more rows than the key's range holds, the range
  widens upward to make room — and a nullable key's range has to hold its
  null rows as well, so it can widen by a little even at the source's size.
- **Categories and nulls.** Category frequencies and null rates are
  measured and reproduced.
- **Order.** When the rows come sorted by a column — a timestamp, an
  increasing ID — the spec declares it as `order_by`, and the fake rows come
  sorted the same way.

What columns do *together* is not kept: a fake `age` does not follow a fake
`status`, and a fake child row's key does not point at a fake parent. A
`__checks__` rule or a `ColRule` added to the profiled spec by hand puts a
relationship back where one matters.

A text column's *format* is recognised: a column of emails, UUIDs, IP or MAC
addresses, hostnames, or ISO country or currency codes is profiled as that
`format`, so the fake values have the format and none of the source's. It
takes at least twenty distinct values, every one of them in the format — or
99% of rows, with the rest a few repeated stand-ins such as `N/A`, which
become `extra_values` at their observed shares (not for a `replace`d column:
its stand-ins would be the source's values). A hostname has to hold a dot.
A country or currency column of a few repeated codes stays an `Enum` of
them, which keeps how often each occurs — the format would spread the fake
values over every code; it is named once the column holds more distinct
codes than `max_unique_enum`, or is `replace`d. `formats=False`, or
`--no-formats`, turns it off.

A code polspec has no format for — an order reference, a SKU, a postcode —
is profiled as the [`pattern`](formats.md#patterns) its values share, so
the fake codes have the real ones' shape. Each run of digits, capitals or
small letters becomes its class with the lengths seen, and a part every
value shares stays as written: `ORD-004211` and `ORD-918200` give
`^ORD-[0-9]{6}$`. It takes at least twenty distinct values, no format and
no `Enum`, and every value in one of at most three shapes, each an
alternative; a run of other characters longer than eight is prose, which
stays text of its lengths. A column of distinct values, which may be a key,
gets its pattern only when the pattern holds ten times as many values, so a
larger fake set has room. Not for a `replace`d column, whose shared parts
would be the source's text, nor for numbers, dates or booleans written as
text, which [`parse_text`](profiling.md#data-read-as-text) reads as their type.
`patterns=False`, or `--no-patterns`, turns it off.

A float column's NaNs are carried over as a share: the profile records
`nan_probability`, and the fake column holds NaN on as many of its present
rows. Infinities are not: the column's range is its finite values', so
`profile()` and `synthesize()` warn, naming each column that held any and how
many, and the fake column holds none. See
[Known limitations](../explanation/limitations.md#a-floats-infinities-are-outside-its-profiled-bounds).

## Large sources

`sample=` profiles a random sample of that many rows instead of all of
them, and `seed` makes the sample — and the fake data — the same every
run:

<!-- docs: skip -->
```python
fake = polspec.synthesize("events.parquet", 5_000_000, sample=200_000, seed=1)
```

## Related tables

`synthesize` takes one table, so the keys between tables do not survive it:
a fake order's `customer_id` is a number in the right range, not a fake
customer's. `polspec.synthesize_all` takes a set of tables and keeps them:

```python
customers = pl.DataFrame({"id": range(1, 101), "tier": ["free", "paid"] * 50})
orders = pl.DataFrame(
    {"id": range(1, 401), "customer_id": [i % 37 + 1 for i in range(400)]}
)
real = {"Customers": customers, "Orders": orders}

fake = polspec.synthesize_all(real, scale=0.1, seed=1)
assert fake["Orders"]["customer_id"].is_in(fake["Customers"]["id"].implode()).all()
```

It profiles the set with `polspec.profile_all`, which returns the
[`Registry`](registry.md), with the keys it found, that the fake frames come
from. Each fake frame keeps its source's dtypes. *Added in 1.5.*

**Sizes.** Each fake table is its source's height by default. `n` is a count
for every table, or a mapping for some of them; `scale` multiplies every
height, so `scale=0.1` takes a tenth and keeps the ratios between the
tables. A larger set widens a parent's key range, and its children's with it,
so its keys can fall outside the bounds profiled from the source.
`return_registry=True` returns the registry the frames were generated from,
widened keys and all, which they validate against (*added in 1.7*):

```python
bigger, registry = polspec.synthesize_all(real, scale=3, seed=1, return_registry=True)
registry.validate_all(bigger)          # passes, bounds included
```

`synthesize` takes `return_spec=True` the same way, for the one spec its
frame came from.

**How keys are found.** A column becomes a key into another table's column,
or its own table's, when all of these hold:

- **The parent is unique:** an integer, text or date column with no nulls,
  every value distinct, over all the rows.
- **The child is contained:** a column of the same kind, with at least two
  distinct values, every one of them a parent's value.
- **Something besides chance says so:** the names link them, as
  `customer_id` or `customer` does to `Customers.id`, or `customer_id` to a
  `Customers.customer_id`; or the column is text, with at least 20
  distinct values. Within one table, only `parent_id` or `parent` points
  back at `id`.

A child with a value its parent lacks gets no key. A child that two parents
would both fit gets none either, and a warning says which. A key that would
close a cycle is dropped with a warning. The child column takes its parent's
claims, its bounds and pattern, so the registry generates frames that pass.

**Declaring keys.** `keys=` declares them instead, as a mapping from each
child table to its keys. They are checked against the data, and found ones
are not looked for. `keys=False` finds none:

```python
orders = orders.rename({"customer_id": "buyer"})  # a name no rule links
keys = {"Orders": [ForeignKey("buyer", references="Customers", ref_columns="id")]}
fake = polspec.synthesize_all(
    {"Customers": customers, "Orders": orders}, keys=keys, seed=1
)
assert fake["Orders"]["buyer"].is_in(fake["Customers"]["id"].implode()).all()
```

`profile_all` takes the same `keys=`, for the registry alone.

**What a key keeps.** Every child value is a parent's. A key polspec finds also
keeps how unevenly parents share their children (*since 2.5*): where a few
customers place most of the orders, a few fake customers do too. It is recorded as
the key's [`skew`](constraints.md#a-few-parents-with-most-of-the-rows). A key you
declare in `keys=` is used as you wrote it, so give it a `skew` if it needs one;
`weights=False` finds none. Nothing else between the tables is kept: which
customers those are, or how an order's total relates to its customer, is
generated afresh. See
[Known limitations](../explanation/limitations.md#synthesized-data-is-related-only-by-its-keys).

## From the command line

```bash
polspec synthesize customers.parquet -o fake_customers.parquet \
    -n 1000000 --seed 1 --replace name email --spec fake_customers.yaml
```

`--spec` writes the profiled spec beside the data, so the fake data can be
reproduced — `polspec generate fake_customers.yaml -n 1000000 --seed 1`
— and the spec reviewed. `polspec schema infer` profiles the same way, and
`--describe` leaves out the frequencies, shapes, keys and order a stand-in
needs; see [Command line](cli.md).

Several sources make a related set, written into a directory, one fake file
per source:

```bash
polspec synthesize customers.csv orders.csv -o fake/ --scale 0.1 --seed 1
polspec synthesize customers.csv orders.csv -o fake/ --format parquet \
    --foreign-key Orders.buyer=Customers.id --spec fake/shop.yaml
```

Each spec is named after its file. `--foreign-key` declares a key,
`--no-foreign-keys` finds none, and `--spec` writes the registry. The
[tutorial on data you already have](../tutorial/existing-data.md) walks
through it, from profiling to tests.
