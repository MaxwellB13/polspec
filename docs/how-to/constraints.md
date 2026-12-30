# Constraints

Beyond the shape of a single value, a spec can assert relationships between
values, rows and tables. Most are kept by generation as well as checked by
validation; a few are only checked:

| | Generated | Validated |
|:--|:--:|:--:|
| `ColRule` | yes | yes |
| `ForeignKey` | yes, when given parent data | yes |
| `unique=True`, `__unique_together__` | yes | yes |
| `__order_by__`, `__order__` | yes | yes |
| `__hierarchy__` — see [Hierarchies](hierarchies.md) | yes | yes |
| `__rows__` | no: `generate()` makes the rows asked for | yes |
| `ColSpec.validators`, `__checks__` | yes, by keeping the rows that pass | yes |

Validators and checks wrap arbitrary expressions, and nothing can draw
data that satisfies an arbitrary predicate. So generation keeps the rows
that pass them, and reads on for more; `checks=False` leaves them to
validation — see [Keeping checks](generating.md#keeping-checks).

## Writing conditions — `col()`

Rules, validators and checks all take a condition. Write it with `col()`,
which builds a small predicate tree rather than a Polars expression:

```python
import polars as pl
from polspec import ColSpec, FrameSpec, col

col("total") >= col("subtotal")
col("email").str.contains("@")
col("status").is_in(["NEW", "PAID"]) & (col("qty") > 0)
col("shipped").is_null() | (col("shipped") >= col("placed"))
```

Supported: comparisons (`== != < <= > >=`), arithmetic (`+ - * /`),
`&`, `|`, `~`, `is_in`, `is_null`, `is_not_null`, `is_between`, and the
string operations `str.contains` (a literal substring), `str.starts_with`,
`str.ends_with`, `str.matches` (a regular expression) and `str.len_chars`.
Scalars, dates and datetimes are fine as operands.

A predicate evaluates exactly as the Polars expression it stands for, and
unlike one it can be written to a spec file and read back, so rules, checks
and validators written this way survive `to_yaml` and `to_python`. A raw
`pl.Expr` is still accepted everywhere a predicate is, for anything the
predicate language cannot say; it just cannot be persisted.

Comparison operators build predicates, as they do on `pl.Expr`, so a
predicate has no truth value. Compare two structurally with `Pred.equals`.

## Conditional values — `ColRule`

A rule says what a column holds on the rows where its condition matches: one of
some [`choices`](#conditional-values-colrule), a value within
[`bounds`](#conditional-ranges-and-presence), or simply
[a value](#conditional-ranges-and-presence).

```python
from polspec import ColRule, col

class Shipments(FrameSpec):
    region = ColSpec(pl.Enum(["UK", "US", "EU"]))
    carrier = ColSpec(
        pl.Enum(["RoyalMail", "UPS", "DHL"]),
        rules=[
            ColRule(when=col("region") == "UK", choices=["RoyalMail"]),
            ColRule(when=col("region").is_in(["US", "EU"]), choices=["UPS", "DHL"]),
        ],
    )
```

Multiple rules on one column are tried in declaration order, first match wins,
like a SQL `CASE`. `choices` may be weighted exactly as on a `ColSpec`:

```python
ColRule(when=col("region") == "US", choices={"UPS": 3.0, "DHL": 1.0})
```

`when` is a predicate built with [`col()`](#writing-conditions-col), not an
arbitrary Polars expression, so that every rule can round-trip through a spec
file. Conditions compose:

```python
ColRule(
    when=col("region").is_in(["US", "EU"]) & (col("weight_kg") > 10),
    choices=["DHL"],
)
```

!!! note "Rules see the frame as it stands"

    Every `when` is evaluated against the values the column actually holds
    when the rule runs, and the passes run in dependency order: a rule keyed
    on a column that another rule or a foreign key rewrites reads the
    rewritten values — the same ones `validate()` will check the rule
    against. So rules chain:

    ```python
    class Orders(FrameSpec):
        region  = ColSpec(pl.Enum(["UK", "US"]))
        carrier = ColSpec(
            pl.Enum(["RoyalMail", "UPS"]),
            rules=[ColRule(when=col("region") == "UK", choices=["RoyalMail"])],
        )
        tracked = ColSpec(  # keyed on a column that carries rules of its own
            pl.Enum(["yes", "no"]),
            rules=[ColRule(when=col("carrier") == "RoyalMail", choices=["yes"])],
        )
    ```

    Two columns whose rules each read what the other writes have no such
    order, and are refused at declaration with `SpecError`.

A rule leaves a null that was already drawn alone, so a nullable column keeps
its `null_probability` on matching rows too. To *make* a column null where a
condition holds, choose `None`:

```python
import datetime as dt

class Tickets(FrameSpec):
    state = ColSpec(pl.Enum(["open", "closed"]))
    closed_on = ColSpec(
        pl.Date,
        bounds=(dt.date(2026, 1, 1), dt.date(2026, 12, 31)),
        nullable=True,
        null_probability=0,  # a closed ticket always has its date
        rules=[ColRule(when=col("state") == "open", choices=[None])],
    )
```

Every open ticket is generated with no closing date, and `validate()` reports
one that has a date. The column must be `nullable`. The rule is one-way: a
closed ticket with no date still validates, since the column allows nulls. The
next section closes that gap.

### Conditional ranges and presence

*Since 2.5.* A rule can also give `bounds`, for a numeric or temporal column,
and say with `nullable=False` that a matching row always holds a value:

```python
class Payments(FrameSpec):
    kind = ColSpec(pl.Enum(["sale", "refund", "void"]))
    amount = ColSpec(
        pl.Int64,
        bounds=(-500, 500),
        nullable=True,
        rules=[
            ColRule(when=col("kind") == "refund", bounds=(None, -1), nullable=False),
            ColRule(when=col("kind") == "sale", bounds=(1, None), nullable=False),
            ColRule(when=col("kind") == "void", choices=[None]),
        ],
    )
```

A refund is between -500 and -1, a sale between 1 and 500, both always have an
amount, and a void never has one. `generate()` produces exactly that and
`validate()` reports anything else.

- **Bounds** are inclusive and lie within the column's own, which every row is
  still held to. An open end (`None`) is the column's. Values are drawn evenly
  between them, whatever the column's `distribution`.
- **`nullable=False` on its own** leaves a value that is there and draws one
  where there is none, as the column declares: its format, weights,
  distribution and all.
- **A rule gives `choices` or `bounds`**, not both. `nullable=False` goes with
  either.
- **On a foreign-key column**, a rule can say which rows have a key
  (`nullable=False`) and which have none (`choices=[None]`). One with `bounds`
  is refused, since the key's value is its parent's.

## Single-column predicates — `validators`

A validator is a Polars expression that each row must satisfy, referencing only
its own column:

```python
class Accounts(FrameSpec):
    email = ColSpec(pl.String, validators=[col("email").str.contains("@")])
```

A raw `pl.Expr` works too, for anything `col()` cannot say, but it cannot be
written to a spec file.

Wrap one in a `Check` to name it, describe it, or change null handling:

```python
from polspec import Check

ColSpec(
    pl.Float64,
    validators=[
        Check(
            col("score") <= 100,
            name="score_ceiling",
            description="Scores are a percentage",
        )
    ],
)
```

Referencing another column is rejected at declaration time — use `__checks__`
for that.

## Derived columns — `derive`

A column computed from others is declared by its expression, written with
[`col()`](#writing-conditions-col). Generation computes it, and validation
holds the column to it:

```python
class Lines(FrameSpec):
    qty      = ColSpec(pl.Int64, bounds=(1, 20))
    price    = ColSpec(pl.Float64, bounds=(0.5, 100))
    discount = ColSpec(pl.Float64, bounds=(0, 0.3), nullable=True)
    total    = ColSpec(pl.Float64, derive=col("qty") * col("price"))
    net      = ColSpec(pl.Float64, derive=col("total") * (1 - col("discount")), nullable=True)
    large    = ColSpec(pl.Boolean, derive=col("total") > 1_000)

lines = Lines.generate(1_000, seed=1)
Lines.validate(lines)
```

*Added in 1.4.*

- **Generation** computes a derived column after every column it reads:
  rules, foreign keys and [`fixed=`](generating.md#pinning-columns-fixed)
  pins included, and derived columns too, as `net` reads `total`. It casts
  the result to the column's dtype, and refuses a value the dtype cannot
  hold.
- **Validation** checks each value against the expression, as a `derived`
  finding. Integers, decimals, text and flags must be equal; a float may be
  off by a relative 1e-9, so a pipeline that multiplies in another order,
  or in SQL, still passes. A null is right exactly where the expression is
  null, and NaN where it is NaN. `derived=False` switches the check off.
- **The expression decides the values,** so a derived column declares no
  `bounds`, `choices`, `rules`, `distribution`, `format`, `pattern`,
  `string_length`, `unique` or `default`. It is `nullable` when an input is,
  as `net` is, since its value is null where theirs is.
- **Nothing else writes it:** `fixed=` cannot pin it, and it cannot be a
  foreign key's column, part of a composite key, or a hierarchy column. Two
  derived columns that read each other are refused.

A rule a generator can follow is a `ColRule` or a derived column; any
other is a check.

## Multi-column invariants — `__checks__`

```python
class Invoices(FrameSpec):
    subtotal = ColSpec(pl.Float64, bounds=(0.0, 1000.0))
    total    = ColSpec(pl.Float64, bounds=(0.0, 2000.0))

    __checks__ = [
        Check(col("total") >= col("subtotal"), name="total_covers_subtotal"),
    ]
```

By default a row whose check evaluates to null passes, matching SQL `CHECK`
semantics. `Check(..., ignore_nulls=False)` treats null as a failure.

Checks are inherited: a subclass collects its bases' checks as well as its own,
de-duplicated. Two *different* checks sharing a name is an error, since the name
is what an error message points at.

### A check as a function — `@check`

A check can be written as a function in the class body instead, named
after the function. *Added in 1.7.*

```python
from polspec import check


class Billed(FrameSpec):
    subtotal = ColSpec(pl.Float64, bounds=(0.0, 1000.0))
    total    = ColSpec(pl.Float64, bounds=(0.0, 2000.0))

    @check(description="tax never makes a total smaller")
    def total_covers_subtotal():
        return col("total") >= col("subtotal")


[c.name for c in Billed.spec.checks]   # ['total_covers_subtotal']
```

The function takes no arguments and returns the condition: a `col()`
predicate, which a spec file can hold, or a Polars expression. It is
called once, when the class is built, and its check joins
`__checks__` after any listed there. `@check` takes `name=`,
`description=` and `ignore_nulls=` as `Check` does; bare, the name is
the function's. The function does not stay on the class.

## Composite uniqueness — `__unique_together__`

A composite key declares that a *combination* of columns is distinct, even
where each column on its own repeats.

```python
class Assignments(FrameSpec):
    employee_id = ColSpec(pl.Int64, bounds=(1, 500))
    project_id  = ColSpec(pl.Int64, bounds=(1, 200))

    __unique_together__ = [["employee_id", "project_id"]]
```

`generate()` satisfies it one of two ways:

- **One permutation of the combinations,** when every member has a finite or
  bounded space — a boolean, `choices`, an `Enum`, a finite format, a bounded
  integer or date. Row `r` of the frame takes the `r`-th combination of a
  shuffle of them all, so the key is distinct across the whole frame and
  across every batch, scan and sink of it. Each member then takes every value
  of its space equally often: its `weights` and `distribution` are not kept.
- **Redrawing the repeats,** otherwise — a float or free-text member, one a
  foreign key fills, a `method="cartesian"` frame. Only the rows that repeat a
  combination an earlier row already used move, so every other row keeps the
  value it was generated with and whatever shaped it; but the key is distinct
  within each batch only.

Rows where any member is null are exempt either way, matching how the key is
validated. *One permutation since 2.0.*

A group whose columns cannot take enough distinct combinations between them is
refused, naming the group:

<!-- docs: raises -->
```python
class TooTight(FrameSpec):
    a = ColSpec(pl.Enum(["x", "y"]))
    b = ColSpec(pl.Enum(["p", "q"]))
    __unique_together__ = [["a", "b"]]

TooTight.generate(300, seed=1)
# GenerationError: Composite unique key ['a', 'b'] cannot be satisfied: the
# columns take 4 distinct combination(s) between them and 300 row(s) need one.
# Widen one of the columns, or generate fewer rows.
```

A member column may not also carry `rules`: a rule assigns values of its own,
which is how two rows come to share a combination, and the repair would
overwrite what the rule put there. Declare one or the other.

A foreign-keyed member is never resampled — that would break the key — so the
repair works with the other members. If *every* member is foreign-keyed there
is nothing it can move, and generation says so rather than returning data that
fails its own validation.

## Row order — `__order_by__`

An event log, a time series, a table a window function or `join_asof` reads
— each comes in an order. `__order_by__` declares it, as
`DataFrame.sort(by)` takes it: the first column is the major key.

```python
import datetime as dt


class Events(FrameSpec):
    __order_by__ = ["user_id", "ts"]   # each user's events, in time order
    user_id = ColSpec(pl.Int64, bounds=(1, 500))
    ts      = ColSpec(pl.Datetime("us"),
                      bounds=(dt.datetime(2024, 1, 1), dt.datetime(2024, 7, 1)))
    kind    = ColSpec(pl.Enum(["view", "click", "buy"]))

events = Events.generate(10_000, seed=1)
Events.validate(events)
```

One column, `["ts"]`, is one order across the frame; listing a key first, as
here, is an order within each key. `__descending__` turns a column high to
low — one bool for every column, or one per column:

```python
class Latest(FrameSpec):
    __order_by__ = ["user_id", "ts"]
    __descending__ = [False, True]     # each user's newest first
    user_id = ColSpec(pl.Int64, bounds=(1, 500))
    ts      = ColSpec(pl.Datetime("us"))
```

Nulls come last, either way.

`generate()` sorts whole rows, after everything else: each value keeps the
row it was generated in, so every rule, check, composite key, foreign key
and hierarchy the rows satisfy, they still satisfy. The sort is stable, so
the same seed gives the same frame. `validate()` reports each row that
belongs before the one above it, under the finding code `order`; skip it
with `order=False`, or `--skip order` on the command line.

A sorted order is a property of the whole frame, so the streaming verbs
refuse it, as they refuse a hierarchy declared `layout="whole"`. The
refusal says whether a [drawn order](#a-drawn-order-__order__) would
stream the spec, and if not, why:

<!-- docs: raises -->
```python
Events.scan(10_000)
# SpecError: Events declares order_by ['user_id', 'ts'], which scan cannot
# produce: the rows are sorted once the whole frame is generated, and each
# batch is generated on its own. order='drawn' would stream it, but cannot
# draw 'user_id' in order: rows that tie on it would have to be in order by
# ['ts'] too, and a drawn order holds only its first column; declare it
# unique with no nulls, so no two rows tie, or order by it alone. Use
# generate() for an ordered frame, and write it out yourself.
```

`profile()` declares an order it finds: the first column of single values,
with at least 20 distinct, whose rows come sorted one way or the other. An
order within each key is yours to declare.

### A drawn order — `__order__`

`__order__ = "drawn"` gives the rows their order another way: each row's
value of the first `order_by` column is drawn in order, from the row's
position, so any batch can be made on its own and arrives already in
order. `generate_batches()`, `scan()` and every `sink_*` then take the
spec, and each batch is the rows `generate()` makes there:

```python
class Stream(FrameSpec):
    __order_by__ = ["ts"]
    __order__ = "drawn"
    ts      = ColSpec(pl.Datetime("us"),
                      bounds=(dt.datetime(2024, 1, 1), dt.datetime(2024, 7, 1)))
    user_id = ColSpec(pl.Int64, bounds=(1, 500))

stream = pl.concat(Stream.generate_batches(100_000, batch_size=10_000, seed=1))
assert stream.equals(Stream.generate(100_000, seed=1))
assert stream["ts"].is_sorted()
```

The column holds a sample of its distribution, in order. Up to 65,536 rows
it is exactly what the default, `"sorted"`, gives it: the column's own
draw, sorted. Past that, row `i` of `n` reads the distribution at a
position in `[i/n, (i+1)/n)`, so its quantiles sit closer to the
distribution's than a sample's would. Every other column is drawn as it
would be with no order at all, row for row, and nulls come last. Past
65,536 rows the frame is not the sorted one, so switching `__order__`
changes what a seed produces, as changing any declaration does.

| First `order_by` column | Drawn in order |
|:--|:--|
| An integer, float, decimal, date, datetime, time or duration | yes |
| A boolean, `choices`, `Enum` or `Categorical` | yes, each value its weight's share of the rows |
| A `unique=True` number, date or time | yes, distinct and increasing, each row from its own slot of the range |
| A string or binary column without `choices`, a nested column, a float with `nan_probability`, or a unique column of any other kind | no |
| A column a rule, derivation, foreign key or hierarchy writes | no: its values are written after the columns are drawn |
| A member of `__unique_together__` | no: a composite key's members are drawn together |

With several `order_by` columns the first must be `unique=True` with no
nulls, since a drawn order holds only its first column and rows that tie
on it would need ordering by the next. Each refusal is a `SpecError` at
declaration, naming the reason.

Beside a drawn order, `method="cartesian"` is refused, and so is a pin of
the order column (`fixed=` pins every other). Checks are generated unkept,
with a warning, and `checks=True` refuses: keeping them reads rows past
`n`, and a drawn order is drawn over exactly `n`.

A `TableSpec` takes it as `order="drawn"`, and a spec file as `order:
drawn`. *Added in 2.2.*

### A sequence: `1, 2, …, n`

An auto-increment ID needs nothing new. A unique column holds each value of
its bounds once, so a unique column bounded `(1, n)` in a frame of `n` rows
holds every value from 1 to `n`. Ordered by it, that's the sequence:

```python
class Orders(FrameSpec):
    __order_by__ = ["order_id"]
    order_id = ColSpec(pl.Int64, unique=True, bounds=(1, 1_000))
    total    = ColSpec(pl.Float64, bounds=(0, 500))

orders = Orders.generate(1_000, seed=7)
assert orders["order_id"].to_list() == list(range(1, 1_001))
```

Fewer rows than the bounds hold give distinct IDs in order, with gaps. More
rows are refused, since the bounds don't hold enough values. Leave out
`__order_by__` for the same IDs in a shuffled order.

## Row count — `__rows__`

An empty file passes every claim about its rows, as there are none to break.
`__rows__` says how many a table may hold, either end open.

*Added in 1.1.*

```python
class Orders(FrameSpec):
    __rows__ = (1, None)   # must not be empty

    order_id = ColSpec(pl.Int64, unique=True)
```

Outside it, `validate()` reports a `row_count` finding, on a `LazyFrame` too.
It judges the whole frame, so `passing_rows()` refuses a report that holds one,
and refuses too when fewer rows pass than the table needs. `rows=False` and
`--skip rows` turn it off. A subclass inherits it; `__rows__ = None` clears it.
On a `TableSpec`, it is `rows=`, and `with_rows()` makes a copy.

`generate()` makes the rows it is asked for, whatever `__rows__` says. The count
describes the real table, and a small generated frame is usually what you want,
so validate one with `rows=False`. `profile()` declares no count, as the size of
one file is not a rule about the next.

## Referential integrity — `ForeignKey`

```python
from polspec import ForeignKey

class Customers(FrameSpec):
    id = ColSpec(pl.Int64, bounds=(1, 10_000))

class Orders(FrameSpec):
    customer_id = ColSpec(pl.Int64, bounds=(1, 10_000))

    __foreign_keys__ = [
        ForeignKey("customer_id", references=Customers, ref_columns="id"),
    ]
```

Rows where any key column is null are exempt — a null foreign key means "no
reference", not an invalid one.

### Generating consistent data

Pass the parent frame and the child's key values are sampled from it, so the
result is referentially consistent by construction:

```python
customers = Customers.generate(1_000, seed=1)
orders    = Orders.generate(10_000, seed=2, references={Customers: customers})

Orders.validate(orders, references={Customers: customers})
```

Without `references`, generation leaves the column freely generated — but
`validate()` then *raises*, because it has nothing to check against. Supply the
parent to both calls, or disable the check with
`validate(..., foreign_keys=False)`.

Composite keys are sampled as one joint pick per row, so multi-column keys stay
internally consistent.

### Every parent at least once

*Since 2.5.* Drawn at random, some parents get several rows and some none.
Where none is wrong, as an order with no lines is, say so:

```python
class Baskets(FrameSpec):
    id = ColSpec(pl.Int64, bounds=(1, 10_000), unique=True)

class Items(FrameSpec):
    basket_id = ColSpec(pl.Int64, bounds=(1, 10_000))
    qty       = ColSpec(pl.Int64, bounds=(1, 9))

    __foreign_keys__ = [
        ForeignKey(
            "basket_id", references=Baskets, ref_columns="id", every_parent=True
        ),
    ]

baskets = Baskets.generate(1_000, seed=1)
items = Items.generate(4_000, seed=2, references={Baskets: baskets})
items["basket_id"].n_unique()  # 1000
```

Each basket gets one item, and the other 3,000 are shared out at random.
Batches and scans hold the same rows. `validate()` reports baskets with no items
as one `childless_parent` finding, which names some of them. No row of `Items` is
at fault, so it is a finding about the whole frame, like a wrong row count.

- **Too few rows** is an error that says how many to ask for. A `nullable` key
  needs more, since its null rows have no parent. A `unique` one needs exactly
  one row per parent.
- **Nulls** are the key's to place, at exactly the declared rate. A nullable key
  column can't also have rules, nor can a key over several columns include
  a nullable one. `generate()` refuses both.
- **Checks** on the same table are left to validation, since taking out a row
  that fails one could leave a parent with none.
- **A key into the spec's own rows** can't have it: every row would need another
  pointing at it.

### A few parents with most of the rows

*Since 2.5.* Drawn evenly, every parent has about the same number of rows. Real
tables are rarely like that: a few customers place most of the orders. `skew`
says how uneven the shares are:

```python
class Purchases(FrameSpec):
    basket_id = ColSpec(pl.Int64, bounds=(1, 10_000))

    __foreign_keys__ = [
        ForeignKey("basket_id", references=Baskets, ref_columns="id", skew=1.0),
    ]

purchases = Purchases.generate(50_000, seed=2, references={Baskets: baskets})
```

The parent ranked *k* gets rows in proportion to `1 / k**skew`, a Zipf
distribution. Which parents rank first is random. Among 1,000 parents:

| `skew` | The busiest parent has | The busiest ten have |
|:--|--:|--:|
| `0` (default) | 0.1% | 1% |
| `0.5` | 1.6% | 8% |
| `1` | 13% | 39% |
| `1.5` | 39% | 78% |

`skew` says how the data is spread, not what is valid, so `validate()` ignores it,
and `drift()` reports data that has moved away from it (`skew_moved`).
[`profile_all` and `synthesize_all`](synthesizing.md#related-tables) find it in real
tables. With `every_parent=True`, each parent gets one row first and the skew
shares out the rest. Like `weights`, it can't be used on a `unique` column. Nor
can it on a key into the spec's own rows, where a
[`Hierarchy`](hierarchies.md) sets how many children each node has.

### Rules on a key column

The key fills its column after any rules on it have run. It leaves nulls alone, so
`ColRule(..., nullable=False)` and `choices=[None]` work: they say which rows have
a parent. A rule that chooses other values is overwritten, so `generate()` warns
that its rows may break the rule (*since 2.5*).

With several related specs, a [`Registry`](registry.md) does the walk:
`Registry(Customers, Orders, OrderLines).generate_all(1_000, seed=1)` generates
parents first and threads each into its children, and `validate_all` checks
the whole set.

### Self-references

```python
class Employees(FrameSpec):
    id         = ColSpec(pl.Int64, bounds=(1, 500))
    manager_id = ColSpec(pl.Int64, bounds=(1, 500), nullable=True)

    __foreign_keys__ = [
        ForeignKey("manager_id", references="self", ref_columns="id"),
    ]
```

`"self"` resolves to whichever spec the key ends up declared on, and needs no
`references` entry in either call.

!!! warning "The parent's domain has to fit inside the column's own"

    A foreign key overwrites its column with values from the parent, so the
    parent's `bounds` or `choices` have to be ones the column itself declares
    it can hold. Declaring `bounds=(1, 50)` on a column referencing keys in
    `100..200` would produce data that fails its own validation, so it is
    refused when you declare it:

    ```python
    class Orders(FrameSpec):
        customer_id = ColSpec(pl.Int64, bounds=(1, 50))
        __foreign_keys__ = [
            ForeignKey("customer_id", references=Customers, ref_columns="id")
        ]
    # SpecError: ... column 'customer_id' is declared bounds [1, 50], but the
    # key fills it with values from 'id' on 'Customers', where bounds
    # [1, 10000] do not fit inside [1, 50].
    ```

    A column that declares no `bounds` or `choices` accepts anything, so the
    check only fires on a genuine contradiction. Widen or drop the child's
    declaration, or narrow the parent's.

    The check needs both specs, so a key naming its target as a string is
    checked when a [`Registry`](registry.md) resolves it, not before.

### One of several tables — `PolymorphicKey`

Some columns hold a key into one of several tables, and another column of the
row says which. A comment is on a post or a photo:

```python
from polspec import PolymorphicKey


class Posts(FrameSpec):
    post_id = ColSpec(pl.Int64, bounds=(1, 99_999), unique=True)


class Photos(FrameSpec):
    photo_id = ColSpec(pl.Int64, bounds=(100_000, 199_999), unique=True)


class Comments(FrameSpec):
    subject_type = ColSpec(
        pl.String, choices={"post": 0.70, "photo": 0.25, "video": 0.05}
    )
    subject_id = ColSpec(pl.Int64)

    __foreign_keys__ = [
        PolymorphicKey("subject_id", on="subject_type", targets={
            "post": (Posts, "post_id"),
            "photo": (Photos, "photo_id"),
            "video": None,
        }),
    ]
```

`on` names the column that picks the table. It must have a finite set of
values (`choices`, an `Enum` or a `Boolean`), and every value needs an
entry. An entry is a target, `(Spec, "column")`, or `None` for a table not
modelled yet. A value without an entry is refused, as is an entry for a
value `on` never takes.

Validation checks each branch as a foreign key over its own rows, and reports
a missing key as a `foreign_key` finding whose `details` name the branch. A
`None` branch is not checked. A row whose key or `on` is null is exempt.

```python
posts = Posts.generate(1_000, seed=1)
photos = Photos.generate(400, seed=2)
social = {Posts: posts, Photos: photos}

comments = Comments.generate(5_000, seed=3, references=social)
Comments.validate(comments, references=social)

moved = comments.with_columns(
    subject_id=pl.when(pl.col("subject_type") == "photo")
    .then(pl.col("subject_id") + 500_000)
    .otherwise(pl.col("subject_id"))
)
finding = Comments.inspect(moved, references=social).findings[0]
finding.code, finding.details["value"]  # ('foreign_key', 'photo')
```

Generation draws each row's key from the table its `on` value names, with
replacement. Each branch draws with a seed of its own, so adding a branch
leaves every other branch's rows as they were. A `None` branch, or a table
`references=` does not give, keeps the column's own draw. A
[`Registry`](registry.md) generates every target before the spec that
points at it. *Since 2.3.*

#### When each key appears once

A unique key column makes the key write `on` itself, in exact shares of its
weights, and then gives each branch's rows distinct keys from its table:

```python
class Likes(FrameSpec):
    subject_type = ColSpec(pl.String, choices={"post": 0.7, "photo": 0.3})
    subject_id = ColSpec(pl.Int64, unique=True)

    __foreign_keys__ = [
        PolymorphicKey("subject_id", on="subject_type", targets={
            "post": (Posts, "post_id"),
            "photo": (Photos, "photo_id"),
        }),
    ]


likes = Likes.generate(1_000, seed=4, references=social)
likes["subject_type"].value_counts()  # 700 posts, 300 photos, exactly
```

A table too small for its branch's share is refused before any row is drawn:

<!-- docs: raises -->
```python
Likes.generate(1_500, seed=4, references=social)
# GenerationError: Likes needs 1,050 distinct Posts keys for
# subject_type='post', and Posts offers 1,000: ...
```

Each row's key comes from its own branch's table, so a unique column needs
the tables to hold different keys. If two tables share keys, generation
refuses and says how many they share. When a row is really identified by
its kind and key together, which is often the case when the tables number
their rows from 1, declare that pair unique instead. The key then draws each
branch's rows distinct and lets the tables overlap:

```python
class Pins(FrameSpec):
    subject_type = ColSpec(pl.String, choices={"post": 0.7, "photo": 0.3})
    subject_id = ColSpec(pl.Int64)

    __unique_together__ = [("subject_type", "subject_id")]
    __foreign_keys__ = [
        PolymorphicKey("subject_id", on="subject_type", targets={
            "post": (Posts, "post_id"),
            "photo": (Photos, "photo_id"),
        }),
    ]


Pins.generate(1_000, seed=5, references=social)
```

Either way the key writes `on`, so nothing else may write it: no rule, no
derivation, no other key, and `on` cannot itself be unique. Because the
shares are exact over the rows asked for, `checks=True` is refused beside
such a key.

Two things the key does not change:

- **Rows it does not key.** In a unique column, the rows of a `None` branch,
  or of a table not given, keep the column's own draw. That draw can collide
  with a table's keys. Declare the column so it cannot, for example with a
  pattern or range of its own. Where the kind and key are unique together
  instead, those rows take distinct values of the column's declaration, so
  the pair holds for every kind. *Since 2.4.*
- **The column's declaration.** A `pattern` or `string_length` on the key
  column applies to every row, keys from the tables included. Declare one
  that all the tables' keys match.

A key on a [hierarchy's](hierarchies.md#a-link-table-over-other-tables) child
column, keyed by the hierarchy's kind, supplies the hierarchy's references
instead: see there.
