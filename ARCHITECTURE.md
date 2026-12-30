# Architecture

polspec is a small Python package over a Rust extension. The Python side owns
the vocabulary — what a column can declare and what that means; the Rust side
owns only the inner loop that fills arrays with values.

For contributors, and for anyone curious how it works; start with
[CONTRIBUTING.md](CONTRIBUTING.md). The modules named here are internal:
they can change in any release, so code outside polspec should use only
[the public API](https://maxwellb13.github.io/polspec/reference/api/).

## Modules

| Module | Responsibility |
|:--|:--|
| `bound` | An inclusive `[min, max]`, either end optionally open |
| `checks` | `Check` -- a named boolean expression, with SQL-style null handling -- and `@check`, which declares one as a function on a `FrameSpec` class |
| `constants` | Default generation ranges |
| `dtypes` | What each dtype can actually hold |
| `distributions` | The distributions available, and each one's parameter aliases |
| `spec` | `ColSpec` — one column's declaration: its fields, the order it checks itself in, and the helpers the rest of the package reads a column through |
| `_colspec` | What a `ColSpec` checks about itself where it is declared, one module per concern: `basics` (names, dtype, tags, null and NaN rates, distribution, validators), `ranges` (bounds), `choices` (choices, weights, an `Enum`'s categories), `text` (format, extras, pattern), `nested` (lists, arrays, structs, maps), `defaults`; `common` holds what a declaration and its checks both read; `masks` the masks for a value outside its bounds, choices or lengths, or past what its dtype holds -- one definition, which validation builds its findings from and `claims_refused` holds a default or a pin to |
| `rules` | `ColRule` — conditional values, declared |
| `foreign_key` | `ForeignKey` — referential integrity, declared — and `PolymorphicKey`, a column keyed to one of several tables, named by another column of the row |
| `_ffi` | The only module that imports the Rust extension (lazily), building plans and re-raising its errors as `GenerationError` |
| `errors` | The `PolspecError` hierarchy |
| `_deprecation` | `deprecated`/`warn_deprecated` — the one way a name is deprecated: a `DeprecationWarning` naming its replacement and its removal release |
| `domain` | `Domain` — the values a column may hold, read by generation, validation, foreign keys and drift alike |
| `pass_order` | `Pass`/`order` — which rewrite of a generated frame runs first, from what each reads and writes; checked at declaration, followed at generation |
| `validation` | `inspect` and `validate` over a `TableSpec`: every claim becomes a `Constraint` that produces a `Finding`. The `constraints/` package holds them by kind: `_values` (one value's domain, bounds, length, format, pattern, recursing into a struct's fields and lifted over a list's elements), `_rules`, `_table` (composite keys, checks), `_relations` (foreign keys, hierarchy); `measuring.py` asks a frame all of them at once: a frame in memory is asked first, slice by slice, which claims are in doubt, and only those are counted and sampled; `report.py` holds `Finding` and `ValidationReport` |
| `tablespec` | `TableSpec` — a spec as an immutable value, and the structural operations that derive one from another |
| `_tablespec` | What a `TableSpec` checks about itself where it is declared, one module per concern, as `_colspec` does for a column: `basics` (row counts, sequences of parts), `columns` (seed names, rules, derived columns, validators, checks), `uniqueness` (composite keys), `keys` (foreign and polymorphic keys), `hierarchy`, `order` (`order_by`, and that the passes have an order). `validate_declaration` calls them in turn |
| `joining` | `TableSpec.join`'s spec: the columns `LazyFrame.join` gives two frames of these specs, each carrying its side's claims |
| `framespec` | `FrameSpec` — the metaclass that builds a `TableSpec` from a class body, and the facade forwarding every verb to it |
| `generation` | `generate`, `generate_batches`, `scan` and the file sinks, as functions over a `TableSpec`. `pipeline.py` holds the verbs: each checks its arguments, prepares one `Call` and reads rows from it; `window.py` is that `Call` -- the engine's columns, then the pins and the passes, for any stretch of the frame; `parents.py` the tables `references=` gave, each collected and each key's values read once a call, and what is refused of them; `pins.py` is `fixed=`; `order.py` draws a column in order; `engine.py` turns a spec into the `ColumnPlan`s the Rust extension takes and finishes the result -- gathering typed choices, casting temporal columns back, wrapping a `List` around the column its elements make and gathering a `Struct` from its fields'; `passes/` holds one pass per kind of cross-column claim (`rules`, `derived`, `foreign_keys`, `polymorphic`, `hierarchy`, `unique_together`); `seeds.py` keys every pass's seed by name, as the engine keys columns; `keeping.py` keeps a spec's checks under `checks=True`, reading on into the frame for the rows that pass; `scan.py` is the lazy source every sink writes out |
| `frames` | The frame plumbing every verb shares: accepting a `DataFrame` or `LazyFrame`, and resolving `references=` to parent frames |
| `_options` | One way to take options -- an options object, keywords, or neither -- shared by `validate`, `inspect` and `drift` |
| `expr` | `col()`: a small predicate language that evaluates like Polars and survives a trip through a file |
| `_frozen` | `FrozenDict` -- the read-only mapping every spec and report holds, which pickles where `MappingProxyType` does not |
| `_skew` | How unevenly a foreign key's parents share its rows: the skew behind their counts, from how often two rows have one parent -- shared by `drift` and `profile_all` |
| `_text` | Text that holds another type: the type a text column's values all parse as, and the parsed values -- shared by profiling and validating |
| `scalars` | The plain forms a spec file writes for the values YAML cannot hold -- a time, a duration -- shared by bounds, choices and predicate literals |
| `string_formats` | Named string formats -- what each looks like, said once for generation and validation -- and `formats()`, the public list of them |
| `hierarchy` | `Hierarchy` -- a self-referencing link table, declared |
| `compare` | `diff` and `drift`: what changed between two specs, or between a spec and data. `fields.py` holds one comparator per `ColSpec` field, `data.py` measures a frame in the declaration's terms |
| `asserting` | `assert_valid` and `check_pipeline`: `validate()` as an assertion whose message holds the findings and the first failing rows, and a pipeline test -- inputs generated together through a `Registry`, the call, the check -- in one call |
| `_pytest` | The pytest plugin, registered under `pytest11`: the `polspec_frames` fixture and `--polspec-seed`, each test's seed derived from the session's and its node id, and a failing test's report naming the seed. The only module that imports pytest |
| `_removed` | The names 2.0 renamed, each raising an error that names its replacement: `renamed_keywords` for a keyword, `removed` for a method |
| `_session` | The seed of the test the plugin is running now, which `assert_valid` names in a failure and `check_pipeline` generates from -- apart from both, so the plugin loads nothing heavy |
| `strategies` | `strategy`: frames a spec accepts as a Hypothesis strategy -- a drawn row count and seed through `generate()`, so valid by construction and shrinking to fewer rows; Hypothesis imported only when asked for |
| `sizing` | `estimated_size`: a frame's memory, read off the declaration |
| `reading` | `read`: a data file in a spec's terms -- the reader chosen by extension, a declared type the file could not hold (a date, decimal or duration as text; an array as a list) read as declared. The CLI reads through the same table |
| `catspec` | `CatSpec` — a shared registry of enums and categoricals, as a value, plus the metaclass that builds one from a class body (the same split as `tablespec`/`framespec`) |
| `registry` | `Registry` — a declared set of specs: resolving cross-spec keys, ordering parents before children, `generate_all`/`validate_all`, one file and one diagram for the set |
| `serialization` | Spec files: a field registry (`fields.py`) that YAML, generated Python and the `import datetime` decision all derive from; the dtype codec table (`dtypes.py`); the format version, and the refusal of every other (`versions.py`) |
| `profiler` | Inferring a spec from an existing DataFrame, a package by concern: `options` and `rounding` (what is recorded, how finely), `columns` (each column by its dtype's family), `formats`, `shapes` and `text` (what a text column holds), `order` (the rows' order) |
| `shape` | Fitting the distribution a numeric or temporal column follows: each candidate the engine draws is fitted by moments, drawn through `generate()` with the column's bounds, and scored by its Kolmogorov-Smirnov distance to the data |
| `synthesis` | `profile` and `synthesize`: a spec, and a fake frame, from a `DataFrame`, a `LazyFrame` or a data file |
| `related` | `profile_all` and `synthesize_all`: a set of related tables profiled into a `Registry`, the foreign keys between them found by containment and named by their columns, each key's column given its parent's claims; and a fake set generated from it, each key range widened with its children for the rows asked for |
| `render` | Rendering a spec, a registry, a category registry or a drift report as Markdown or Mermaid |
| `cli` | The `polspec` command, one module per verb: `_schema` (infer, new), `_data` (validate, generate), `_drift` (diff, drift), `_test`; `_files` (data files read and written), `_specs` (spec files loaded, Python written) and `_sources` (several sources, `--reference`, key flags) hold what they share |

`import polspec` loads the declarations and `FrameSpec`; every verb module
-- generation, validation, compare, serialization, the profiler, render --
loads on first use, through the package's `__getattr__`, and `FrameSpec`
imports each inside the method that uses it. A test holds a bare import to
that.

The dependency direction is one-way. The declarations -- `spec`, `rules`,
`checks`, `foreign_key`, `hierarchy`, `tablespec` -- import none of
`generation`, `validation`, `drift`, `serialization` or the Rust extension, so
a spec is data that every verb reads and none owns; generation and validation
import nothing of each other; and `render` is reachable from neither. An
import-linter contract in `pyproject.toml` holds all three.

## Generating

```mermaid
flowchart LR
    A["FrameSpec.generate(n, seed)"] --> B["generate_random<br/>or generate_cartesian"]
    B --> C["plan_column: one<br/>ColumnPlan per column"]
    C --> D["Rust: generate_dataframe<br/>columns in parallel"]
    D --> E["_finish: gather typed choices,<br/>cast temporal columns back"]
    E --> F["order the passes<br/>by reads and writes"]
    F --> G["each pass: rules, foreign keys,<br/>composite-key repair"]
    G --> H[DataFrame]
```

Each column becomes a `ColumnPlan` — kind, nullability, exact bounds, domain
size and weights, lengths, distribution — crossing into Rust once. Rust fills the
columns in parallel, and within a column in tasks of whole seed chunks; what a
seed draws is set out under *The seeding scheme* below.

For a fixed-width column a task is a unit of work, not a unit of storage. The
values buffer and the validity bitmap are each allocated once at the column's
full length, and a task fills its own disjoint slice of both — which is why a
seed chunk is a multiple of 8 rows, so the bitmap divides on a byte boundary
and no two threads touch the same byte. The column reaches Polars as a single
chunk, so nothing downstream — the gather behind a `choices` domain, the cast
behind a temporal dtype, a `sink_*` write — pays for a column split into
hundreds of pieces.

String columns are the exception: a row's width is not known until it is drawn,
and Polars backs them with view arrays, which merge by copying sixteen bytes of
view per row. That costs more than the split it would remove, so a string
column arrives as one array per task, of at most 65,536 rows.

### The seeding scheme

What a seed draws, stream by stream. Everything here is output: changing any
of it changes what a seed generates, which *Stability* allows only in a major
release. Written down so the next major knows what it is changing.

| Stream | Seeded from | Draws |
|:--|:--|:--|
| A column | `seed_for_column(frame seed, seed name)`: FNV-1a of the column's `seed_name`, or its name, mixed with the frame seed by a splitmix64 finaliser (`src/sample.rs`) | nothing itself; every stream below is keyed by it |
| A seed chunk's values | `seed_for_chunk(column seed, i)` for rows `[4096·i, 4096·(i+1))`, as a Xoshiro256++ | one value per row, null or not, in row order: a number from its `Uniform` or distribution; a boolean from a Bernoulli; a category index, uniform, or by weight from an alias table built in integer steps (one 64-bit draw: its product with the category count gives the bucket in the high word and the coin in the low; `src/alias.rs`); a plain string's length; a template's widths and choices; a pattern's walk |
| A seed chunk's characters | `seed_for_chunk(column seed ^ CHAR_STREAM, i)` | every character of the chunk's plain strings and template runs, in row order, as one run: 64-bit draws cut into lanes of the alphabet's width, a lane past the alphabet skipped (`src/chars.rs`) |
| A seed chunk's nulls | `seed_for_chunk(column seed ^ NULL_STREAM, i)` | one Bernoulli per row of a nullable column with a non-zero rate; for a unique column, instead, the chunk's null count from `Binomial(4096, p)` by inversion of a table, then each row null with the share of the rows left that the nulls left are (`src/unique.rs`) |
| A unique column | a four-round Feistel permutation `π` over the fewest bits that hold the space, keyed by `column seed ^ 0x5EED_0F5A_BE11_A5E5` (`src/permute.rs`) | the `k`-th non-null row holds the `π(k)`-th value of the column's space, `k` counted from the chunks' null counts; a plain string's space is ordered member by member across its lengths (`EvenLengths`), each length's members through a permutation of their own |
| An overlay | an engine column of its own, under a seed name no user column can carry: `<name>\0nan`, `<name>\0extra` | which present rows of a float column are NaN; which rows of a format take one of its extra values |
| Each pass | `pass_seed(frame seed, what it is for)` (`generation/seeds.py`) | rules, a hierarchy, foreign keys, the composite-key repair, cartesian coverage, a list's elements past the first window, a bounded `Categorical`'s pool |

Three properties follow, and `cargo test` holds each:

- **A seed gives one frame on any thread count.** Tasks are sized from the
  frame and the thread count (`task_rows`: whole seed chunks, one task a
  thread, at most 65,536 rows), and only scheduling depends on them.
- **A window is the frame's rows.** A call for rows `[offset, offset + n)`
  numbers its seed chunks from `offset / 4096`, so a batch draws the values
  the whole frame holds there, regenerating at most one partial chunk.
- **A column's values do not move with its null rate.** Values are drawn for
  every row and nulls from their own stream, so a row present at two rates
  holds the same value at both. A unique column is the exception: a null
  spends no value, so its values are numbered by the rows that hold one.

Rules and foreign keys are applied afterwards as vectorised passes over the
finished frame, not row by row. Each pass declares the columns it reads and
the ones it writes, and `pass_order.order` runs them so no pass reads a
column a later one rewrites: a rule keyed on a foreign-keyed column sees the
parent's values, and a self-referencing key drawing from a foreign-keyed
column draws from values that are actually there. That ordering is what makes
generated data satisfy the same claims validation checks it against — which
is why a spec whose passes cannot be ordered is refused at declaration rather
than generated and then failed by its own spec.

Each pass is seeded by what it is for -- a rules column's seed name, a
foreign key's name, a composite key's members (`generation/seeds.py`) -- so
neither the order the passes run in nor the columns declared around them
change the values any one of them samples.

A `unique=True` column never reaches a pass: the engine draws it without
replacement in the first place (`src/unique.rs`), shuffling a materialised
domain when the domain is barely bigger than the frame and rejecting against a
set when it is roomy. A `__unique_together__` group is a pass, because
distinctness across columns can only be judged once they all exist: it
resamples the rows repeating a combination, and reads every member so it runs
after the rules and keys that settle them.

## Validating

```mermaid
flowchart LR
    A["FrameSpec.inspect(df) / validate(df)"] --> B[Structural checks]
    B --> C["Build one Constraint<br/>per declared claim"]
    C --> D["One Polars aggregation<br/>over the whole frame"]
    D --> E["Each constraint turns its<br/>result into a Finding"]
    E --> F["ValidationReport<br/>(what inspect returns)"]
    F -->|validate: findings| G[ValidationError carrying the report]
    F -->|validate: none| H["Drop / add / cast / reorder"]
```

Every claim a spec makes becomes a `Constraint` that contributes aggregation
expressions and turns the results back into a `Finding`: a code, a count,
samples, code-specific details, and a lazy filter that locates the rows. They are collected
first and evaluated together, so validating a wide table costs one scan rather
than one per column. Foreign keys are the exception: each needs its own
anti-join against a parent frame.

Adding a new kind of check means adding a class, not editing two distant loops.

## The Python / Rust boundary

Python builds one `ColumnPlan` per column -- a `#[pyclass]` in `src/plan.rs`
that validates itself at construction, so an unknown kind, a weight vector of
the wrong length or a distribution parameter out of range is refused with a
message naming the column before any sampling starts. `polspec/_ffi.py` is the
only module that imports the extension, lazily: validation, spec files and the
registry work without a built extension, and only generation asks for one.

Rust knows about *kinds*, not about polspec's vocabulary: `int8` .. `uint64`,
`float32`/`float64`, `bool`, `string`, and `index`. `Date` crosses as an
`int32` day count and `Datetime`/`Duration`/`Time` as an `int64` in their own
unit. Anything with a finite domain -- `choices`, an `Enum`, a
capacity-limited `Categorical` -- crosses as `index` with the domain's size
and weights; Rust returns `UInt32` indices and Python gathers the typed values
back, so a `datetime` or a `bytes` choice never passes through a string.

Bounds cross as a `Limit`: an `i64`, a `u64` or an `f64`, whichever holds the
Python value exactly, so `Int64` and `UInt64` bounds keep every bit.

Two columns are put together in Rust from parts Python drew (`src/assemble.rs`),
because Polars' Python API has no cheap way to: a `List` from each cell's
length and the flat elements, as offsets over the elements' own array, and a
`Decimal` from its physical integers. Neither touches a value, so neither moves
a seed.

Distribution parameter *aliases* live only in `polspec/distributions.py` and
are resolved when a column is declared; `src/dist.rs` reads canonical keys and
exports its table as `distribution_params()`, which a test compares with the
Python one. The draws themselves are `src/samplers.rs`: `rand_distr`'s
algorithms, with `exp`, `ln` and `pow` from `src/math.rs` (a port of Arm's
optimized-routines, the algorithms glibc uses, in plain IEEE arithmetic) so
that they round the same way on every platform, and a seed draws the same values on
Windows, Linux and macOS. Each column's seed is derived from the frame seed and the column
*name* (`sample.rs`), so inserting a column never reshuffles its neighbours.
`src/sample.rs` and `src/unique.rs` have no Python types and carry the unit
tests `cargo test` runs; `python/polspec/_polspec.pyi` is the stub, and a test asserts its names
match the module.

## Tests

`tests/` is grouped by what a file covers: `declaration/`, `generation/`,
`validation/`, `drift/` and `serialization/` follow the package, `features/`
holds one file per feature across every verb (structs, lists, formats,
foreign keys, ...), and `cli/` and `docs/` hold the command line and the
documentation's own checks. Each file opens with a docstring saying what it
covers, and a test holds the suite to both rules.

`contracts/` holds what keeps the design together rather than any one
feature: `test_roundtrip.py`, the property that anything `generate()`
produces `validate()` accepts, across every dtype; `test_streaming.py`, the
same property through `generate_batches()` and `scan()`, with what batching
promises on top; `test_properties.py`, the same again over specs Hypothesis
draws rather than ones anybody wrote; `test_pickling.py`, that every
declaration and report survives `pickle` and `deepcopy` -- which is why a
finding names its rows through a value (`RowsWhere`, `Orphans`), never a
closure; and `test_parity.py`,
which fails when a field is added without its serialization entry, its drift
comparator, its typed constructor parameter or its place in the facade's
signatures. Warnings are errors in the suite, so a warning is asserted where
it is expected and a failure everywhere else.
