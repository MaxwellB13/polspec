# Stability

What polspec promises, from 1.0 on, and within 2.x since 2.0. Each promise
names the test that holds it, so a release cannot break one without a test
failing first. What 2.0 changed is in [Moving to 2.0](../how-to/moving-to-2.md).

## What is promised

### The public API

The public API is `polspec.__all__`: everything public is imported from
`polspec` itself. The [API reference](../reference/api/index.md) documents
each name. Every module is internal, says so in its docstring, and may
change in any release.

Every value polspec takes as a declaration or hands back as a result — a
spec, a column, a registry, a report — pickles and deep-copies equal to
itself, within one release; a pickle is not a file format, so keep a spec
across releases as a [spec file](../how-to/files.md).

A public name is never renamed or removed in place. It is deprecated first:
it keeps working, and each use warns with a `DeprecationWarning` naming what
to use instead. A deprecated name is removed only at the next major
release, after at least two minor releases of warning. 2.0 is the one
exception: it renamed and removed names with no 1.x warning, and each old
spelling raises an error naming its replacement (see *Deprecated*).

*Held by* `tests/contracts/test_boundary.py`, which holds the line between
public and internal, `tests/contracts/test_pickling.py`, which pickles every
case in the test catalogue, and `tests/contracts/test_contract.py`, which holds the
public names to a golden list: an addition is a deliberate edit, and a
removal fails until it has been through a deprecation.

### Spec files

A spec file any 2.x release writes, every later 2.x release reads, as the
same spec. Each file carries a format `version:`; 2.x writes and reads
version 4, which every release since 0.14.0 has written. A file of an
older version — from polspec 0.13 or earlier — is refused, naming its
version: polspec 1.x reads it and writes it back as version 4. A file
written by a newer polspec than the reader is refused rather than misread:
one of a newer format version by that version, and one that uses a key the
reader does not know — `default`, say, read by 1.0 — by the key. *Since
2.0: 1.x migrated versions 1 to 3 as it read them.*

*Held by* `tests/serialization/test_versions.py`, which refuses a file of
every earlier version, and `tests/contracts/test_contract.py`, which holds
the current version's golden file to the spec it declares and byte for
byte.

### Seeded output

The same call — spec, seed, row count and method — gives the same frame
on every supported operating system and Polars, and on every later 2.x
release. A minor release changes what a seed produces
only to fix output that broke its own spec, since data that never met its
declaration is not worth preserving; the changelog names each such fix.
Anything else that changes seeded output waits for the next major release.

*Held by* `tests/contracts/test_seeded.py`, which checks the digest of
every case in the catalogue on every platform CI runs.

Before 1.0, these releases changed what a seed produces, each once; every
other release since 0.7.0 produced exactly what the one before it did, on
every Polars it supported:

| Release | What a seed produced differently |
|:--|:--|
| 0.7.0 | Specs with rules, a foreign key, a hierarchy or a composite key, so that inserting a column never changes its neighbours again |
| 0.8.0 | Batched and sunk output, now windows onto the frame `generate()` makes, whatever the batch size |
| 0.10.0 | Unique columns, now a permutation of their value space, unique across a whole frame however it is batched |
| 0.11.0 | A unique column a foreign key fills, now a permutation of its parent's keys |
| 0.12.0 | A `List`, `Array` or `Map` column's elements past the first batch (`generate()` did not change) |
| 0.19.0 | `lognormal` and `beta` columns, where operating systems' maths libraries disagreed: the samplers' `exp`, `ln` and `pow` are polspec's own, so a seed gives the same values on every OS |

Since 1.0, one release has changed what a seed produces, under the rule
above:

| Release | What a seed produced differently |
|:--|:--|
| 1.4.0 | A `pattern` column whose plain text broke its own pattern, now generated from the pattern. A pattern every plain string passes, and one the generator cannot follow, kept their output exactly |

2.0 changed what a seed produces once more, as a major release may, and
holds the new output for every 2.x release, with one exception:

| Release | What a seed produced differently |
|:--|:--|
| 2.0.0 | Nearly every frame: columns seeded every 4,096 rows, nulls drawn from a stream of their own, strings in bulk, unique columns through a cheaper permutation, weighted categories by the alias method, lists, rules and foreign keys as windows onto the whole frame, a composite key distinct across batches, and a spec's checks kept by default. Each is in the changelog, and a frame that must stay as 1.x made it is kept as a file, or made by polspec 1.x |
| 2.1.0 | A spec with a `__hierarchy__`, and one with a foreign key into its own rows whose referenced column is unique with no nulls: each row's place now comes from its position, so they stream. Not a fix of output that broke its spec, so an exception to the rule above, taken because both are little used and the new layout is the better default. `Hierarchy(..., layout="whole")` generates 2.0's frame exactly; a self key has no switch, so a frame that must stay as 2.0 made it is kept as a file |

Since 2.0, one release has fixed output that broke its own spec:

| Release | What a seed produced differently |
|:--|:--|
| 2.4.0 | A `method="cartesian"` frame streamed in more than one batch, or whose coverage set is larger than the rows asked for, where its spec has a `Hierarchy`, a unique `PolymorphicKey` or a foreign key into its own rows; and the `head` of a scan that was not the whole scan's; and, where a `PolymorphicKey`'s kind and column are unique together, the rows of a kind with no table |

What 1.4 added is held to the promise from 1.4 on: a column generated from
its pattern, a unique one, a derived column, and the `uuid7`, `ulid`,
`url` and `iso_country3` formats are in the catalogue `test_seeded.py`
checks.

### The pytest plugin

The plugin polspec registers with pytest is named `polspec`, so
`-p no:polspec` turns it off. Its fixture is `polspec_frames(spec, n,
**options)`, taking what `generate()` takes, and its option is
`--polspec-seed`, a number or `random`, 0 by default. A test's frames, for
one session seed, are those of its name, its spec and the order of its
calls, and stay the same in every later 2.x release, as seeded output does.

*Held by* `tests/features/test_pytest_plugin.py`, which runs pytest on
generated tests and holds the fixture, the option and the seeding to it.

### The command line

The verbs, their flags and their exit codes:

| Exit code | Means |
|:--|:--|
| `0` | Success, and the data or spec passed |
| `1` | A reported error — `error: ...` on stderr — or a report that failed: `validate`, `diff` and `drift` exit `1` when the report says so |
| `2` | The command line itself was wrong: an unknown verb, flag or value |

Every `--json` document carries a `schema_version`. Its keys, and the types
of their values, are the promise; the values themselves move with the data.

*Held by* `tests/contracts/test_contract.py`, which holds each verb's
`--json` document to a golden copy of its keys and types, and each exit
code to the case that produces it.

### Finding and drift codes

Every finding `inspect()` reports, and every move `drift()` and `diff()`
report, has a code: the full lists are in [Errors and
findings](../reference/errors.md#finding-codes). A code is added only in a
minor release, and is never renamed or removed within a major, so code that groups
or filters by one keeps working.

*Held by* `tests/contracts/test_contract.py`, which holds the codes polspec
produces and the tables on that page to each other, in both directions.

### Deprecated

Nothing is deprecated. A name deprecated in 2.x is listed here, warns with a
`DeprecationWarning` naming its replacement, and keeps working until the
next major release removes it. To find what your code uses, run its tests
with deprecations as errors: `pytest -W error::DeprecationWarning`.

2.0 renamed and removed names without deprecating them in 1.x first: one
release of breaks rather than a 1.8 of warnings. Each old spelling raises
an `AttributeError` or a `TypeError` that names what to write instead and
says "since 2.0" — `FrameSpec.col` says to use `FrameSpec.column`,
`weights=` says to use `choices={value: weight}` — and
[Moving to 2.0](../how-to/moving-to-2.md) lists every one.
`tests/contracts/test_removed.py` calls each old spelling as 1.x code
would.

1.0 removed what 0.x had deprecated: `profile_dataframe`,
`polspec.serialization`'s five `*_FIELDS` tables, and `FrameSpec.checks()`,
`.foreign_keys()` and `.unique_together()`. The
[changelog](https://github.com/MaxwellB13/polspec/blob/main/CHANGELOG.md) gives the replacement for each.

*Held by* `tests/contracts/test_deprecation.py`, which checks that what is
listed here is exactly what warns.

## What is not promised

- **The wording of messages.** An error's message, a finding's `message`, a
  warning's text: they are written for a person, and get clearer. Match on a
  finding's `code`, and on an exception's class.
- **`repr`s**, and the layout of rendered documents (`to_markdown`,
  `to_mermaid`), beyond what they contain.
- **Performance.** polspec is benchmarked, and a regression is a bug, but a
  timing is not a promise.
- **What profiling infers.** `profile()`, `from_dataframe()` and
  `polspec schema infer` describe data as well as they can; a better
  description in a minor release is a fix.
- **Anything internal**: a module not named above, and any name starting
  with an underscore.

## Supported versions

- **Python:** every CPython release from 3.12 until its end of life, and
  each new release within one minor polspec release of its final. Today
  that is 3.12 to 3.15.
- **Polars:** 2.x. *Since 2.0: 1.x supported Polars 1.39 onwards.* The
  floor moves only in a minor release, announced in
  the changelog of the release before. A new Polars major is supported in a
  minor release once the suite passes on it.
- **Operating systems:** wheels are built, and tested, for Linux (x86-64 and
  aarch64), macOS (Apple silicon, and Intel, built but not run) and
  Windows (x86-64).

Every pull request runs the suite on the oldest and newest supported
Python on Linux and Windows, and on Linux against both the lowest and the
newest Polars polspec allows. Every commit to `main` runs it on every
supported Python on both. The suite on macOS, on the oldest and newest
Python, and the deep property run are weekly.
