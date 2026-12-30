"""The same seed, the same data -- on every Polars polspec supports, and on
every operating system.

`seeded.json` beside this file holds a digest of what a fixed seed generates
for each case in the catalogue: every column case whole, batched and
scanned, every dtype, and the table-level features (rules, keys, a
hierarchy, a composite key, cartesian coverage). This test generates each
again, on whichever Polars is installed, and compares.

A digest is of the values, not of `DataFrame.hash_rows`, whose hash differs
between Polars majors: each row as Python objects, written as JSON. So a
Polars release that changes what a seed draws, or how a value comes back,
fails here, on the CI job that runs it -- the floor, the lock, the newest.

CI runs it on Windows, Linux and macOS, against one digest per case. A
column drawn from a non-uniform distribution is the case that once differed
between them: until 0.19 its sampler took `exp`, `ln` and `pow` from each
platform's math library, which round the last bit differently. The
samplers' maths is polspec's own (`src/math.rs`), so there is one
digest for every platform, and a platform that drew differently would fail
here.

A deliberate change to seeded output rewrites the file:

    POLSPEC_WRITE_SEEDED=1 uv run pytest tests/contracts/test_seeded.py

and says so in the changelog.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest
from cases import (
    COLUMN_CASES,
    EVERY_DTYPE,
    KEPT,
    KEYED_TREE,
    KEYED_TREE_PARENT,
    POLY_DOCS,
    POLY_IMAGES,
    POLY_KEY,
    POLY_PAIR,
    POLY_TREE,
    POLY_UNIQUE,
    SHARED,
    SKEWED,
    STREAMED,
    STREAMED_PARENT,
    TABLE_CASES,
)
from polspec import (
    ColSpec,
    TableSpec,
    generate,
    generate_batches,
    scan,
)

REFERENCE = Path(__file__).with_name("seeded.json")
WRITE = os.environ.get("POLSPEC_WRITE_SEEDED") == "1"


def _digest(frame: pl.DataFrame) -> str:
    rows = json.dumps(frame.to_dicts(), default=str, sort_keys=True)
    return hashlib.sha256(rows.encode("utf-8")).hexdigest()


def _cases() -> dict[str, Callable[[], pl.DataFrame]]:
    cases: dict[str, Callable[[], pl.DataFrame]] = {}
    for name, column in COLUMN_CASES.items():
        spec = TableSpec("Case", {"c": column})
        cases[f"{name}/generate"] = lambda s=spec: generate(s, 300, seed=1)
        cases[f"{name}/batches"] = lambda s=spec: pl.concat(
            list(generate_batches(s, 300, batch_size=97, seed=3))
        )
        cases[f"{name}/scan"] = lambda s=spec: scan(
            s, 300, seed=5, batch_size=64
        ).collect()
    for dtype in EVERY_DTYPE:
        spec = TableSpec("Every", {"c": ColSpec(dtype)})
        cases[f"every/{dtype}"] = lambda s=spec: generate(s, 200, seed=11)

    tables = TABLE_CASES
    for name, spec in tables.items():
        cases[f"table/{name}"] = lambda s=spec: generate(s, 400, seed=13)

    kept = KEPT
    cases["checks/generate"] = lambda: generate(kept, 5_000, seed=31)
    cases["checks/batches"] = lambda: pl.concat(
        list(generate_batches(kept, 5_000, batch_size=777, seed=31))
    )
    cartesian = TableSpec(
        "C",
        {
            "e": ColSpec(pl.Enum(["x", "y"])),
            "b": ColSpec(pl.Boolean),
            "n": ColSpec(pl.Int32, bounds=(-5, 5), nullable=True),
        },
    )
    cases["table/cartesian"] = lambda: generate(
        cartesian, 30, method="cartesian", seed=17
    )

    parent, streamed = STREAMED_PARENT, STREAMED
    references = {"P": generate(parent, 500, seed=19)}
    for batch_size in (30_000, 1_000):
        cases[f"stream/batches/{batch_size}"] = lambda b=batch_size: pl.concat(
            list(
                generate_batches(
                    streamed, 70_000, batch_size=b, seed=23, references=references
                )
            )
        )
    cases["stream/scan"] = lambda: scan(
        streamed, 70_000, seed=29, batch_size=20_000, references=references
    ).collect()

    for rows in (600, 70_000):
        cases[f"keyed/every_parent/{rows}"] = lambda n=rows: generate(
            SHARED, n, seed=31, references=references
        )
        cases[f"keyed/skew/{rows}"] = lambda n=rows: generate(
            SKEWED, n, seed=31, references=references
        )

    folders = {"F": generate(KEYED_TREE_PARENT, 600, seed=37)}
    cases["keyed/hierarchy"] = lambda: generate(
        KEYED_TREE, 400, seed=41, references=folders
    )
    cases["keyed/hierarchy/batches"] = lambda: pl.concat(
        list(
            generate_batches(
                KEYED_TREE, 400, batch_size=97, seed=41, references=folders
            )
        )
    )
    images = {
        "D": generate(POLY_DOCS, 600, seed=43),
        "I": generate(POLY_IMAGES, 600, seed=47),
        **folders,
    }
    for name, spec in (
        ("polymorphic", POLY_KEY),
        ("polymorphic/unique", POLY_UNIQUE),
        ("polymorphic/pair", POLY_PAIR),
        ("polymorphic/hierarchy", POLY_TREE),
    ):
        cases[name] = lambda spec=spec: generate(spec, 400, seed=53, references=images)
        cases[f"{name}/batches"] = lambda spec=spec: pl.concat(
            list(generate_batches(spec, 400, batch_size=97, seed=53, references=images))
        )
    return cases


CASES = _cases()


def _reference() -> dict[str, str]:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


@pytest.mark.skipif(
    not WRITE, reason="set POLSPEC_WRITE_SEEDED=1 to rewrite seeded.json"
)
def test_write_the_reference():
    """Not a check: writes `seeded.json` from the installed Polars."""
    written = {name: _digest(make()) for name, make in CASES.items()}
    REFERENCE.write_text(
        json.dumps(written, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )


@pytest.mark.skipif(WRITE, reason="rewriting the reference")
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_seed_generates_the_same_data_on_every_polars(case):
    reference = _reference()
    assert case in reference, f"{case} has no digest: rewrite seeded.json (see above)"
    assert _digest(CASES[case]()) == reference[case], (
        f"{case}: the seeded output changed on Polars {pl.__version__}, {sys.platform}"
    )


def test_every_reference_digest_has_a_case():
    """A case removed from the catalogue takes its digest with it -- except
    one this Polars cannot draw (`Map`, before Polars 2)."""
    stale = set(_reference()) - set(CASES)
    assert all("Map" in name for name in stale), sorted(stale)
