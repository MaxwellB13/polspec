"""A `PolymorphicKey` alone, over declarations nobody wrote down (2.3).

Hypothesis draws the kinds' weights, whether the key is unique -- alone,
or together with its kind -- whether
the kind is nullable, which kinds have a table, a row count, a batch size
and a seed, and every frame must

- hold each kind's keys to its table, and a kind without one to the
  column's own draw;
- with a unique key, give each kind its exact share of the rows -- null
  included -- and no key twice (no pair twice, unique with its kind);
- stream as its whole frame, at any batch size.
"""

from __future__ import annotations

import os

import polars as pl
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from polspec import (
    ColSpec,
    PolymorphicKey,
    TableSpec,
    generate,
    generate_batches,
    validate,
)

DEEP_EXAMPLES = int(os.environ.get("POLSPEC_DEEP_EXAMPLES", "0"))

SETTINGS = settings(
    max_examples=DEEP_EXAMPLES or 100,
    print_blob=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

KINDS = ["a", "b", "c"]
# Each kind's table, apart from the others and from the column's own draw.
TABLES = {
    kind: TableSpec(
        kind.upper(),
        {"key": ColSpec(pl.String, unique=True, pattern=f"{kind.upper()}[0-9]{{6}}")},
    )
    for kind in KINDS
}


@SETTINGS
@given(
    weights=st.lists(st.floats(0.0, 1.0), min_size=3, max_size=3).filter(
        lambda w: sum(w) > 0
    ),
    unique=st.sampled_from([None, "column", "pair"]),
    null=st.sampled_from([0.0, 0.1, 0.5]),
    modelled=st.lists(st.booleans(), min_size=3, max_size=3),
    n=st.integers(1, 800),
    batch_size=st.integers(1, 300),
    seed=st.integers(0, 2**32),
)
def test_a_polymorphic_key_holds_each_kind_to_its_table(
    weights, unique, null, modelled, n, batch_size, seed
):
    kind = ColSpec(
        pl.Enum(KINDS),
        choices=dict(zip(KINDS, weights, strict=True)),
        nullable=null > 0,
        null_probability=null,
    )
    targets = {
        k: (k.upper(), "key") if m else None
        for k, m in zip(KINDS, modelled, strict=True)
    }
    spec = TableSpec(
        "P",
        {
            "kind": kind,
            "ref": ColSpec(pl.String, unique=unique == "column", string_length=(7, 7)),
        },
        foreign_keys=[PolymorphicKey("ref", on="kind", targets=targets)],
        unique_together=[("kind", "ref")] if unique == "pair" else (),
    )
    tables = {k.upper(): generate(TABLES[k], n, seed=i) for i, k in enumerate(KINDS)}
    frame = generate(spec, n, seed=seed, references=tables)

    for k in KINDS:
        refs = frame.filter(pl.col("kind") == k)["ref"]
        held = refs.is_in(tables[k.upper()]["key"].implode())
        assert held.all() if targets[k] else not held.any(), k
    if unique:
        assert frame.select("kind", "ref").is_unique().all()
        if unique == "column":
            assert frame["ref"].is_unique().all()
        # Exact shares: each within one row of its weight's.
        shares = [w / sum(weights) * (1 - null) for w in weights]
        got = [(frame["kind"] == k).sum() for k in KINDS]
        if null:
            shares.append(null)
            got.append(frame["kind"].null_count())
        for count, share in zip(got, shares, strict=True):
            assert abs(count - n * share) < 1, (count, share)
    validate(spec, frame, references=tables)
    streamed = generate_batches(
        spec, n, batch_size=batch_size, seed=seed, references=tables
    )
    assert pl.concat(list(streamed)).equals(frame)
