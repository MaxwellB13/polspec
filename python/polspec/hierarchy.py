"""`Hierarchy` -- a self-referencing link table, declared.

A link table is an edge list: one column holds a reference, the other holds
the reference it points at, and both draw on the same namespace. A child
pointing at its parent, and that parent pointing at its own parent, are the
same row shape -- which is why one table holds both.

A self-referencing `ForeignKey` almost does this and deliberately stops short:
it fills the child column with values that exist, which leaves the shape of
the result to chance -- a random functional graph, with rows in cycles and
whatever depth the draw happened to give. That is the right behaviour for a
foreign key, whose whole claim is referential integrity. It is not data anyone
can test a graph walk against.

`Hierarchy` declares the shape instead: one parent per reference, so every row
has exactly one ultimate parent, and a chain from an ultimate parent to the
furthest child of at most `max_depth` hops -- with at least one chain reaching
it, so the boundary is always exercised.

Generation can then be asked for the opposite on purpose. `cycles=` and
`self_references=` on `generate()` inject exactly the faults a graph walk has
to survive, and `validate()` reports them, so a test can assert that its own
resolver and polspec agree about what is broken. The pass that builds the
shape, and breaks it, is `polspec.generation.passes.hierarchy`.

Internal: not part of the public API.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from polspec.errors import SpecError


@dataclass(frozen=True, slots=True, kw_only=True)
class Hierarchy:
    """Declares that two columns of a spec form a parent/child edge list.

    Parameters
    ----------
    child : str
        The column holding the lower reference -- the one doing the pointing.
        Each value appears in exactly one row, which is what gives every
        reference a single ultimate parent.
    parent : str
        The column holding the reference being pointed at.
    max_depth : int
        Hops from an ultimate parent to the furthest child. Generation
        guarantees at least one chain of exactly this length and none longer,
        so a walk that stops early and one that runs away are both caught.
    branching : float | None
        Mean children per reference, which is what decides how many ultimate
        parents `n` rows imply. Mutually exclusive with `roots`; one of the two
        must be given, and `branching=3.0` is the default when neither is.
    roots : int | None
        An exact number of ultimate parents, as an alternative to `branching`.
        Every root has a child, so the frame holds exactly this many -- under
        the default layout; `layout="whole"` picks each first-level
        reference's root with replacement, so a root none picked is not in
        the data, as in 2.0.
    layout : "windowed" or "whole", default "windowed"
        How the forest is laid out. `"windowed"` draws each row's place in it
        from the row's position alone, so `scan()`, `generate_batches()` and
        the sinks stream a hierarchy, every batch the rows `generate()` makes
        there. `"whole"` builds the forest over the whole frame at once, as
        2.0 did, and generates 2.0's frame exactly; it cannot be streamed.
        Both draw the same shape. *Added in 2.1, which made `"windowed"` the
        default: a 2.0 hierarchy's seeded output changes once.*
    levels : sequence of float | None
        Each depth's share of the rows, from the first level below the
        ultimate parents down: `max_depth` shares, each above zero, summing
        to 1. Every level holds at least one row, so a chain of exactly
        `max_depth` still exists. Without it the levels grow geometrically
        by `branching`. *Since 2.3.*
    kind : str | None
        A column the hierarchy writes too, naming what each child is: every
        child with children of its own takes `internal`, and the others take
        the column's values in exact shares of its weights. Validation
        reports a child with children whose kind is not `internal` as
        `hierarchy_kind`. Given with `internal`. *Since 2.3.*
    internal : Any
        The value of `kind` a child with children takes: one of the kind
        column's values. *Since 2.3.*

    Notes
    -----
    A row is an edge, so `generate(n)` produces `n` rows. Ultimate parents have
    no row of their own -- nothing to point at -- so `n` edges over `R` roots
    need `n + R` distinct references, drawn from the child column's own
    declaration.

    A hierarchy declaring `levels` or `kind` fixes which children have
    children by position: a level's first `ceil(n_below / branching)` slots,
    `n_below` the size of the level below, have a child each at least, and
    no other slot has any. *Since 2.3. Without either, the layout is 2.2's,
    and a seeded frame is unchanged.*

    Examples
    --------
    >>> class Links(FrameSpec):
    ...     PARENT_REF = ColSpec(pl.String)
    ...     CHILD_REF = ColSpec(pl.String)
    ...     __hierarchy__ = Hierarchy(
    ...         child="CHILD_REF", parent="PARENT_REF", max_depth=5
    ...     )
    """

    child: str
    parent: str
    max_depth: int = 1
    branching: float | None = None
    roots: int | None = None
    layout: Literal["windowed", "whole"] = "windowed"
    levels: tuple[float, ...] | None = None
    kind: str | None = None
    internal: Any = None

    def __post_init__(self) -> None:
        for label, value in (("child", self.child), ("parent", self.parent)):
            if not isinstance(value, str) or not value:
                raise SpecError(
                    f"Hierarchy.{label} must be a non-empty column name, got {value!r}"
                )
        if self.child == self.parent:
            raise SpecError(
                f"Hierarchy.child and Hierarchy.parent are both {self.child!r}. "
                "A link table needs two columns: one for the reference, one "
                "for the reference it points at."
            )
        if not isinstance(self.max_depth, int) or self.max_depth < 1:
            raise SpecError(
                f"Hierarchy.max_depth must be an integer of at least 1, got "
                f"{self.max_depth!r}"
            )
        if self.branching is not None and self.roots is not None:
            raise SpecError(
                "Hierarchy takes branching or roots, not both: each implies the "
                "other once the row count is known. Give whichever you actually "
                "mean to hold fixed."
            )
        if self.branching is not None and self.branching < 1.0:
            raise SpecError(
                f"Hierarchy.branching must be at least 1.0, got {self.branching}. "
                "Below one, each level would hold fewer references than the one "
                "above and the tree would never reach max_depth."
            )
        if self.roots is not None and (
            not isinstance(self.roots, int) or self.roots < 1
        ):
            raise SpecError(
                f"Hierarchy.roots must be an integer of at least 1, got {self.roots!r}"
            )
        if self.layout not in ("windowed", "whole"):
            raise SpecError(
                f"Hierarchy.layout must be 'windowed' or 'whole', got {self.layout!r}"
            )
        self._validate_levels()
        self._validate_kind()
        if self.positional and self.layout == "whole":
            raise SpecError(
                "Hierarchy layout='whole' is 2.0's builder, which neither takes "
                "levels= nor writes a kind column. Drop layout='whole'."
            )

    def _validate_levels(self) -> None:
        levels = self.levels
        if levels is None:
            return
        if isinstance(levels, (str, bytes)) or not isinstance(levels, Sequence):
            raise SpecError(
                f"Hierarchy.levels must be a list of shares, got {levels!r}"
            )
        shares = tuple(levels)
        for share in shares:
            if (
                isinstance(share, bool)
                or not isinstance(share, (int, float))
                or not math.isfinite(share)
                or share <= 0
            ):
                raise SpecError(
                    f"Hierarchy.levels holds {share!r}: each level's share of "
                    "the rows must be a number above zero."
                )
        if len(shares) != self.max_depth:
            raise SpecError(
                f"Hierarchy.levels gives {len(shares)} share(s) for "
                f"max_depth={self.max_depth}: one per level, from the first "
                "below the ultimate parents down."
            )
        if not math.isclose(sum(shares), 1.0, abs_tol=1e-6):
            raise SpecError(
                f"Hierarchy.levels sums to {sum(shares):g}, not 1: the levels "
                "share out every row between them."
            )
        object.__setattr__(self, "levels", tuple(float(v) for v in shares))

    def _validate_kind(self) -> None:
        if self.kind is None:
            if self.internal is not None:
                raise SpecError(
                    "Hierarchy.internal names the kind of a child with "
                    "children, but no kind= column is declared to hold it."
                )
            return
        if not isinstance(self.kind, str) or not self.kind:
            raise SpecError(
                f"Hierarchy.kind must be a non-empty column name, got {self.kind!r}"
            )
        if self.kind in (self.child, self.parent):
            raise SpecError(
                f"Hierarchy.kind is {self.kind!r}, one of the link columns. "
                "Each child's kind needs a column of its own."
            )
        if self.internal is None:
            raise SpecError(
                f"Hierarchy.kind={self.kind!r} needs internal=: the value a "
                "child with children of its own takes."
            )

    @property
    def positional(self) -> bool:
        """Whether which children have children is fixed by position --
        `levels` or `kind` declared -- rather than left to 2.2's draw."""
        return self.levels is not None or self.kind is not None

    @property
    def columns(self) -> tuple[str, ...]:
        """The columns this declaration writes: child, parent, and the kind
        column when there is one."""
        if self.kind is None:
            return (self.child, self.parent)
        return (self.child, self.parent, self.kind)
