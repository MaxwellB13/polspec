"""Several specs that belong together.

A `ForeignKey` names the spec it points at, and nothing about a single spec
knows which other specs exist. A `Registry` is that knowledge: a declared set
of `TableSpec`s that resolves every cross-spec key, orders the set so parents
come before children, generates or validates the whole set in one call, and
draws the relationships between them.

    registry = Registry(Customers, Orders, OrderLines)
    frames = registry.generate_all(1_000, seed=1)
    registry.validate_all(frames)

A registry is declared, not global: two notebooks or test modules may each
define an `Orders`, and neither should silently see the other's.

Internal: not part of the public API.
"""

from __future__ import annotations

import dataclasses
import difflib
import importlib.util
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, Unpack

import polars as pl

from polspec import generation, serialization, validation
from polspec._removed import removed, renamed_keywords
from polspec.catspec import (
    CatSpec,
    as_catspec,
    categories_of,
    declared_categories_from,
    enum_categories,
    resolve_key,
)
from polspec.errors import (
    MultiValidationError,
    PolspecError,
    RegistryError,
    SpecError,
)
from polspec.foreign_key import bound_branches, bound_to, key_branches
from polspec.frames import to_eager
from polspec.generation.seeds import stable_seed
from polspec.render import registry_to_mermaid
from polspec.tablespec import TableSpec, as_spec_name, as_table_spec, resolve_references

if TYPE_CHECKING:
    from polspec.validation import (
        ValidationKeywords,
        ValidationOptions,
        ValidationReport,
    )

__all__ = ["Registry"]

Frames = Mapping[Any, pl.DataFrame | pl.LazyFrame]


def _spec_of(value: Any) -> TableSpec | None:
    """The `TableSpec` a module-level value stands for, if it stands for one."""
    from polspec.framespec import FrameSpec

    if isinstance(value, TableSpec):
        return value
    if (
        isinstance(value, type)
        and issubclass(value, FrameSpec)
        and value is not FrameSpec
    ):
        return value.spec
    return None


def load_module(
    path: Path,
    *,
    error: type[PolspecError] = RegistryError,
    prefix: str = "registry",
) -> ModuleType:
    """Imports a Python file as a throwaway module, named `_polspec_<prefix>_`
    and the file's stem.

    Anything that goes wrong importing it is `error`: a `RegistryError` for
    `Registry.discover`, a `CliError` for the command line, which reports it
    without a traceback.
    """
    module_name = f"_polspec_{prefix}_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise error(f"could not load {path} as a Python module")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise error(f"error importing {path}: {exc}") from exc
    return module


def _is_registry_file(path: Path) -> bool:
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return isinstance(raw, Mapping) and "specs" in raw


class Registry:
    """A declared set of specs, with everything that needs more than one.

    Parameters
    ----------
    *specs : TableSpec | type[FrameSpec]
        The specs, in any order. Each is stored under its name; two different
        specs with one name are an error.
    catspec : CatSpec | None
        A shared category registry the specs are expected to agree with.
        When given, `resolve()` checks every `Enum`/`Categorical` column that
        binds to one of its entries against it, and the registry file carries
        it. When omitted, `catspec()` derives one from the specs themselves.

    Examples
    --------
    >>> customers = TableSpec("Customers", {"id": ColSpec(pl.Int64, bounds=(1, 1_000), unique=True)})
    >>> orders = TableSpec("Orders", {"customer_id": ColSpec(pl.Int64, bounds=(1, 1_000))},
    ...     foreign_keys=[ForeignKey("customer_id", references="Customers", ref_columns="id")])
    >>> registry = Registry(customers, orders)
    >>> frames = registry.generate_all({"Customers": 100, "Orders": 500}, seed=1)
    >>> {name: frame.height for name, frame in frames.items()}
    {'Customers': 100, 'Orders': 500}
    >>> sorted(registry.validate_all(frames))  # every frame passed
    ['Customers', 'Orders']
    """

    @renamed_keywords(categories="catspec")
    def __init__(
        self,
        *specs: TableSpec | type,
        catspec: CatSpec | type[CatSpec] | None = None,
    ) -> None:
        self._specs: dict[str, TableSpec] = {}
        self._categories = None if catspec is None else as_catspec(catspec)
        for spec in specs:
            self.add(spec)

    # ------------------------------------------------------------------
    # Membership
    # ------------------------------------------------------------------

    def add(self, spec: TableSpec | type) -> Registry:
        """Adds a spec, returning the registry so calls chain."""
        table = as_table_spec(spec)
        prior = self._specs.get(table.name)
        if prior is not None and prior != table:
            raise RegistryError(
                f"Two different specs are both named {table.name!r}. A registry "
                "holds one spec per name; rename one with TableSpec.with_name()."
            )
        self._specs[table.name] = table
        return self

    def replace(self, spec: TableSpec | type) -> Registry:
        """A new registry with `spec` in place of the one of its name, in
        the same place and with the same categories. This one is left as it
        was. A name the registry does not hold is a `RegistryError`.

        Examples
        --------
        >>> registry = Registry(TableSpec("Orders", {"qty": ColSpec(pl.Int64, bounds=(1, 5))}))
        >>> wider = registry["Orders"].with_columns({"qty": ColSpec(pl.Int64, bounds=(1, 20))})
        >>> registry.replace(wider)["Orders"]["qty"].bounds
        Bound(min=1, max=20)

        *Added in 1.6.*
        """
        table = as_table_spec(spec)
        if table.name not in self._specs:
            raise RegistryError(
                f"The registry holds no spec named {table.name!r} to replace; "
                f"it holds {', '.join(self._specs) or 'none'}. Add a new one "
                "with add()."
            )
        specs = [table if name == table.name else s for name, s in self._specs.items()]
        return Registry(*specs, catspec=self._categories)

    @property
    def names(self) -> tuple[str, ...]:
        """Spec names in the order they were added."""
        return tuple(self._specs)

    @property
    def specs(self) -> tuple[TableSpec, ...]:
        return tuple(self._specs.values())

    categories = property(removed("Registry", "categories", "catspec()"))

    def __getitem__(self, key: Any) -> TableSpec:
        name = as_spec_name(key)
        try:
            return self._specs[name]
        except KeyError:
            close = difflib.get_close_matches(name, self._specs, n=1)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            have = ", ".join(self._specs) or "it is empty"
            raise RegistryError(
                f"No spec named {name!r} in the registry{hint}; it holds: {have}"
            ) from None

    def __contains__(self, key: object) -> bool:
        try:
            return as_spec_name(key) in self._specs
        except (TypeError, PolspecError):
            return False

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def __repr__(self) -> str:
        return f"Registry({', '.join(self._specs)})"

    # ------------------------------------------------------------------
    # Building one from what already exists
    # ------------------------------------------------------------------

    @classmethod
    @renamed_keywords(categories="catspec")
    def from_module(
        cls,
        module: ModuleType,
        *,
        own_only: bool = False,
        catspec: CatSpec | type[CatSpec] | None = None,
    ) -> Registry:
        """Every `FrameSpec` subclass and `TableSpec` bound in a module.

        `own_only=True` keeps only classes the module itself defines, leaving
        out ones it imported.
        """
        registry = cls(catspec=catspec)
        for value in vars(module).values():
            table = _spec_of(value)
            if table is None:
                continue
            if (
                own_only
                and isinstance(value, type)
                and value.__module__ != module.__name__
            ):
                continue
            registry.add(table)
        return registry

    @classmethod
    @renamed_keywords(categories="catspec")
    def discover(
        cls,
        *paths: str | Path,
        catspec: CatSpec | type[CatSpec] | None = None,
        strict: bool = True,
    ) -> Registry:
        """Every spec found under the given files and directories.

        A `.py` file is imported and searched like `from_module`; a `.yaml`
        file is read as a spec, or as a registry file when it has a `specs:`
        key; a directory is walked for both. Importing a Python file runs
        it, so point this only at files you would import anyway.
        """

        registry = cls(catspec=catspec)
        for path in _spec_files(paths):
            if path.suffix == ".py":
                found = cls.from_module(load_module(path))
            elif _is_registry_file(path):
                found = serialization.registry_from_yaml(path, strict=strict)
            else:
                found = cls(
                    serialization.from_yaml(path, catspec=catspec, strict=strict)
                )
            for spec in found.specs:
                registry.add(spec)
            if registry._categories is None and found._categories is not None:
                registry._categories = found._categories
        return registry

    # ------------------------------------------------------------------
    # Consistency
    # ------------------------------------------------------------------

    def _bind(self, *, require_known: bool) -> dict[str, TableSpec]:
        """Every spec with its cross-spec keys pointed at the specs they name.

        Binding is what runs the checks a key declared against a class gets
        for free: the referenced columns exist, the dtypes are compatible, the
        parent's domain fits inside the child's. A key declared against a bare
        name, or read from a file, has had none of them -- so this is where a
        spec that cannot work says so, instead of failing somewhere inside
        generation as a Polars cast error.

        `require_known=True` also refuses a key whose target is not in the
        registry, which is what `resolve()` promises. Generation and
        validation pass False: they accept a parent supplied through
        `references=` instead, and a key with no data at all is a warning
        there, not an error.
        """
        bound: dict[str, TableSpec] = {}
        for name, spec in self._specs.items():
            keys = []
            newly_bound = False
            for fk in spec.foreign_keys:
                target = (
                    None if fk.references == "self" else self._specs.get(fk.references)
                )
                if target is None:
                    if require_known and fk.references != "self":
                        raise RegistryError(
                            f"ForeignKey {fk.name!r} on {name!r} references "
                            f"{fk.references!r}, which is not in the registry "
                            f"({', '.join(self._specs)})"
                        )
                    keys.append(fk)
                    continue
                newly_bound = newly_bound or fk.target is not target
                keys.append(bound_to(fk, target))
            polymorphic = []
            for key in spec.polymorphic_keys:
                for fk in key.branches.values():
                    if require_known and fk.references not in self._specs:
                        raise RegistryError(
                            f"PolymorphicKey {key.name!r} on {name!r} references "
                            f"{fk.references!r}, which is not in the registry "
                            f"({', '.join(self._specs)})"
                        )
                    target = self._specs.get(fk.references)
                    newly_bound = newly_bound or (
                        target is not None and fk.target is not target
                    )
                polymorphic.append(bound_branches(key, self._specs))
            if not newly_bound:
                bound[name] = spec
                continue
            try:
                bound[name] = dataclasses.replace(
                    spec, foreign_keys=tuple(keys), polymorphic_keys=tuple(polymorphic)
                )
            except SpecError as exc:
                raise RegistryError(str(exc)) from exc
        return bound

    def resolve(self) -> Registry:
        """A registry whose every cross-spec key is bound to its target.

        Binding runs the checks a key declared against a class gets at
        declaration -- the referenced columns exist and are dtype-compatible
        -- for keys that were declared against a bare name or read from a
        file. Also refuses a key whose target is not in the registry, a cycle
        between specs, and a column disagreeing with `categories`.

        Not a prerequisite for anything: `generate_all` and `inspect_all` run
        the same binding themselves. Call it to check a registry, or to hold
        on to the bound specs.
        """
        resolved = Registry(catspec=self._categories)
        resolved._specs.update(self._bind(require_known=True))
        resolved._check_categories()
        resolved.order()
        return resolved

    def _check_categories(self) -> None:
        cats = self._categories
        if cats is None:
            return
        for spec in self._specs.values():
            for col_name, cs in spec.columns.items():
                bound = resolve_key(cats, col_name)
                if bound is None:
                    continue
                kind, key = bound
                dtype = cs.dtype
                if kind == "enum" and isinstance(dtype, pl.Enum):
                    declared = dtype.categories.to_list()
                    expected = enum_categories(cats, key)
                    if declared != expected:
                        raise RegistryError(
                            f"{spec.name}.{col_name} declares Enum {declared}, but "
                            f"the shared categories define {key!r} as {expected}"
                        )
                elif kind == "categorical" and isinstance(dtype, pl.Categorical):
                    declared_cats = declared_categories_from(dtype)
                    expected_cats = categories_of(cats, key)
                    if declared_cats is not None and (
                        declared_cats.name() != expected_cats.name()
                        or declared_cats.physical() != expected_cats.physical()
                    ):
                        raise RegistryError(
                            f"{spec.name}.{col_name} declares Categories "
                            f"{declared_cats.name()!r} ({declared_cats.physical()}), "
                            f"but the shared categories define {key!r} as "
                            f"{expected_cats.name()!r} ({expected_cats.physical()})"
                        )

    def parents(self, key: Any) -> tuple[str, ...]:
        """Names of the specs one spec's foreign keys point at, self
        excluded -- every branch of a polymorphic key's among them."""
        spec = self[key]
        seen: dict[str, None] = {}
        for fk in key_branches(spec):
            if fk.references != "self":
                seen.setdefault(fk.references, None)
        return tuple(seen)

    def order(self) -> tuple[str, ...]:
        """Every spec name, parents before children.

        Specs with no dependency between them keep the order they were
        added in. A target outside the registry imposes no order; a cycle
        is an error.
        """
        pending = list(self._specs)
        done: set[str] = set()
        ordered: list[str] = []
        while pending:
            ready = [
                name
                for name in pending
                if all(p in done or p not in self._specs for p in self.parents(name))
            ]
            if not ready:
                raise RegistryError(
                    "Foreign keys form a cycle between specs: "
                    + ", ".join(pending)
                    + ". A registry can only order specs whose references form "
                    "a tree; make one side of the cycle a self-reference or "
                    "drop it."
                )
            ordered.extend(ready)
            done.update(ready)
            pending = [name for name in pending if name not in done]
        return tuple(ordered)

    def ancestors(self, key: Any) -> tuple[str, ...]:
        """Every spec a spec depends on, directly or through other specs."""
        root = as_spec_name(key)
        seen: dict[str, None] = {}
        stack = list(self.parents(root))
        while stack:
            name = stack.pop()
            if name in seen or name not in self._specs:
                continue
            seen[name] = None
            stack.extend(self.parents(name))
        return tuple(name for name in self.order() if name in seen)

    # ------------------------------------------------------------------
    # Generating
    # ------------------------------------------------------------------

    def _counts(
        self, n: int | Mapping[Any, int], names: tuple[str, ...]
    ) -> dict[str, int]:
        if isinstance(n, int):
            return dict.fromkeys(names, n)
        counts = {as_spec_name(k): v for k, v in n.items()}
        unknown = [k for k in counts if k not in self._specs]
        if unknown:
            raise RegistryError(
                f"Row counts given for specs not in the registry: {unknown}"
            )
        missing = [name for name in names if name not in counts]
        if missing:
            raise RegistryError(
                f"No row count given for {missing}; pass an int for every spec, "
                "or a mapping with an entry for each"
            )
        return {name: counts[name] for name in names}

    def _generate(
        self,
        names: tuple[str, ...],
        n: int | Mapping[Any, int],
        *,
        seed: int | None,
        method: Literal["random", "cartesian"],
        references: Frames | None,
        fixed: Mapping[Any, Mapping[str, Any]] | None = None,
        checks: bool | None = None,
    ) -> dict[str, pl.DataFrame]:
        counts = self._counts(n, names)
        pins = self._pins(fixed, names)
        specs = self._bind(require_known=False)
        supplied = resolve_references(references, to_eager)
        for name in names:
            for parent in self.parents(name):
                if parent not in self._specs and parent not in supplied:
                    raise RegistryError(
                        f"{name!r} references {parent!r}, which is neither in the "
                        "registry nor supplied via references="
                    )
        frames: dict[str, pl.DataFrame] = {}
        for name in self.order():
            if name not in names:
                continue
            if name in supplied:
                frames[name] = supplied[name]
                continue
            spec_seed = None if seed is None else stable_seed(str(seed), name)
            frames[name] = generation.generate(
                specs[name],
                counts[name],
                method=method,
                seed=spec_seed,
                references={**supplied, **frames},
                fixed=pins.get(name),
                checks=checks,
            )
        return frames

    def _pins(
        self, fixed: Mapping[Any, Mapping[str, Any]] | None, names: tuple[str, ...]
    ) -> dict[str, Mapping[str, Any]]:
        """`fixed=` by spec name: a spec, its class or its name, each to the
        pins `generate` takes. A spec not generated here is refused by name."""
        if not fixed:
            return {}
        if not isinstance(fixed, Mapping):
            raise RegistryError(
                "fixed= maps each spec (or its name) to the columns pinned in it, "
                f"got {type(fixed).__name__}"
            )
        pins = {as_spec_name(key): value for key, value in fixed.items()}
        for name in pins:
            self[name]
            if name not in names:
                raise RegistryError(
                    f"fixed= pins columns of {name!r}, which this call does not "
                    "generate"
                )
        return pins

    def scan_all(
        self,
        n: int | Mapping[Any, int],
        *,
        seed: int | None = None,
        batch_size: int | None = None,
        references: Frames | None = None,
        fixed: Mapping[Any, Mapping[str, Any]] | None = None,
        checks: bool | None = None,
    ) -> dict[str, pl.LazyFrame]:
        """One `LazyFrame` per spec, each generating as it is collected.

        Parents are generated eagerly and threaded into their children, as
        `generate_all` does -- a foreign key needs the whole parent column to
        sample from, so only the children are lazy. A spec with no children
        is lazy either way.

        Each spec's seed is derived from `seed` and its name, as in
        `generate_all`, so the frames agree with the eager ones. A scan
        carries `generate_batches`' terms: see `FrameSpec.scan`.
        """
        names = self.names
        counts = self._counts(n, names)
        pins = self._pins(fixed, names)
        specs = self._bind(require_known=False)
        parents = {
            name for child in names for name in self.parents(child) if name != child
        }
        eager = (
            self._generate(
                tuple(p for p in names if p in parents),
                {p: counts[p] for p in names if p in parents},
                seed=seed,
                method="random",
                references=references,
                fixed={p: pins[p] for p in pins if p in parents},
                checks=checks,
            )
            if parents
            else {}
        )
        supplied = {**resolve_references(references, to_eager), **eager}
        return {
            name: generation.scan(
                specs[name],
                counts[name],
                seed=None if seed is None else stable_seed(str(seed), name),
                batch_size=batch_size,
                references={k: v for k, v in supplied.items() if k != name} or None,
                fixed=pins.get(name),
                checks=checks,
            )
            for name in self.order()
            if name in names
        }

    def generate_all(
        self,
        n: int | Mapping[Any, int],
        *,
        seed: int | None = None,
        method: Literal["random", "cartesian"] = "random",
        references: Frames | None = None,
        fixed: Mapping[Any, Mapping[str, Any]] | None = None,
        checks: bool | None = None,
    ) -> dict[str, pl.DataFrame]:
        """One frame per spec, parents generated first and threaded into
        their children, so every foreign key is satisfied by construction.

        `n` is a row count for every spec, or a mapping from spec (or name)
        to its own count. Each spec's seed is derived from `seed` and its
        name, so adding a spec to the registry never changes the rows another
        one produces. A frame in `references` is used as-is in place of
        generating that spec, and also serves parents outside the registry.

        `fixed` pins columns spec by spec, `{Orders: {"status": "PAID"}}`,
        each as `generate()` takes it; a child's foreign key draws from its
        pinned parent's rows. *Added in 1.4.*

        `checks` keeps each spec's checks, as `generate()` does, by
        default; a child's foreign key draws from its parent's kept rows.
        *Kept by default since 2.0; added in 1.7.*
        """
        return self._generate(
            self.names,
            n,
            seed=seed,
            method=method,
            references=references,
            fixed=fixed,
            checks=checks,
        )

    def generate_related(
        self,
        key: Any,
        n: int | Mapping[Any, int],
        *,
        seed: int | None = None,
        method: Literal["random", "cartesian"] = "random",
        references: Frames | None = None,
        fixed: Mapping[Any, Mapping[str, Any]] | None = None,
        checks: bool | None = None,
    ) -> dict[str, pl.DataFrame]:
        """`generate_all` restricted to one spec and everything it depends on."""
        root = as_spec_name(key)
        self[root]
        needed = tuple(
            name
            for name in self.order()
            if name == root or name in self.ancestors(root)
        )
        return self._generate(
            needed,
            n,
            seed=seed,
            method=method,
            references=references,
            fixed=fixed,
            checks=checks,
        )

    # ------------------------------------------------------------------
    # Validating
    # ------------------------------------------------------------------

    def _named(self, frames: Frames) -> dict[str, pl.DataFrame | pl.LazyFrame]:
        named = {as_spec_name(k): v for k, v in frames.items()}
        for name in named:
            self[name]
        return named

    def inspect_all(
        self,
        frames: Frames,
        *,
        options: ValidationOptions | None = None,
        references: Frames | None = None,
        **keywords: Unpack[ValidationKeywords],
    ) -> dict[str, ValidationReport]:
        """A `ValidationReport` per frame, each spec seeing every other frame
        as a possible parent. Takes the options `validate()` does: an
        `options=` object, or its fields as keywords.
        """
        named = self._named(frames)
        specs = self._bind(require_known=False)
        parents = {**resolve_references(references, lambda f: f), **named}
        return {
            name: validation.inspect(
                specs[name],
                named[name],
                options=options,
                references=parents,
                **keywords,
            )
            for name in self.order()
            if name in named
        }

    def validate_all(
        self,
        frames: Frames,
        *,
        options: ValidationOptions | None = None,
        references: Frames | None = None,
        **keywords: Unpack[ValidationKeywords],
    ) -> dict[str, pl.DataFrame | pl.LazyFrame]:
        """Validates every frame, or returns them with the structural
        transformations `validate()` applies.

        Raises `MultiValidationError` -- a `ValidationError`, so one `except`
        still catches both -- carrying every failing spec's `ValidationReport`
        as `reports`, keyed by spec name.
        """
        named = self._named(frames)
        specs = self._bind(require_known=False)
        reports = self.inspect_all(
            named, options=options, references=references, **keywords
        )
        if any(not report.passed for report in reports.values()):
            raise MultiValidationError(reports)
        # The bound spec, matching the one each report was produced against:
        # transforming with the unbound copy would apply one spec's report to
        # a different spec's columns the moment binding ever changes them.
        return {
            name: validation.transformed(specs[name], named[name], report)
            for name, report in reports.items()
        }

    # ------------------------------------------------------------------
    # Categories, files, diagrams
    # ------------------------------------------------------------------

    def catspec(self) -> CatSpec:
        """The categories these specs share: the one declared, or one merged
        from every spec's Enum and Categorical columns.

        Merging refuses two specs that define the same name differently;
        pass `catspec=` to the registry to settle which is right.
        """
        if self._categories is not None:
            return self._categories
        enums: dict[str, list[str]] = {}
        categoricals: dict[str, pl.Categories] = {}
        choices: dict[str, list[Any]] = {}
        origin: dict[str, str] = {}

        def merge(
            store: dict[str, Any], key: str, value: Any, spec: str, same: Any
        ) -> None:
            if key in store and not same(store[key], value):
                raise RegistryError(
                    f"{spec} and {origin[key]} disagree about {key!r} "
                    f"({value!r} vs {store[key]!r}). Pass catspec= to the "
                    "Registry to say which is right."
                )
            store.setdefault(key, value)
            origin.setdefault(key, spec)

        def same_categories(a: pl.Categories, b: pl.Categories) -> bool:
            return (a.name(), a.namespace(), a.physical()) == (
                b.name(),
                b.namespace(),
                b.physical(),
            )

        for spec in self._specs.values():
            part = CatSpec.from_spec(spec)
            for key, value in part.enums.items():
                merge(enums, key, value, spec.name, lambda a, b: a == b)
            for key, cats in part.categoricals.items():
                merge(categoricals, key, cats, spec.name, same_categories)
            for key, value in part.choices.items():
                merge(choices, key, value, spec.name, lambda a, b: a == b)
        return CatSpec(enums=enums, categoricals=categoricals, choices=choices)

    def to_dict(self) -> dict[str, Any]:
        """This registry as plain data: every spec, plus shared categories."""

        return serialization.registry_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, strict: bool = True) -> Registry:
        """A registry read from the data form `to_dict` writes.

        `strict=False` downgrades an unknown key from an error to a warning.
        """

        return serialization.registry_from_dict(data, strict=strict)

    def to_yaml(self, path: str | Path | None = None) -> str:
        """Every spec, and the declared categories, as one YAML document,
        written to the file `path` too when one is given."""
        return serialization.registry_to_yaml(self, path)

    @classmethod
    def from_yaml(cls, source: str | Path, *, strict: bool = True) -> Registry:
        """A registry read from one YAML file written by `to_yaml`.

        `strict=False` downgrades an unknown key from an error to a warning.
        """

        return serialization.registry_from_yaml(source, strict=strict)

    def to_mermaid(self, path: str | Path | None = None) -> str:
        """One entity-relationship diagram with every spec and every key."""

        return registry_to_mermaid(self.specs, path)


def _spec_files(paths: tuple[str | Path, ...]) -> list[Path]:
    files: list[Path] = []
    for given in paths:
        path = Path(given)
        if path.is_dir():
            for candidate in sorted(path.rglob("*")):
                if candidate.suffix.lower() not in (".py", ".yaml", ".yml"):
                    continue
                if any(
                    part.startswith((".", "__"))
                    for part in candidate.relative_to(path).parts
                ):
                    continue
                if candidate.name.startswith(("_", "test_")):
                    continue
                files.append(candidate)
        elif path.is_file():
            if path.suffix.lower() not in (".py", ".yaml", ".yml"):
                raise RegistryError(
                    f"don't know how to read specs from {path.suffix!r} files ({path})"
                )
            files.append(path)
        else:
            raise RegistryError(f"no such file or directory: {path}")
    return files


def declared_catspec(registry: Registry) -> CatSpec | None:
    """The category registry `registry` was declared with, if any -- what a
    registry file carries -- where `Registry.catspec()` merges one from the
    specs when none was declared."""
    return registry._categories
