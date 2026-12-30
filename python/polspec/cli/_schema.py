"""`polspec schema infer`, `new`, `render` and `convert`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from polspec import FrameSpec
from polspec.cli._files import _existing, _note_text, _read_data_file, _warnings_printed
from polspec.cli._profiling import profile_keywords
from polspec.cli._sources import _declared_keys, _refuse_related_flags, _tables
from polspec.cli._specs import (
    _class_name_from,
    _maybe_format,
    _registry_from,
    _require_identifier,
    _write_registry,
)
from polspec.errors import CliError, PolspecError
from polspec.registry import Registry, is_registry_file
from polspec.related import profile_all
from polspec.render import to_markdown, to_mermaid
from polspec.serialization import registry_to_yaml, to_python, to_yaml


def _cmd_schema_infer(args: argparse.Namespace) -> int:
    sources = [_existing(text) for text in args.source]
    if len(sources) > 1:
        return _infer_related(args, sources)
    _refuse_related_flags(args)
    source = sources[0]

    df = _read_data_file(source, args.sample, infer_dates=True)
    if df.height == 0:
        raise CliError(f"{source} has no rows to profile")

    name = args.name or _class_name_from(source.stem)
    _require_identifier(name, what="--name")

    with _warnings_printed():
        try:
            spec_cls = FrameSpec.from_dataframe(
                df,
                name=name,
                **profile_keywords(args),
            )
        except (ValueError, PolspecError) as exc:  # a name in --replace the file lacks
            raise CliError(str(exc)) from exc

    _note_text(spec_cls.spec)
    summary = (
        f"Inferred {len(spec_cls.spec.columns)} column(s) from "
        f"{df.height:,} row(s) of {source}"
    )
    if args.output == "-":
        # The spec is the output: YAML on stdout, everything else on stderr,
        # so `polspec schema infer data.csv -o - > spec.yaml` holds only it.
        with _warnings_printed():
            text = to_yaml(spec_cls.spec)
        sys.stdout.write(text)
        print(summary, file=sys.stderr)
        return 0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = spec_cls.to_python if output.suffix.lower() == ".py" else spec_cls.to_yaml
    with _warnings_printed():
        writer(output)
    _maybe_format(output)

    print(f"{summary} -> {output}")
    return 0


def _infer_related(args: argparse.Namespace, sources: list[Path]) -> int:
    """`schema infer` over several files: a registry, keys found between them."""
    if args.name:
        raise CliError(
            "--name names one spec; with several sources each is named after its file"
        )
    keys = _declared_keys(args)
    tables = _tables(sources)
    with _warnings_printed():
        try:
            registry = profile_all(tables, keys=keys, **profile_keywords(args))
        except (
            ValueError,
            PolspecError,
        ) as exc:  # a name in --replace no file has, an empty file
            raise CliError(str(exc)) from exc
    for name in registry:
        _note_text(registry[name])
    found = sum(len(registry[name].foreign_keys) for name in registry)
    summary = (
        f"Inferred {len(registry)} spec(s), with {found} foreign key(s) "
        f"between them, from {', '.join(str(s) for s in sources)}"
    )
    if args.output == "-":
        with _warnings_printed():
            text = registry_to_yaml(registry)
        sys.stdout.write(text)
        print(summary, file=sys.stderr)
        return 0
    output = Path(args.output)
    _write_registry(registry, output)
    print(f"{summary} -> {output}")
    return 0


_NEW_SPEC_TEMPLATE = '''"""Declares the {name} schema."""

import polars as pl
from polspec import FrameSpec


class {name}(FrameSpec):
    # Declare one ColSpec per column, in the order columns should appear.
    # Examples:
    #     id     = ColSpec(pl.Int64, bounds=(1, None), unique=True)
    #     status = ColSpec(pl.Enum(["NEW", "PAID", "SHIPPED"]))
    #     total  = ColSpec(pl.Float64, bounds=(0.0, None))
    pass
'''


def _cmd_schema_new(args: argparse.Namespace) -> int:
    _require_identifier(args.name, what="NAME")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_NEW_SPEC_TEMPLATE.format(name=args.name), encoding="utf-8")
    _maybe_format(output)
    print(f"Wrote a starter FrameSpec to {output}")
    return 0


def _picked(registry: Registry, class_name: str | None, source: Path) -> Registry:
    """`registry`, or the one spec of it `--class` names."""
    if class_name is None:
        return registry
    if class_name not in registry.names:
        raise CliError(
            f"no spec {class_name!r} in {source} (found: {', '.join(registry.names)})"
        )
    return Registry(registry[class_name])


def _cmd_schema_render(args: argparse.Namespace) -> int:
    """The specs under a source as a data dictionary or a diagram."""
    source = _existing(args.source, what="file or directory")
    if args.mermaid and args.choices is not None:
        raise CliError("--choices is how --markdown lists choices; drop --mermaid")
    registry = _picked(_registry_from(source), args.cls, source)
    if args.mermaid:
        # One alone draws as `to_mermaid` does, several with the keys between.
        specs = registry.specs
        text = to_mermaid(specs[0]) if len(specs) == 1 else registry.to_mermaid()
    else:
        mode = args.choices or "summary"
        text = "\n".join(to_markdown(spec, choices=mode) for spec in registry.specs)
    if args.output == "-":
        _print_document(text)
        return 0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"Rendered {len(registry.names)} spec(s) from {source} -> {output}")
    return 0


def _print_document(text: str) -> None:
    """`text` on stdout as UTF-8, whatever the console's own encoding: a
    choice may hold a character that Windows' cannot."""
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:
        sys.stdout.write(text)
        return
    sys.stdout.flush()
    buffer.write(text.encode("utf-8"))
    buffer.flush()


_SPEC_SUFFIXES = (".yaml", ".yml", ".py")


def _cmd_schema_convert(args: argparse.Namespace) -> int:
    """A spec or a registry written in the other language: YAML or Python."""
    source = _existing(args.source, what="file or directory")
    output = Path(args.output)
    printed = args.output == "-"
    if not printed:
        if output.suffix.lower() not in _SPEC_SUFFIXES:
            raise CliError(
                f"don't know how to write a spec as {output.suffix!r} ({output}). "
                f"Expected {', '.join(_SPEC_SUFFIXES)}, or '-' to print YAML"
            )
        if output.exists() and output.samefile(source):
            raise CliError(f"{output} is the source; write to another file")
    registry = _picked(_registry_from(source), args.cls, source)
    # One spec is a spec file, unless it came from a registry file as a whole.
    whole = args.cls is None and (
        len(registry.names) > 1
        or (
            source.is_file()
            and source.suffix.lower() != ".py"
            and is_registry_file(source)
        )
    )
    spec = registry.specs[0]
    if printed:
        with _warnings_printed():
            text = registry_to_yaml(registry) if whole else to_yaml(spec)
        _print_document(text)
        return 0
    if whole:
        _write_registry(registry, output)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with _warnings_printed():
            (to_python if output.suffix.lower() == ".py" else to_yaml)(spec, output)
        _maybe_format(output)
    print(f"Converted {len(registry.names)} spec(s) from {source} -> {output}")
    return 0
