"""``polspec`` command-line interface.

Two things a spec is useful for beyond Python code: turning existing data into
a starting declaration, and turning a declaration into a test that would have
caught this session's own round-trip bugs. Both are thin wrappers over
`FrameSpec` methods that already exist -- `from_dataframe`, `to_yaml`,
`to_python`, `generate`, `validate` -- so this module's job is argument
parsing and templating, not new behaviour.

    polspec schema infer orders.parquet -o orders.yaml
    polspec schema infer orders.parquet -o orders.py
    polspec schema infer orders.parquet -o -
    polspec schema new Orders -o orders.py
    polspec schema render orders.yaml --markdown -o orders.md
    polspec schema convert orders.yaml -o orders.py
    polspec test orders.yaml -o test_orders.py
    polspec validate orders.yaml orders.parquet --references Customers=customers.parquet
    polspec generate orders.yaml -n 1000 -o orders.parquet --seed 1
    polspec diff orders_v1.yaml orders_v2.yaml --markdown
    polspec drift orders.yaml orders.parquet --fail-on breaking

Internal: not part of the public API.
"""

from __future__ import annotations

import argparse
import sys

from polspec.cli._data import _cmd_generate, _cmd_validate
from polspec.cli._drift import _FAIL_ON, _cmd_diff, _cmd_drift
from polspec.cli._profiling import add_profile_flags
from polspec.cli._schema import (
    _cmd_schema_convert,
    _cmd_schema_infer,
    _cmd_schema_new,
    _cmd_schema_render,
)
from polspec.cli._sources import _add_key_flags
from polspec.cli._synthesize import add_synthesize_parser
from polspec.cli._test import _cmd_test
from polspec.compare import DriftOptions
from polspec.errors import PolspecError
from polspec.validation import SWITCHES

try:
    from importlib.metadata import version as _pkg_version

    _VERSION = _pkg_version("polspec")
except Exception:  # noqa: BLE001 - version detection must never break the CLI
    _VERSION = "unknown"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polspec",
        description=(
            "Generate a schema from data, a test from a schema, or check data "
            "against a schema."
        ),
    )
    parser.add_argument("--version", action="version", version=f"polspec {_VERSION}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # One builder per verb, in the order `--help` lists them.
    _add_schema_parser(subparsers)
    _add_test_parser(subparsers)
    _add_validate_parser(subparsers)
    _add_generate_parser(subparsers)
    add_synthesize_parser(subparsers)
    _add_diff_parser(subparsers)
    _add_drift_parser(subparsers)
    return parser


def _add_schema_parser(subparsers: argparse._SubParsersAction) -> None:
    """`polspec schema infer`, `new`, `render` and `convert`."""
    schema = subparsers.add_parser(
        "schema", help="Create, infer, document or convert a FrameSpec"
    )
    schema_sub = schema.add_subparsers(dest="schema_command", required=True)

    infer = schema_sub.add_parser(
        "infer", help="Profile a data file into a YAML schema"
    )
    infer.add_argument(
        "source",
        nargs="+",
        help=(
            "Path to a CSV, Parquet, NDJSON or IPC file; several are related "
            "tables, profiled into a registry with the foreign keys between them"
        ),
    )
    infer.add_argument(
        "-o",
        "--output",
        required=True,
        help=(
            "File to write: .yaml/.yml, or .py for a FrameSpec subclass (one per "
            "source, and a Registry, with several); '-' prints the YAML instead"
        ),
    )
    infer.add_argument("--name", help="Spec class name (default: derived from source)")
    add_profile_flags(infer)
    _add_key_flags(infer)
    infer.set_defaults(func=_cmd_schema_infer)

    new = schema_sub.add_parser("new", help="Write a blank FrameSpec to edit by hand")
    new.add_argument("name", help="Spec class name, e.g. Orders")
    new.add_argument("-o", "--output", required=True, help="Python file to write")
    new.set_defaults(func=_cmd_schema_new)

    render = schema_sub.add_parser(
        "render", help="Document a schema as Markdown, or draw it as a diagram"
    )
    _add_spec_source(render)
    form = render.add_mutually_exclusive_group()
    form.add_argument(
        "--markdown",
        action="store_true",
        help="A data dictionary, one section a spec (the default)",
    )
    form.add_argument(
        "--mermaid",
        action="store_true",
        help="A Mermaid entity-relationship diagram, with the keys between specs",
    )
    render.add_argument(
        "--choices",
        choices=("summary", "appendix", "full"),
        help=(
            "How --markdown shows a long list of choices: the first three and "
            "the count, the same with every value listed at the end, or every "
            "value in its cell (default: summary)"
        ),
    )
    render.add_argument(
        "-o",
        "--output",
        default="-",
        help="File to write (default: '-', which prints it)",
    )
    render.set_defaults(func=_cmd_schema_render)

    convert = schema_sub.add_parser(
        "convert", help="Rewrite a schema: YAML as Python, or Python as YAML"
    )
    _add_spec_source(convert)
    convert.add_argument(
        "-o",
        "--output",
        required=True,
        help=(
            "File to write: .yaml/.yml, or .py for a FrameSpec subclass each and, "
            "for several, a Registry; '-' prints the YAML instead"
        ),
    )
    convert.set_defaults(func=_cmd_schema_convert)


def _add_spec_source(parser: argparse.ArgumentParser) -> None:
    """What `schema render` and `schema convert` read."""
    parser.add_argument(
        "source",
        help=(
            "A .yaml/.yml spec or registry, a .py file defining specs, or a "
            "directory of them"
        ),
    )
    parser.add_argument(
        "--class",
        dest="cls",
        metavar="NAME",
        help="Only the spec of this name (default: every one)",
    )


def _add_test_parser(subparsers: argparse._SubParsersAction) -> None:
    """`polspec test`: a pytest round-trip test from a spec."""
    test = subparsers.add_parser(
        "test", help="Generate a pytest round-trip test from a schema"
    )
    test.add_argument("source", help="A .yaml/.yml spec, or a .py file defining one")
    test.add_argument("-o", "--output", required=True, help="Test file to write")
    test.add_argument(
        "--rows",
        type=int,
        default=500,
        metavar="N",
        help="Rows to generate (default: 500)",
    )
    test.add_argument(
        "--seed",
        type=int,
        help=(
            "Pin every frame to this seed (default: none -- each test's own, "
            "from the polspec_frames fixture and --polspec-seed)"
        ),
    )
    test.add_argument(
        "--no-cartesian",
        action="store_true",
        help="Skip the coverage-guaranteeing cartesian test",
    )
    test.add_argument(
        "--class",
        dest="cls",
        metavar="NAME",
        help="Generate a test for only this class (a .py source may define several)",
    )
    test.set_defaults(func=_cmd_test)


def _add_validate_parser(subparsers: argparse._SubParsersAction) -> None:
    """`polspec validate`: data against a spec."""
    validate = subparsers.add_parser(
        "validate", help="Check a data file against a schema"
    )
    validate.add_argument(
        "spec",
        help="A .yaml/.yml spec, or a .py file defining one; with --all, a directory",
    )
    validate.add_argument(
        "data",
        help=(
            "Path to a CSV, Parquet, NDJSON or IPC file; with --all, a directory "
            "of files named after the specs"
        ),
    )
    validate.add_argument(
        "--all",
        action="store_true",
        help=(
            "Every spec found under SPEC against DATA/<name>.<suffix>, each "
            "seeing the others as parents"
        ),
    )
    validate.add_argument(
        "--references",
        action="append",
        metavar="NAME=PATH",
        help=(
            "Parent data for a foreign key to another spec, as the spec's name "
            "and a data file; repeat for several"
        ),
    )
    validate.add_argument(
        "--class",
        dest="cls",
        metavar="NAME",
        help="Validate against only this class (a .py source may define several)",
    )
    validate.add_argument(
        "--allow-extra",
        action="store_true",
        help="Do not report columns the spec does not declare",
    )
    validate.add_argument(
        "--allow-missing",
        action="store_true",
        help="Do not report declared columns the data lacks",
    )
    validate.add_argument(
        "--strict-dtypes",
        action="store_true",
        help="Require exact dtypes rather than compatible ones",
    )
    validate.add_argument(
        "--fill-defaults",
        action="store_true",
        help=(
            "Fill each defaulted column's nulls with its default, and add it "
            "when absent, before checking; --output writes the filled rows"
        ),
    )
    validate.add_argument(
        "--skip",
        action="append",
        choices=SWITCHES,
        metavar="CHECK",
        help=(
            "Turn off one kind of check, as CHECK=False does in Python; "
            "repeat for several."
        ),
    )
    validate.add_argument(
        "--tolerate",
        action="append",
        metavar="[KEY=]SHARE",
        help=(
            "Accept findings up to SHARE of the rows (0.001, or 0.1%%): every "
            "finding, or those KEY names -- a finding code (nullability), a "
            "column (total), or both (total:bounds); repeat for several. A "
            "tolerated finding is reported and does not fail the data"
        ),
    )
    validate.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON instead of text",
    )
    validate.add_argument(
        "--output",
        metavar="PATH",
        help=(
            "Write the rows that passed, typed as the spec declares, to PATH "
            "(the format by its extension)"
        ),
    )
    validate.add_argument(
        "--failing",
        metavar="PATH",
        help="Write the rows that failed, with the finding each broke, to PATH",
    )
    validate.set_defaults(func=_cmd_validate)


def _add_generate_parser(subparsers: argparse._SubParsersAction) -> None:
    """`polspec generate`: a data file from a spec."""
    generate = subparsers.add_parser(
        "generate", help="Generate rows from a schema into a data file"
    )
    generate.add_argument(
        "spec",
        help="A .yaml/.yml spec, or a .py file defining one; with --all, a directory",
    )
    generate.add_argument(
        "--all",
        action="store_true",
        help=(
            "Every spec found under SPEC, parents first, to -o/--output as a "
            "directory of <name> files in --format"
        ),
    )
    generate.add_argument(
        "--format",
        default="parquet",
        metavar="EXT",
        help="With --all, the file format to write (default: parquet)",
    )
    generate.add_argument(
        "-n", "--rows", type=int, required=True, metavar="N", help="Rows to generate"
    )
    generate.add_argument(
        "-o",
        "--output",
        required=True,
        help="File to write; the extension picks the format (.parquet, .csv, ...)",
    )
    generate.add_argument("--seed", type=int, help="Generation seed (default: random)")
    generate.add_argument(
        "--method",
        choices=("random", "cartesian"),
        default="random",
        help="Sampling method (default: random)",
    )
    generate.add_argument(
        "--references",
        action="append",
        metavar="NAME=PATH",
        help="Parent data for a foreign key to another spec; repeat for several",
    )
    generate.add_argument(
        "--fixed",
        action="append",
        metavar="COLUMN=VALUE",
        help=(
            "Pin a column to one value in every row, read as its dtype; repeat "
            "for several (with --all, SPEC.COLUMN=VALUE)"
        ),
    )
    generate.add_argument(
        "--class",
        dest="cls",
        metavar="NAME",
        help="Generate from only this class (a .py source may define several)",
    )
    generate.set_defaults(func=_cmd_generate)


def _add_diff_parser(subparsers: argparse._SubParsersAction) -> None:
    """`polspec diff`: two declarations compared."""
    diff_parser = subparsers.add_parser(
        "diff", help="What changed between two schemas, and whether it breaks"
    )
    diff_parser.add_argument("old", help="The earlier spec: .yaml/.yml, or a .py file")
    diff_parser.add_argument("new", help="The later spec")
    diff_parser.add_argument(
        "--rename",
        action="append",
        metavar="OLD=NEW",
        help="A column renamed between the two; repeat for several",
    )
    _add_report_options(diff_parser)
    diff_parser.set_defaults(func=_cmd_diff)


def _add_drift_parser(subparsers: argparse._SubParsersAction) -> None:
    """`polspec drift`: data against its declaration."""
    drift_parser = subparsers.add_parser(
        "drift", help="How a data file has moved relative to its schema"
    )
    drift_parser.add_argument(
        "spec",
        help="A .yaml/.yml spec, or a .py file defining one; with --all, a directory",
    )
    drift_parser.add_argument(
        "data",
        help=(
            "Path to a CSV, Parquet, NDJSON or IPC file; with --all, a directory "
            "of files named after the specs"
        ),
    )
    drift_parser.add_argument(
        "--all",
        action="store_true",
        help="Every spec found under SPEC against DATA/<name>.<suffix>",
    )
    drift_parser.add_argument(
        "--sample",
        type=int,
        metavar="N",
        help="Measure a random sample of N rows (seeded, so the same every run)",
    )
    # Every DriftOptions field has a flag (a parity test holds this), and no
    # flag repeats a default: one not given leaves the option's own.
    drift_parser.add_argument(
        "--significance",
        type=float,
        metavar="P",
        help=(
            "How unlikely, were the spec right, a moved rate, frequency or "
            f"distribution must be to be reported (default: {_drift_default('significance')})"
        ),
    )
    drift_parser.add_argument(
        "--null-rate-tolerance",
        type=float,
        metavar="F",
        help=(
            "The smallest move of a null rate or NaN share worth reporting "
            f"(default: {_drift_default('null_rate_tolerance')})"
        ),
    )
    drift_parser.add_argument(
        "--frequency-tolerance",
        type=float,
        metavar="F",
        help=(
            "The smallest move of a weighted column's frequencies worth reporting, "
            f"as total variation (default: {_drift_default('frequency_tolerance')})"
        ),
    )
    drift_parser.add_argument(
        "--distribution-tolerance",
        type=float,
        metavar="F",
        help=(
            "The smallest move of a declared distribution worth reporting, as "
            f"the KS distance (default: {_drift_default('distribution_tolerance')})"
        ),
    )
    drift_parser.add_argument(
        "--skew-tolerance",
        type=float,
        metavar="F",
        help=(
            "The smallest move of a foreign key's skew worth reporting "
            f"(default: {_drift_default('skew_tolerance')})"
        ),
    )
    drift_parser.add_argument(
        "--no-unseen",
        action="store_true",
        help="Do not report declared values the data never holds",
    )
    drift_parser.add_argument(
        "--max-samples",
        type=int,
        metavar="N",
        help=(
            "Offending values to carry per finding "
            f"(default: {_drift_default('max_samples')})"
        ),
    )
    _add_report_options(drift_parser)
    drift_parser.set_defaults(func=_cmd_drift)


def _add_report_options(sub: argparse.ArgumentParser) -> None:
    """What `diff` and `drift` both take: the report's form and what fails."""
    output = sub.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="Print the report as JSON")
    output.add_argument(
        "--markdown",
        action="store_true",
        help="Print the report as Markdown, for a pull-request comment",
    )
    sub.add_argument(
        "--fail-on",
        choices=_FAIL_ON,
        default="breaking",
        help=(
            "Which findings make the exit status 1: breaking (default), any, or none."
        ),
    )
    sub.add_argument(
        "--strict-dtypes",
        action="store_true",
        help="A dtype change is breaking unless the dtypes are identical",
    )
    sub.add_argument(
        "--class",
        dest="cls",
        metavar="NAME",
        help="Use only this class (a .py source may define several)",
    )


def _drift_default(name: str) -> object:
    """A `DriftOptions` field's default, for a flag's help: said once, there."""
    return DriftOptions.__dataclass_fields__[name].default


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except PolspecError as exc:
        # The library's own complaints are the user's to fix, and their messages
        # already say how; a traceback would only bury that.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - top-level CLI error boundary
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
