"""`polspec schema new`, `infer`, `render` and `convert`."""

import polars as pl
import pytest
from helpers import run_cli, spec_for
from polspec import (
    ColSpec,
    ForeignKey,
    FrameSpec,
    Registry,
    TableSpec,
    from_yaml,
    to_markdown,
    to_mermaid,
    to_yaml,
)

# ---------------------------------------------------------------------------
# schema new
# ---------------------------------------------------------------------------


def test_schema_new_writes_a_loadable_spec(tmp_path):
    out = tmp_path / "orders.py"
    assert run_cli("schema", "new", "Orders", "-o", out) == 0

    namespace: dict = {}
    exec(compile(out.read_text(encoding="utf-8"), str(out), "exec"), namespace)
    assert issubclass(namespace["Orders"], FrameSpec)


def test_schema_new_rejects_invalid_identifier(tmp_path, capsys):
    assert run_cli("schema", "new", "not valid", "-o", tmp_path / "x.py") == 1
    assert "error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# schema infer
# ---------------------------------------------------------------------------


def test_schema_infer_produces_a_generatable_spec(sample_data, tmp_path):
    out = tmp_path / "orders.yaml"
    assert run_cli("schema", "infer", sample_data, "-o", out) == 0
    assert out.exists()

    spec_cls = FrameSpec.from_yaml(out)
    df = spec_cls.generate(50, seed=1)
    spec_cls.validate(df)
    assert set(df.columns) == {"order_id", "status", "total"}


def test_schema_infer_to_a_dash_prints_the_yaml_and_only_it(
    sample_data, tmp_path, capsys
):
    out = tmp_path / "orders.yaml"
    run_cli("schema", "infer", sample_data, "-o", out)
    written = out.read_text(encoding="utf-8")
    capsys.readouterr()

    assert run_cli("schema", "infer", sample_data, "-o", "-") == 0
    printed = capsys.readouterr()
    assert printed.out == written
    assert "Inferred 3 column(s)" in printed.err
    assert not (tmp_path / "-").exists()


def test_schema_infer_custom_name(sample_data, tmp_path):
    out = tmp_path / "orders.yaml"
    run_cli("schema", "infer", sample_data, "-o", out, "--name", "MyOrders")
    assert "name: MyOrders" in out.read_text(encoding="utf-8")


def test_schema_infer_missing_file(tmp_path, capsys):
    assert (
        run_cli("schema", "infer", tmp_path / "nope.csv", "-o", tmp_path / "x.yaml")
        == 1
    )
    assert "no such file" in capsys.readouterr().err


def test_schema_infer_unsupported_extension(tmp_path, capsys):
    bad = tmp_path / "data.xlsx"
    bad.write_text("not real data")
    assert run_cli("schema", "infer", bad, "-o", tmp_path / "x.yaml") == 1
    assert "don't know how to read" in capsys.readouterr().err


def test_schema_infer_samples_rows_from_the_whole_file(sample_data, tmp_path):
    """`--sample 10` used to read the first ten rows: order_id 1..10 of a
    file holding 1..200, so the spec rejected the rest. A sample is drawn
    from the whole file now -- seeded, so the spec is the same every run."""
    first, second = tmp_path / "first.yaml", tmp_path / "second.yaml"
    for out in (first, second):
        assert run_cli("schema", "infer", sample_data, "-o", out, "--sample", "10") == 0
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
    bounds = FrameSpec.from_yaml(first).spec.columns["order_id"].bounds
    assert bounds.max - bounds.min > 50  # ten rows from 1..200, not 1..10


def test_drift_samples_rows_from_the_whole_file(tmp_path):
    """A file sorted by amount: its head is a moved distribution, the whole
    file is not."""
    spec_cls = spec_for(
        ColSpec(
            pl.Float64,
            bounds=(0, 100),
            distribution="normal",
            distribution_params={"mean": 50, "std": 10},
        )
    )
    data = tmp_path / "sorted.parquet"
    spec_cls.generate(20_000, seed=1).sort("c").write_parquet(data)
    spec = tmp_path / "spec.yaml"
    spec_cls.to_yaml(spec)
    assert run_cli("drift", spec, data, "--sample", "2000", "--fail-on", "any") == 0


def test_a_sample_must_be_a_positive_row_count(sample_data, tmp_path, capsys):
    assert (
        run_cli(
            "schema", "infer", sample_data, "-o", tmp_path / "x.yaml", "--sample", "0"
        )
        == 1
    )
    assert "sample must be a positive row count" in capsys.readouterr().err


def test_schema_infer_py_output_produces_a_generatable_spec(sample_data, tmp_path):
    out = tmp_path / "orders.py"
    assert run_cli("schema", "infer", sample_data, "-o", out) == 0
    assert out.exists()

    namespace: dict = {}
    exec(compile(out.read_text(encoding="utf-8"), str(out), "exec"), namespace)
    spec_cls = namespace["Orders"]
    df = spec_cls.generate(50, seed=1)
    spec_cls.validate(df)
    assert set(df.columns) == {"order_id", "status", "total"}


def test_schema_infer_py_output_is_ruff_formatted(sample_data, tmp_path):
    out = tmp_path / "orders.py"
    run_cli("schema", "infer", sample_data, "-o", out)
    text = out.read_text(encoding="utf-8")
    assert "class Orders(FrameSpec):" in text
    assert "__columns__ = {" in text


# ---------------------------------------------------------------------------
# schema render and schema convert
# ---------------------------------------------------------------------------


def _shop() -> Registry:
    """Two specs, a key between them, and a choice past Windows' code page."""
    customers = TableSpec(
        "Customers",
        {"id": ColSpec(pl.Int64, bounds=(1, 99), unique=True)},
        description="Everyone who has ordered.",
    )
    orders = TableSpec(
        "Orders",
        {
            "customer_id": ColSpec(pl.Int64, bounds=(1, 99)),
            "paid_in": ColSpec(
                pl.Enum, choices=["\u20ac", "\u00a3", "$", "\u00a5", "\u20bf"]
            ),
        },
        foreign_keys=[
            ForeignKey(
                "customer_id", references="Customers", ref_columns="id", skew=1.0
            )
        ],
    )
    return Registry(customers, orders)


@pytest.fixture
def shop_file(tmp_path):
    path = tmp_path / "shop.yaml"
    _shop().to_yaml(path)
    return path


def test_schema_render_prints_markdown_a_section_a_spec(shop_file, capsysbinary):
    assert run_cli("schema", "render", shop_file) == 0
    printed = capsysbinary.readouterr().out.decode("utf-8")
    assert printed == "\n".join(to_markdown(spec) for spec in _shop().specs)
    assert run_cli("schema", "render", shop_file, "--markdown") == 0
    assert capsysbinary.readouterr().out.decode("utf-8") == printed


def test_schema_render_draws_every_spec_and_the_keys_between(shop_file, tmp_path):
    out = tmp_path / "docs" / "shop.mmd"
    assert run_cli("schema", "render", shop_file, "--mermaid", "-o", out) == 0
    assert out.read_text(encoding="utf-8") == _shop().to_mermaid()


def test_schema_render_takes_one_spec_of_several(shop_file, tmp_path):
    out = tmp_path / "orders.md"
    given = ("schema", "render", shop_file, "--class", "Orders", "-o", out)
    orders = _shop()["Orders"]
    for mode in ("summary", "appendix", "full"):
        assert run_cli(*given, "--choices", mode) == 0
        assert out.read_text(encoding="utf-8") == to_markdown(orders, choices=mode)
    assert run_cli(*given, "--mermaid") == 0
    assert out.read_text(encoding="utf-8") == to_mermaid(orders)


def test_schema_render_reads_a_directory(tmp_path, capsys):
    folder = tmp_path / "specs"
    for spec in _shop().specs:
        to_yaml(spec, folder / f"{spec.name}.yaml")
    assert run_cli("schema", "render", folder, "--mermaid") == 0
    assert capsys.readouterr().out == _shop().to_mermaid()


def _same_specs(got: Registry, wanted: Registry) -> None:
    assert sorted(got.names) == sorted(wanted.names)
    for name in wanted.names:
        assert got[name] == wanted[name]


def test_schema_convert_goes_to_python_and_back(shop_file, tmp_path, capsys):
    module, back = tmp_path / "shop.py", tmp_path / "back.yaml"
    assert run_cli("schema", "convert", shop_file, "-o", module) == 0
    assert "Converted 2 spec(s)" in capsys.readouterr().out
    _same_specs(Registry.discover(module), _shop())
    assert run_cli("schema", "convert", module, "-o", back) == 0
    _same_specs(Registry.from_yaml(back), _shop())


def test_schema_convert_writes_one_spec_as_a_spec_file(shop_file, tmp_path):
    one, module = tmp_path / "orders.yaml", tmp_path / "orders.py"
    orders = _shop()["Orders"]
    assert run_cli("schema", "convert", shop_file, "--class", "Orders", "-o", one) == 0
    assert from_yaml(one) == orders
    assert run_cli("schema", "convert", one, "-o", module) == 0
    assert "Registry" not in module.read_text(encoding="utf-8")
    _same_specs(Registry.discover(module), Registry(orders))


def test_schema_convert_keeps_a_registry_file_of_one_spec_a_registry(tmp_path):
    source, out = tmp_path / "a.yaml", tmp_path / "b.yaml"
    Registry(_shop()["Customers"]).to_yaml(source)
    assert run_cli("schema", "convert", source, "-o", out) == 0
    assert Registry.from_yaml(out).names == ("Customers",)


def test_schema_convert_to_a_dash_prints_the_yaml_and_only_it(shop_file, capsysbinary):
    assert run_cli("schema", "convert", shop_file, "-o", "-") == 0
    printed = capsysbinary.readouterr()
    assert printed.out.decode("utf-8") == _shop().to_yaml()
    assert printed.err == b""


def test_schema_convert_says_what_yaml_cannot_hold(tmp_path, capsys):
    source = tmp_path / "raw.py"
    source.write_text(
        "import polars as pl\n"
        "from polspec import Check, ColSpec, FrameSpec\n"
        "class Raw(FrameSpec):\n"
        "    a = ColSpec(pl.Int64)\n"
        "    __checks__ = [Check(pl.col('a').cum_sum() > 0, name='raw')]\n",
        encoding="utf-8",
    )
    assert run_cli("schema", "convert", source, "-o", tmp_path / "raw.yaml") == 0
    assert "warning: Raw declares 1 __checks__" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("convert", "shop.yaml", "-o", "shop.yaml"), "is the source"),
        (("convert", "shop.yaml", "-o", "shop.json"), "don't know how to write"),
        (("convert", "shop.yaml", "--class", "Nope", "-o", "x.py"), "no spec 'Nope'"),
        (("convert", "gone.yaml", "-o", "x.py"), "no such file or directory"),
        (("render", "shop.yaml", "--class", "Nope"), "no spec 'Nope'"),
        (("render", "shop.yaml", "--mermaid", "--choices", "full"), "drop --mermaid"),
    ],
)
def test_schema_render_and_convert_refuse_by_name(
    args, message, shop_file, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    before = shop_file.read_bytes()
    assert run_cli("schema", *args) == 1
    assert message in capsys.readouterr().err
    assert shop_file.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["shop.yaml"]
