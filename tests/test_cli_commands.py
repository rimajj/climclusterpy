"""Behaviour of the ``climclu`` command line: options, --config, --dry-run, errors."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import click
import numpy as np
import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

import climclusterpy.api as api
from climclusterpy.cli import app

runner = CliRunner()


def _all_commands():
    """(path, click.Command) for every leaf command of the app."""
    root = typer.main.get_command(app)
    out = []

    def walk(cmd, path):
        if isinstance(cmd, click.Group):
            for name, sub in cmd.commands.items():
                walk(sub, [*path, name])
        else:
            out.append((path, cmd))

    walk(root, [])
    return out


def _fake_create_result(**kwargs):
    return SimpleNamespace(
        cluster_files=["a.nc"],
        n_clusters=kwargs.get("n_clusters"),
        mode="euclidean",
        cell_selection="centroid",
        output_dir=kwargs.get("output_dir"),
        labels_csv="labels.csv",
        distributed_mapping_csv=None,
        id_mapping_csv="id.csv",
        compact_map_csv="compact.csv",
        patches_per_cell=250,
        cells_per_cluster=1,
    )


@pytest.fixture
def recorded_create(monkeypatch):
    calls = []

    def fake(climate_input, **kwargs):
        calls.append((climate_input, kwargs))
        return _fake_create_result(**kwargs)

    monkeypatch.setattr(api, "create_clusters", fake)
    return calls


# --------------------------------------------------------------------------- #
# help text
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("group", ["cluster", "supervision"])
def test_python_dash_m_lists_group_subcommands(group):
    """``python -m climclusterpy.cli <group> --help`` must see every subcommand."""
    proc = subprocess.run(
        [sys.executable, "-m", "climclusterpy.cli", group, "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "COLUMNS": "200"},
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    expected = {
        "cluster": ["hierarchical"],
        "supervision": ["koppen-geiger", "output", "ecoregions"],
    }[group]
    for name in expected:
        assert name in proc.stdout


def test_help_text_has_no_markup_or_internal_references():
    bad = [":func:", ":mod:", ":class:", "ADR", "research:", "paper 1", "not wired"]
    for path, cmd in _all_commands():
        texts = [cmd.help or ""] + [getattr(p, "help", "") or "" for p in cmd.params]
        for text in texts:
            for token in bad:
                assert token not in text, f"{' '.join(path)}: {token!r} in {text!r}"


def test_top_level_help_matches_documented_command_list():
    result = runner.invoke(app, ["--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    for cmd in [
        "version",
        "create-clusters",
        "create-regions",
        "reconstruct-grid",
        "cluster",
        "supervision",
    ]:
        assert cmd in result.stdout
    # The single-file reconstruction group went with the single-file API function.
    assert "reconstruct " not in result.stdout.replace("reconstruct-grid", "")
    assert "get-ts" not in result.stdout
    assert "analyze" not in result.stdout


def test_documented_commands_match_the_real_ones():
    """docs/src/reference/cli.rst documents exactly the commands the CLI has."""
    rst = os.path.join(os.path.dirname(__file__), "..", "docs", "src", "reference", "cli.rst")
    if not os.path.exists(rst):
        pytest.skip("docs tree not present")
    text = open(rst, encoding="utf-8").read()
    for path, _cmd in _all_commands():
        assert f"climclu {' '.join(path)}" in text, f"cli.rst does not document {path}"
    assert "climclu analyze" not in text
    assert "get-ts" not in text


# --------------------------------------------------------------------------- #
# create-clusters options
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("k", ["0", "-3"])
def test_n_clusters_must_be_positive(k, recorded_create):
    result = runner.invoke(app, ["create-clusters", "in", "-k", k])
    assert result.exit_code == 2
    assert not recorded_create


def test_create_clusters_forwards_every_option(recorded_create):
    result = runner.invoke(
        app,
        [
            "create-clusters",
            "indir",
            "-k",
            "5",
            "--locally-weighted",
            "--lmnn-mode",
            "lowrank",
            "--rank",
            "16",
            "--seed",
            "3",
            "--supervision-linkage",
            "complete",
            "--climate-variables",
            "tas, pr,spei",
            "--no-dominant-type",
            "-o",
            "outdir",
        ],
    )
    assert result.exit_code == 0, result.output
    (climate_input, kwargs) = recorded_create[0]
    assert climate_input == "indir"
    assert kwargs["n_clusters"] == 5
    assert kwargs["locally_weighted"] is True
    assert kwargs["lmnn_mode"] == "lowrank"
    assert kwargs["rank"] == 16
    assert kwargs["seed"] == 3
    assert kwargs["supervision_linkage"] == "complete"
    assert kwargs["climate_variables"] == ["tas", "pr", "spei"]
    assert kwargs["include_dominant_type"] is False
    assert kwargs["output_dir"] == "outdir"


def test_create_clusters_defaults_leave_library_defaults(recorded_create):
    result = runner.invoke(app, ["create-clusters", "indir", "-k", "5"])
    assert result.exit_code == 0, result.output
    kwargs = recorded_create[0][1]
    assert kwargs["climate_variables"] is None
    assert kwargs["rank"] is None
    assert kwargs["supervision_linkage"] == "complete"
    assert kwargs["lmnn_mode"] == "lowrank"
    assert kwargs["seed"] == 0


@pytest.mark.parametrize("args", [[], ["-k", "5", "--fraction", "0.01"]])
def test_create_clusters_needs_exactly_one_of_k_and_fraction(args, recorded_create):
    result = runner.invoke(app, ["create-clusters", "indir", *args])
    assert result.exit_code == 2
    assert "exactly one of --n-clusters and --fraction" in result.output
    assert not recorded_create


def test_create_clusters_forwards_fraction_and_write_fields(recorded_create):
    result = runner.invoke(
        app, ["create-clusters", "indir", "--fraction", "0.01", "--write-fields", "soil_code"]
    )
    assert result.exit_code == 0, result.output
    kwargs = recorded_create[0][1]
    assert kwargs["n_clusters"] is None
    assert kwargs["fraction"] == 0.01
    assert kwargs["write_fields"] == ["soil_code"]


@pytest.fixture
def recorded_regions(monkeypatch):
    calls = []

    def fake(climate_input, partition, **kwargs):
        calls.append((climate_input, partition, kwargs))
        result = _fake_create_result(n_clusters=674, **kwargs)
        result.diagnostics = {"partition_source": "labels CSV x.csv, column 'cluster_k674'"}
        return result

    monkeypatch.setattr(api, "create_regions", fake)
    return calls


def test_create_regions_forwards_every_option(recorded_regions):
    result = runner.invoke(
        app,
        [
            "create-regions",
            "indir",
            "deploy.csv",
            "--fraction",
            "0.01",
            "--cell-selection",
            "distributed",
            "--npatch",
            "25",
            "--cells-per-cluster",
            "25",
            "--seed",
            "1",
            "--write-fields",
            "soil_code",
            "--no-preload",
            "-o",
            "outdir",
        ],
    )
    assert result.exit_code == 0, result.output
    climate_input, partition, kwargs = recorded_regions[0]
    assert (climate_input, partition) == ("indir", "deploy.csv")
    assert kwargs["fraction"] == 0.01
    assert kwargs["column"] is None
    assert kwargs["cell_selection"] == "distributed"
    assert kwargs["cells_per_cluster"] == 25
    assert kwargs["seed"] == 1
    assert kwargs["write_fields"] == ["soil_code"]
    assert kwargs["output_dir"] == "outdir"
    assert "674 regions" in result.output
    assert "cluster_k674" in result.output


def test_create_regions_end_to_end(synthetic_paths, synthetic_dir, tmp_path):
    out = tmp_path / "regions"
    result = runner.invoke(
        app,
        [
            "create-regions",
            str(synthetic_dir),
            "koppen_geiger",
            "--cell-selection",
            "random",
            "--seed",
            "2",
            "--n-jobs",
            "1",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "climclusterpy_run.json").exists()


def test_unknown_lmnn_mode_is_a_usage_error(recorded_create):
    result = runner.invoke(app, ["create-clusters", "in", "-k", "3", "--lmnn-mode", "nope"])
    assert result.exit_code == 2
    assert not recorded_create


def test_with_alignment_flag_is_gone():
    result = runner.invoke(app, ["cluster", "hierarchical", "--with-alignment"])
    assert result.exit_code == 2  # "No such option"


# --------------------------------------------------------------------------- #
# --config
# --------------------------------------------------------------------------- #
def test_config_supplies_option_defaults(tmp_path, recorded_create):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "n_jobs: 2\n"
        "create-clusters:\n"
        "  n-clusters: 4\n"
        "  linkage: ward\n"
        "  climate_variables: [tas, pr]\n"
    )
    result = runner.invoke(app, ["create-clusters", "indir", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    kwargs = recorded_create[0][1]
    assert kwargs["n_clusters"] == 4
    assert kwargs["linkage_method"] == "ward"
    assert kwargs["n_jobs"] == 2
    assert kwargs["climate_variables"] == ["tas", "pr"]


def test_command_line_beats_config(tmp_path, recorded_create):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"create_clusters": {"n_clusters": 4}}))
    result = runner.invoke(app, ["create-clusters", "indir", "--config", str(cfg), "-k", "9"])
    assert result.exit_code == 0, result.output
    assert recorded_create[0][1]["n_clusters"] == 9


def test_config_refuses_unknown_keys(tmp_path, recorded_create):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("create-clusters:\n  n_clusters: 4\n  n_clsuters: 5\n")
    result = runner.invoke(app, ["create-clusters", "indir", "--config", str(cfg)])
    assert result.exit_code == 2, result.output
    assert "n_clsuters" in result.output
    assert not recorded_create
    cfg.write_text("n_clusters: 4\nseeed: 3\n")
    result = runner.invoke(app, ["create-clusters", "indir", "--config", str(cfg)])
    assert result.exit_code == 2 and "seeed" in result.output


def test_config_off_switch_sets_the_option_to_false(tmp_path, recorded_create):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("n_clusters: 4\neuclidean: true\n")
    result = runner.invoke(app, ["create-clusters", "indir", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    kwargs = recorded_create[0][1]
    assert kwargs["locally_weighted"] is False


def test_config_refuses_a_mapping_for_an_option(tmp_path, recorded_create):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("n_clusters: 4\nstatic:\n  soil: [soil.nc, categorical]\n")
    result = runner.invoke(app, ["create-clusters", "--config", str(cfg)])
    assert result.exit_code == 2, result.output
    assert "static" in result.output and "mapping" in result.output
    assert not recorded_create


def test_config_group_section_reaches_subcommand(tmp_path, monkeypatch):
    seen = {}

    def fake_cluster_matrix(features, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            n_clusters=kwargs["n_clusters"],
            mode="euclidean",
            to_frame=lambda: pd.DataFrame({"cluster_label": [0]}),
        )

    monkeypatch.setattr(api, "cluster_matrix", fake_cluster_matrix)
    features = tmp_path / "f.csv"
    pd.DataFrame({"a": [1.0, 2.0]}).to_csv(features, index=False)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("cluster:\n  n_clusters: 3\n  hierarchical:\n    standardize: true\n")
    result = runner.invoke(
        app, ["cluster", "hierarchical", "--features-csv", str(features), "--config", str(cfg)]
    )
    assert result.exit_code == 0, result.output
    assert seen["n_clusters"] == 3
    assert seen["standardize"] is True


def test_missing_config_file_is_a_usage_error(tmp_path, recorded_create):
    result = runner.invoke(
        app, ["create-clusters", "in", "-k", "2", "--config", str(tmp_path / "nope.yaml")]
    )
    assert result.exit_code == 2
    assert not recorded_create


# --------------------------------------------------------------------------- #
# --dry-run
# --------------------------------------------------------------------------- #
class _Report:
    def __init__(self, ok, problems=(), warnings=()):
        self.ok = ok
        self.problems = list(problems)
        self.warnings = list(warnings)

    def __str__(self):
        return f"REPORT ok={self.ok} problems={self.problems}"


@pytest.mark.parametrize("ok, code", [(True, 0), (False, 1)])
def test_dry_run_calls_check_inputs(monkeypatch, recorded_create, ok, code):
    calls = []

    def fake_check(climate_input=None, *, n_clusters=None, climate_variables=None, **inputs):
        assert inputs == {"climate": None, "static": None, "land_mask": None, "grid": None}
        calls.append((climate_input, n_clusters, climate_variables))
        return _Report(ok, problems=[] if ok else ["soil_code.nc missing"])

    monkeypatch.setattr(api, "check_inputs", fake_check, raising=False)
    checked = []
    monkeypatch.setattr(api, "_check_arguments_only", lambda f, **kw: checked.append(kw))
    result = runner.invoke(
        app,
        [
            "create-clusters",
            "indir",
            "-k",
            "3",
            "--dry-run",
            "--climate-variables",
            "tas,pr",
        ],
    )
    assert result.exit_code == code, result.output
    assert calls == [("indir", 3, ["tas", "pr"])]
    assert checked and checked[0]["n_clusters"] == 3, "dry-run checks the arguments too"
    assert "REPORT ok=" in result.stdout
    assert not recorded_create, "dry-run must not cluster"


def test_building_block_dry_run_checks_files(tmp_path):
    features = tmp_path / "f.csv"
    features.write_text("a\n1\n")
    ok = runner.invoke(
        app, ["supervision", "koppen-geiger", "--features-csv", str(features), "--dry-run"]
    )
    assert ok.exit_code == 0, ok.output
    missing = runner.invoke(
        app,
        ["supervision", "koppen-geiger", "--features-csv", str(tmp_path / "x.csv"), "--dry-run"],
    )
    assert missing.exit_code == 1
    assert "x.csv" in missing.stdout


# --------------------------------------------------------------------------- #
# error reporting
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("exc", [ValueError, FileNotFoundError, ImportError, TypeError])
def test_library_error_is_one_line(monkeypatch, exc):
    def boom(*a, **k):
        raise exc("something is wrong with the input")

    monkeypatch.setattr(api, "create_clusters", boom)
    result = runner.invoke(app, ["create-clusters", "indir", "-k", "3"])
    assert result.exit_code == 2
    assert result.stderr.strip() == "Error: something is wrong with the input"
    assert "Traceback" not in result.output


def test_debug_flag_keeps_the_traceback(monkeypatch):
    def boom(*a, **k):
        raise ValueError("bad")

    monkeypatch.setattr(api, "create_clusters", boom)
    result = runner.invoke(app, ["--debug", "create-clusters", "indir", "-k", "3"])
    assert isinstance(result.exception, ValueError)

    monkeypatch.setenv("CLIMCLUSTERPY_DEBUG", "1")
    result = runner.invoke(app, ["create-clusters", "indir", "-k", "3"])
    assert isinstance(result.exception, ValueError)


def test_app_does_not_show_locals():
    assert app.pretty_exceptions_show_locals is False


# --------------------------------------------------------------------------- #
# reconstruct-grid
# --------------------------------------------------------------------------- #
@pytest.fixture
def recorded_reconstruct(monkeypatch):
    calls = {}

    def fake_load(output_dir):
        calls["load"] = output_dir
        return SimpleNamespace(n_clusters=5, output_dir=output_dir)

    def fake_reconstruct(model_output, clusters=None, **kwargs):
        calls["reconstruct"] = (model_output, clusters, kwargs)
        return SimpleNamespace(files={model_output: "out/recon.nc"})

    monkeypatch.setattr(api, "load_clusters", fake_load, raising=False)
    monkeypatch.setattr(api, "reconstruct_original_grid", fake_reconstruct)
    return calls


def test_reconstruct_grid_from_clusters_dir_alone(recorded_reconstruct):
    result = runner.invoke(app, ["reconstruct-grid", "vegc.nc", "--clusters-dir", "cdir"])
    assert result.exit_code == 0, result.output
    assert recorded_reconstruct["load"] == "cdir"
    model_output, clusters, kwargs = recorded_reconstruct["reconstruct"]
    assert model_output == "vegc.nc"
    assert clusters.n_clusters == 5
    assert kwargs["aggregate"] == "mean"
    assert "recon.nc" in result.stdout


def test_reconstruct_grid_checks_k_against_the_directory(recorded_reconstruct):
    result = runner.invoke(
        app, ["reconstruct-grid", "vegc.nc", "--clusters-dir", "cdir", "-k", "7"]
    )
    assert result.exit_code == 2
    assert "5 clusters" in result.stderr
    assert "reconstruct" not in recorded_reconstruct


def test_reconstruct_grid_json_route_needs_k(tmp_path):
    cfg = tmp_path / "inputs.json"
    cfg.write_text("{}")
    result = runner.invoke(
        app,
        [
            "reconstruct-grid",
            "vegc.nc",
            "--clusters-dir",
            str(tmp_path),
            "--input-config",
            str(cfg),
        ],
    )
    assert result.exit_code == 2
    assert "-k" in result.stderr


# --------------------------------------------------------------------------- #
# end to end on tiny synthetic data (core dependencies only)
# --------------------------------------------------------------------------- #
def test_create_clusters_end_to_end(synthetic_paths, synthetic_dir, tmp_path):
    out = tmp_path / "clusters"
    result = runner.invoke(
        app,
        [
            "create-clusters",
            synthetic_dir,
            "-k",
            "4",
            "-o",
            str(out),
            "--n-jobs",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "for 4 clusters" in result.stdout
    assert os.path.exists(out / "cluster_labels_with_coords_nr_of_clusters_4.csv")


def test_cluster_hierarchical_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(30, 3)), columns=["f1", "f2", "f3"])
    df.insert(0, "cell_id", np.arange(30))
    features = tmp_path / "features.csv"
    df.to_csv(features, index=False)
    out = tmp_path / "labels.csv"
    result = runner.invoke(
        app,
        [
            "cluster",
            "hierarchical",
            "--features-csv",
            str(features),
            "-k",
            "3",
            "--standardize",
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    labels = pd.read_csv(out)
    assert labels["cluster_label"].nunique() == 3


@pytest.mark.roundtrip
def test_create_then_reconstruct_grid_from_clusters_dir(lake_dir, tmp_path):
    """The two headline commands chain through the output directory alone."""
    xr = pytest.importorskip("xarray")
    out = tmp_path / "clusters"
    made = runner.invoke(
        app,
        [
            *["create-clusters", lake_dir, "-k", "5", "-o", str(out)],
            *["--n-jobs", "1"],
        ],
    )
    assert made.exit_code == 0, made.output

    # Stand in for the vegetation model: one distinct value per cluster.
    (reduced,) = sorted(out.rglob("temperature_5_clusters*.nc"))
    with xr.open_dataset(reduced) as ds:
        label_grid = ds["cluster_label"].load()
    values = np.full(label_grid.shape, np.nan, dtype="float32")
    finite = np.isfinite(label_grid.values) & (label_grid.values >= 0)
    values[finite] = label_grid.values[finite] * 100.0
    run_output = tmp_path / "vegc_model_run.nc"
    xr.Dataset(
        {"vegc": (("time", "lat", "lon"), np.broadcast_to(values, (2, *values.shape)))},
        coords={
            "time": np.arange(2),
            "lat": label_grid["latitude"].values,
            "lon": label_grid["longitude"].values,
        },
    ).to_netcdf(run_output)

    rebuilt = runner.invoke(
        app, ["reconstruct-grid", str(run_output), "--clusters-dir", str(out), "-k", "5"]
    )
    assert rebuilt.exit_code == 0, rebuilt.output
    written = rebuilt.stdout.strip().splitlines()[-1].split(" -> ")[-1]
    labels = pd.read_csv(out / "cluster_labels_with_coords_nr_of_clusters_5.csv")
    with xr.open_dataset(written) as ds:
        recon = ds["vegc"].load()
    # Cell by cell: every original cell holds the value of its own cluster, and the cells that
    # are not land (corner and lake) hold nothing.
    lat_name = next(n for n in ("latitude", "lat") if n in recon.dims)
    lon_name = next(n for n in ("longitude", "lon") if n in recon.dims)
    field = recon.isel(time=0) if "time" in recon.dims else recon
    seen = np.zeros(field.shape, dtype=bool)
    for row in labels.itertuples():
        cell = field.sel({lat_name: row.latitude, lon_name: row.longitude}, method="nearest")
        assert float(cell) == float(row.cluster_label) * 100.0, f"cell {row.cell_id}"
        i = int(np.abs(field[lat_name].values - row.latitude).argmin())
        j = int(np.abs(field[lon_name].values - row.longitude).argmin())
        seen[i, j] = True
    assert (~seen).any()
    assert np.isnan(field.values[~seen]).all()


# --------------------------------------------------------------------------- #
# the input described directly (--climate / --static / --land-mask / --grid)
# --------------------------------------------------------------------------- #
def test_create_clusters_forwards_the_input_options(recorded_create):
    result = runner.invoke(
        app,
        [
            "create-clusters",
            "--climate",
            "temperature=tas.nc",
            "--climate",
            "pr=/data/pr.nc",
            "--static",
            "soil=soil.nc:categorical",
            "--static",
            "elevation=C:/dem.nc:continuous",
            "--grid",
            "cells.csv",
            "-k",
            "5",
        ],
    )
    assert result.exit_code == 0, result.output
    climate_input, kwargs = recorded_create[0]
    assert climate_input is None
    assert kwargs["climate"] == {"temperature": "tas.nc", "pr": "/data/pr.nc"}
    assert kwargs["static"] == {
        "soil": ("soil.nc", "categorical"),
        "elevation": ("C:/dem.nc", "continuous"),
    }
    assert kwargs["grid"] == "cells.csv"
    assert kwargs["land_mask"] is None


@pytest.mark.parametrize(
    "option, value",
    [("--climate", "tas.nc"), ("--static", "soil=soil.nc"), ("--static", "soil=soil.nc:class")],
)
def test_malformed_input_options_are_refused(option, value, recorded_create):
    result = runner.invoke(
        app, ["create-clusters", "--climate", "t=tas.nc", option, value, "-k", "5"]
    )
    assert result.exit_code == 2
    assert not recorded_create


def test_create_regions_with_climate_takes_the_map_as_its_only_argument(recorded_regions):
    result = runner.invoke(
        app, ["create-regions", "--climate", "temperature=tas.nc", "koppen_geiger"]
    )
    assert result.exit_code == 0, result.output
    climate_input, partition, kwargs = recorded_regions[0]
    assert climate_input is None
    assert partition == "koppen_geiger"
    assert kwargs["climate"] == {"temperature": "tas.nc"}


def test_create_clusters_end_to_end_with_climate_options(synthetic_paths, tmp_path):
    out = tmp_path / "direct"
    result = runner.invoke(
        app,
        [
            "create-clusters",
            "--climate",
            f"temperature={synthetic_paths.temperature}",
            "--climate",
            f"precipitation={synthetic_paths.precipitation}",
            "--static",
            f"soil={synthetic_paths.soil_code}:categorical",
            "-k",
            "3",
            "--n-jobs",
            "1",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "climclusterpy_run.json").exists()
    assert any(p.name.startswith("soil_3_clusters") for p in out.iterdir())


def test_dry_run_refuses_what_the_run_would_refuse(tmp_path):
    """A command line rejected without --dry-run is rejected with it (finding 3.28)."""
    result = runner.invoke(
        app,
        ["create-clusters", str(tmp_path), "-k", "3", "--lmnn-k", "5", "--dry-run"],
    )
    assert result.exit_code != 0
    assert "lmnn_k has no effect" in result.output
