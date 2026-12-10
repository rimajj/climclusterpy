"""Arguments renamed in 0.8.0 so that one concept has one name (AI-assisted review,
section "One concept, several names"). The former names keep working for now, with a
DeprecationWarning that names the new one; giving both is an error."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import climclusterpy.api as api
from climclusterpy import compute_supervision
from climclusterpy._compat import renamed_arguments
from climclusterpy.cli import app
from climclusterpy.grid import (
    build_reduced_grid,
    reconstruct_from_distributed,
    reconstruct_output_netcdf,
)
from climclusterpy.grid.build import create_cluster_nc_files, create_netcdf_from_dataset
from climclusterpy.timeseries import extract_distributed_cells
from climclusterpy.timeseries.distributed import draw_distributed_cells

#: (function, former name, new name) -- the complete list of renames.
RENAMES = [
    (compute_supervision, "kind", "source"),
    (compute_supervision, "features_df", "features"),
    (compute_supervision, "force_recompute", "overwrite"),
    (compute_supervision, "n_clusters", "supervision_granularity"),
    (compute_supervision, "linkage_method", "supervision_linkage"),
    (build_reduced_grid, "id_mapping_file", "id_mapping_csv"),
    (create_cluster_nc_files, "id_mapping_file", "id_mapping_csv"),
    (create_netcdf_from_dataset, "id_mapping_file", "id_mapping_csv"),
    (reconstruct_output_netcdf, "latrow_map_csv", "compact_map_csv"),
    (reconstruct_from_distributed, "distributed_mapping_file", "distributed_mapping_csv"),
    (extract_distributed_cells, "npatch", "cells_per_cluster"),
    (draw_distributed_cells, "npatch", "cells_per_cluster"),
]


@pytest.mark.parametrize(
    ("function", "old", "new"), RENAMES, ids=lambda v: getattr(v, "__name__", v)
)
def test_new_name_in_signature_and_old_name_accepted(function, old, new):
    params = inspect.signature(function).parameters
    assert new in params
    assert old not in params
    assert function.__renamed_arguments__[old] == new


def test_decorator_warns_names_the_new_argument_and_refuses_both():
    @renamed_arguments(old="new")
    def f(*, new=None):
        return new

    with pytest.warns(DeprecationWarning, match=r"f\(old=\.\.\.\) is deprecated.*use new="):
        assert f(old=3) == 3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f(old=1)
    assert caught[0].filename == __file__  # points at the caller, not at the wrapper
    with pytest.raises(TypeError, match="got both new= and its deprecated former name old="):
        f(old=1, new=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert f(new=5) == 5


def test_compute_supervision_old_names_give_the_same_result(
    synthetic_monthly_climatology, tmp_path
):
    new = compute_supervision(
        "koppen_geiger", features=synthetic_monthly_climatology, output_dir=str(tmp_path / "a")
    )
    with pytest.warns(DeprecationWarning) as record:
        old = compute_supervision(
            kind="koppen_geiger",
            features_df=synthetic_monthly_climatology,
            output_dir=str(tmp_path / "b"),
        )
    messages = " ".join(str(w.message) for w in record)
    assert "use source=" in messages and "use features=" in messages
    pd.testing.assert_frame_equal(new.labels, old.labels)


def test_compute_supervision_old_trait_names_give_the_same_result(tmp_path):
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({"cell_id": np.arange(n), "a": rng.normal(size=n), "b": rng.normal(size=n)})
    common = {
        "cell_ids": df["cell_id"],
        "latitudes": np.zeros(n),
        "longitudes": np.arange(n, dtype=float),
        "continuous_cols": ["a", "b"],
    }
    new = compute_supervision(
        "output",
        features=df,
        supervision_granularity=4,
        supervision_linkage="average",
        overwrite=True,
        output_dir=str(tmp_path / "a"),
        **common,
    )
    with pytest.warns(DeprecationWarning, match="supervision_granularity"):
        old = compute_supervision(
            "output",
            features_df=df,
            n_clusters=4,
            linkage_method="average",
            force_recompute=True,
            output_dir=str(tmp_path / "b"),
            **common,
        )
    np.testing.assert_array_equal(new.labels["cluster_label"], old.labels["cluster_label"])
    with pytest.raises(TypeError, match="got both"):
        compute_supervision("output", features=df, features_df=df, **common)


# ----------------------------------------------------------------------------- command line
runner = CliRunner()


def _capture_supervision(monkeypatch):
    calls = []

    def fake(source, **kwargs):
        calls.append({"source": source, **kwargs})
        return type("R", (), {"n_classes": 3, "labels_csv": "x.csv"})()

    monkeypatch.setattr(api, "compute_supervision", fake)
    return calls


def test_cli_supervision_output_former_option_names(monkeypatch, tmp_path):
    csv = tmp_path / "traits.csv"
    pd.DataFrame({"cell_id": [0, 1], "latitude": [0, 0], "longitude": [0, 1], "a": [1, 2]}).to_csv(
        csv, index=False
    )
    calls = _capture_supervision(monkeypatch)
    base = ["supervision", "output", "--features-csv", str(csv), "--continuous-cols", "a"]
    new = runner.invoke(
        app, [*base, "--supervision-granularity", "3", "--supervision-linkage", "ward"]
    )
    assert new.exit_code == 0, new.output
    old = runner.invoke(app, [*base, "-k", "3", "--linkage", "ward"])
    assert old.exit_code == 0, old.output
    assert "--n-clusters is deprecated" in old.output
    assert "--linkage is deprecated" in old.output
    plain = [
        {
            k: v
            for k, v in c.items()
            if k in ("supervision_granularity", "supervision_linkage", "overwrite")
        }
        for c in calls
    ]
    assert plain[0] == plain[1]
    assert calls[0]["supervision_granularity"] == 3
    assert calls[0]["supervision_linkage"] == "ward"
    both = runner.invoke(app, [*base, "-k", "3", "--supervision-granularity", "3"])
    assert both.exit_code == 2
    missing = runner.invoke(app, base)
    assert missing.exit_code == 2 and "--supervision-granularity" in missing.output


def test_cli_supervision_ecoregions_former_option_names(monkeypatch, tmp_path):
    import climclusterpy.cli as cli

    calls = _capture_supervision(monkeypatch)
    monkeypatch.setattr(cli, "_registry_from_input_config", lambda path: "registry")
    base = ["supervision", "ecoregions", "--input-config", "in.json"]
    new = runner.invoke(
        app,
        [
            *base,
            "--ecoregions-shapefile",
            "eco.shp",
            "--ecoregion-id-column",
            "ID",
            "--ecoregion-min-cells",
            "4",
            "--overwrite",
        ],
    )
    assert new.exit_code == 0, new.output
    old = runner.invoke(
        app,
        [*base, "--shapefile", "eco.shp", "--id-column", "ID", "--min-cells", "4", "--overwrite"],
    )
    assert old.exit_code == 0, old.output
    for flag in ("--shapefile", "--id-column", "--min-cells"):
        assert f"{flag} is deprecated" in old.output
    assert calls[0] == calls[1]
    assert calls[0]["ecoregions_shapefile"] == "eco.shp"
    assert calls[0]["ecoregion_min_cells"] == 4
    assert calls[0]["overwrite"] is True
    defaults = runner.invoke(app, [*base, "--ecoregions-shapefile", "eco.shp"])
    assert defaults.exit_code == 0, defaults.output
    assert calls[2]["ecoregion_id_column"] == "ECO_ID"
    assert calls[2]["ecoregion_min_cells"] == 10
    assert calls[2]["overwrite"] is False
