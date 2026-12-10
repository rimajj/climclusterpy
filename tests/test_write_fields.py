"""``write_fields=``: build the reduced grid but write only some of the input fields.

For a model that reads its own inputs from the original files through the mapping, only the grid
is needed, and with the distributed cell choice writing the daily climate was nearly all the cost.
Pinned here: only the named fields are written, the mapping is the same as a full build's, the
distributed choice then reads no climate at all, and an unknown name fails before any work.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from climclusterpy import create_clusters, create_regions


def _written(result):
    return sorted(
        k
        for k, p in result.netcdf_files.items()
        if not k.startswith("__") and str(p).endswith(".nc")
    )


def _distributed(inp, tmp_path, name, **kw):
    return create_regions(
        inp,
        "koppen_geiger",
        cell_selection="distributed",
        npatch=4,
        cells_per_cluster=4,
        seed=3,
        n_jobs=1,
        output_dir=str(tmp_path / name),
        **kw,
    )


def test_distributed_grid_only_reads_no_climate(
    synthetic_paths, synthetic_dir, tmp_path, monkeypatch
):
    import climclusterpy.timeseries.distributed as dist

    seen = {}
    real = dist.extract_distributed_cells

    def spy(clusters, df_labels, climate, *a, **k):
        seen["climate"] = sorted(climate)
        return real(clusters, df_labels, climate, *a, **k)

    monkeypatch.setattr(dist, "extract_distributed_cells", spy)
    full = _distributed(synthetic_dir, tmp_path, "full")
    assert len(seen["climate"]) >= 4
    grid = _distributed(synthetic_dir, tmp_path, "grid", write_fields=("soil_code",))
    assert seen["climate"] == []

    assert _written(grid) == ["soil_code"]
    assert "temperature" in _written(full)
    pd.testing.assert_frame_equal(
        pd.read_csv(full.distributed_mapping_csv), pd.read_csv(grid.distributed_mapping_csv)
    )
    assert grid.diagnostics["write_fields"] == ["soil_code"]


@pytest.mark.parametrize("cell_selection", ["random", "centroid"])
def test_other_cell_choices_write_only_the_named_fields(
    synthetic_paths, synthetic_dir, tmp_path, cell_selection
):
    kw = {"seed": 2} if cell_selection == "random" else {}
    res = create_clusters(
        synthetic_dir,
        n_clusters=4,
        cell_selection=cell_selection,
        output_dir=str(tmp_path / cell_selection),
        n_jobs=1,
        write_fields=["temperature", "soil_code"],
        **kw,
    )
    assert _written(res) == ["soil_code", "temperature"]
    assert os.path.exists(res.id_mapping_csv)


def test_unknown_field_fails_before_any_work(synthetic_paths, synthetic_dir, tmp_path):
    with pytest.raises(ValueError, match="write_fields names \\['wind'\\]"):
        create_clusters(
            synthetic_dir, n_clusters=4, output_dir=str(tmp_path / "x"), write_fields=("wind",)
        )
    assert not list((tmp_path / "x").glob("*")), "nothing may be written before the check"


@pytest.mark.parametrize("cell_selection", ["distributed", "random", "auto"])
def test_grid_only_build_naming_just_a_static_field_of_a_generic_input(
    tmp_path, monkeypatch, cell_selection
):
    """``write_fields=("<static field>",)`` builds the grid and writes that field alone.

    It used to fail: the grid writers took the lattice from a climate or soil_code field, and
    a generic input's own static field (here ``soil_texture``) is neither.
    """
    import numpy as np
    import xarray as xr
    from test_generic_inputs import _write_lpj_guess_like_input

    import climclusterpy.timeseries.distributed as dist
    import climclusterpy.timeseries.representative as rep

    read = []
    real_dist, real_rep = dist.extract_distributed_cells, rep.extract_representative_cells

    def spy_dist(clusters, df_labels, climate, *a, **k):
        read.extend(n for n, ds in climate.items() if "time" in ds.dims)
        return real_dist(clusters, df_labels, climate, *a, **k)

    def spy_rep(*a, **k):
        read.extend(n for n in a[2] if k.get("fields") is None or n in k["fields"])
        return real_rep(*a, **k)

    monkeypatch.setattr(dist, "extract_distributed_cells", spy_dist)
    monkeypatch.setattr(rep, "extract_representative_cells", spy_rep)

    spec, _ = _write_lpj_guess_like_input(tmp_path / "in")
    kwargs = {
        "distributed": {"seed": 3, "npatch": 4, "cells_per_cluster": 2},
        "random": {"seed": 3},
        "auto": {},
    }[cell_selection]
    result = create_clusters(
        spec,
        n_clusters=4,
        output_dir=str(tmp_path / "out"),
        cell_selection=cell_selection,
        write_fields=("soil_texture",),
        n_jobs=1,
        **kwargs,
    )
    assert read == []  # no climate series was read
    assert _written(result) == ["soil_texture"]
    with (
        xr.open_dataset(result.netcdf_files["soil_texture"]) as written,
        xr.open_dataset(spec.static["soil_texture"].path) as source,
    ):
        assert written["soil_texture"].dtype == source["soil_texture"].dtype
        slots = result.slot_sources
        got = [
            float(written["soil_texture"].sel(latitude=a, longitude=b))
            for a, b in zip(slots["grid_latitude"], slots["grid_longitude"], strict=True)
        ]
        expected = [
            float(source["soil_texture"].sel(latitude=a, longitude=b))
            for a, b in zip(slots["source_latitude"], slots["source_longitude"], strict=True)
        ]
        assert got == expected
        assert int(np.isfinite(written["soil_texture"].values).sum()) == len(slots)
