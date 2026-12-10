"""A 0-360 degree input gives files with a monotonic longitude axis (finding 2.13)."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import create_clusters, reconstruct_original_grid
from climclusterpy.grid.reconstruct import validate_reconstruction_grid


def _write(folder):
    os.makedirs(folder, exist_ok=True)
    lat = np.array([-45.0, -15.0, 15.0, 45.0])
    lon = np.arange(15.0, 360.0, 30.0)  # 15 ... 345: crosses 180 on a 0-360 axis
    time = pd.date_range("2001-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(3)
    season = np.cos(2 * np.pi * (time.month.to_numpy() - 7) / 12)[:, None, None]
    shape = (time.size, lat.size, lon.size)
    tas = (
        15
        - 0.4 * np.abs(lat)[None, :, None]
        + 8 * season
        + 3 * np.sin(np.radians(lon))
        + rng.normal(0, 1, shape)
    )
    pr = rng.gamma(2.0, 30.0, shape)
    paths = {}
    for name, data, units in (("tas", tas, "degC"), ("pr", pr, "mm/month")):
        path = os.path.join(folder, f"{name}.nc")
        xr.Dataset(
            {name: (("time", "lat", "lon"), data.astype("float32"), {"units": units})},
            coords={"time": time, "lat": lat, "lon": lon},
        ).to_netcdf(path)
        paths[name] = path
    return paths


def _monotonic(path):
    with xr.open_dataset(path) as ds:
        lon = ds["longitude"].values
    return bool(np.all(np.diff(lon) > 0))


@pytest.mark.parametrize("kw", [{"cell_selection": "distributed", "cells_per_cluster": 2}, {}])
def test_written_and_reconstructed_axes_are_monotonic(tmp_path, kw):
    climate = _write(str(tmp_path / "in"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = create_clusters(
            climate=climate, n_clusters=5, output_dir=str(tmp_path / "out"), n_jobs=1, **kw
        )
        if kw:
            assert _monotonic(res.netcdf_files["tas"])
            from climclusterpy.io.clm import assert_uniform_axes

            assert_uniform_axes(res.netcdf_files["tas"])
        rec = reconstruct_original_grid(
            res.netcdf_files["tas"], clusters=res, output_dir=str(tmp_path / "rec")
        )
    path = rec.path
    assert _monotonic(path)
    assert validate_reconstruction_grid(path, res.registry, var_name="tas")
    with xr.open_dataset(path) as ds, xr.open_dataset(climate["tas"]) as src:
        # every cell keeps its own coordinate: the value at (15N, 195E = -165) is a cluster
        # value, finite, and the axis runs -165 ... 165
        assert float(ds["longitude"].min()) == pytest.approx(-165.0)
        assert np.isfinite(ds["tas"].isel(time=0).sel(latitude=15.0, longitude=-165.0).item())
        assert src["lon"].size == ds["longitude"].size
