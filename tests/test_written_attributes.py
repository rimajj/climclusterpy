"""Reduced-grid files say in which units their values are (finding 2.8)."""

from __future__ import annotations

import os
import warnings

import pytest
import xarray as xr
from test_pinned_results import _daily_inputs

from climclusterpy import create_clusters


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"cell_selection": "random", "seed": 1},
        {"cell_selection": "distributed", "cells_per_cluster": 2},
    ],
)
def test_units_and_names_reach_the_files(tmp_path, kw):
    inp = _daily_inputs(str(tmp_path / "in"))
    # a custom field with its own units and a long name
    with xr.open_dataset(inp["climate"]["rsds"]) as ds:
        wind = ds.rename({"rsds": "wind"}).load()
    wind["wind"].attrs = {"units": "m s-1", "long_name": "wind speed at 10 m"}
    path = os.path.join(str(tmp_path / "in"), "wind.nc")
    wind.to_netcdf(path)
    climate = dict(inp["climate"], wind=path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = create_clusters(
            climate=climate, n_clusters=4, output_dir=str(tmp_path / "out"), n_jobs=1, **kw
        )
    with xr.open_dataset(res.netcdf_files["tas"]) as ds:
        assert ds["tas"].attrs["units"] == "K"  # Kelvin in, Kelvin written and said so
    with xr.open_dataset(res.netcdf_files["pr"]) as ds:
        assert ds["pr"].attrs["units"] == "mm/day"
    with xr.open_dataset(res.netcdf_files["wind"]) as ds:
        assert ds["wind"].attrs["units"] == "m s-1"
        assert ds["wind"].attrs["long_name"] == "wind speed at 10 m"
