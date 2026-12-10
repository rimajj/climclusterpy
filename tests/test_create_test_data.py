import os

import numpy as np
import xarray as xr

from climclusterpy.data import DataPaths, create_test_data


def _make_synthetic_paths(tmpdir):
    # Build tiny synthetic datasets saved to temporary NetCDF files
    lat = np.arange(10.0, 10.0 + 10.0)  # 10 lat rows
    lon = np.arange(20.0, 20.0 + 30.0)  # 30 lon columns -> 300 grid cells

    # climate variable: monthly time series
    time = np.array([0, 1, 2], dtype="int32")
    precip = xr.Dataset(
        {
            "precipitation": (
                ("time", "latitude", "longitude"),
                np.random.default_rng(0).random((3, lat.size, lon.size)),
            )
        },
        coords={"time": time, "latitude": lat, "longitude": lon},
    )
    temp = xr.Dataset(
        {
            "temperature": (
                ("time", "latitude", "longitude"),
                np.random.default_rng(0).random((3, lat.size, lon.size)),
            )
        },
        coords={"time": time, "latitude": lat, "longitude": lon},
    )

    # soil_code: 2D with many valid cells that we'll mask down
    soil_code = xr.Dataset(
        {"soil_code": (("latitude", "longitude"), np.ones((lat.size, lon.size), dtype="int32"))},
        coords={"latitude": lat, "longitude": lon},
    )
    # soil_depth 2D
    soil_depth = xr.Dataset(
        {"soil_depth": (("latitude", "longitude"), np.full((lat.size, lon.size), 0.5))},
        coords={"latitude": lat, "longitude": lon},
    )

    base = str(tmpdir)
    paths = DataPaths(
        precipitation=os.path.join(base, "precip.nc"),
        temperature=os.path.join(base, "temp.nc"),
        short_wave_radiation=os.path.join(base, "swr.nc"),
        long_wave_radiation=os.path.join(base, "lwr.nc"),
        soil_code=os.path.join(base, "soil_code.nc"),
        soil_depth=os.path.join(base, "soil_depth.nc"),
    )

    precip.to_netcdf(paths.precipitation)
    temp.to_netcdf(paths.temperature)
    # minimal placeholders for radiation
    xr.Dataset(
        {
            "short_wave_radiation": (
                ("time", "latitude", "longitude"),
                np.random.default_rng(0).random((3, lat.size, lon.size)),
            )
        },
        coords={"time": time, "latitude": lat, "longitude": lon},
    ).to_netcdf(paths.short_wave_radiation)
    xr.Dataset(
        {
            "long_wave_radiation": (
                ("time", "latitude", "longitude"),
                np.random.default_rng(0).random((3, lat.size, lon.size)),
            )
        },
        coords={"time": time, "latitude": lat, "longitude": lon},
    ).to_netcdf(paths.long_wave_radiation)

    soil_code.to_netcdf(paths.soil_code)
    soil_depth.to_netcdf(paths.soil_depth)

    return paths


def test_create_test_data_counts_requested_cells(tmp_path):
    paths = _make_synthetic_paths(tmp_path)
    # Request exactly 100 cells
    reduced, registry = create_test_data(paths, n_cells=100)

    # reduced['soil_code'] should have exactly 100 valid cells (non-sentinel)
    da = reduced["soil_code"]["soil_code"]
    # detect sentinel if encoded
    fill = None
    try:
        enc = getattr(da, "encoding", None) or {}
        fill = enc.get("_FillValue", None)
    except Exception:
        fill = None
    if fill is None:
        fill = da.attrs.get("missing_value", None)

    if fill is not None:
        valid_mask = (~da.isnull()) & (da != fill)
    else:
        valid_mask = ~da.isnull()

    # Compute first to handle dask-backed arrays
    valid_sum = valid_mask.sum()
    if hasattr(valid_sum, "compute"):
        valid_count = int(valid_sum.compute())
    else:
        valid_count = int(valid_sum.item())
    assert valid_count == 100
