"""Tests-local synthetic climate+soil data builders.

Test-only helpers (the tutorials use the packaged example data instead), so the test
suite is self-contained and never depends on the ``examples/`` directory being
importable. These build tiny, fully in-memory climate + soil NetCDFs on a
*regular* lat/lon grid so every test runs end-to-end with only the lightweight
core dependencies — no external data files, no ``[lmnn]``/``[ecoregions]``/``[viz]``
extras, no ``xclim``/``pyet``.

Consumed by the fixtures in ``conftest.py``; tests should depend on those
fixtures rather than importing this module directly.
"""

from __future__ import annotations

import os

import numpy as np
import xarray as xr

from climclusterpy.data import DataPaths, create_test_data

_CLIMATE_VARS = (
    "precipitation",
    "temperature",
    "short_wave_radiation",
    "long_wave_radiation",
)


def write_synthetic_inputs(
    dirpath,
    nlat=8,
    nlon=8,
    nmonths=24,
    spacing=0.5,
    origin=(40.0, 10.0),
    invalid_cells=False,
):
    """Write synthetic climate + soil NetCDFs to ``dirpath`` and return their DataPaths.

    The grid is regular (0.5 deg spacing) and every cell is valid, unless ``invalid_cells``
    is true: then the corner cell ``[0, 0]`` and one interior "lake" cell (``[nlat // 2,
    nlon // 2]``) get soil code 0 (not land in the LPJmL layout). Each climate field
    has a smooth spatial gradient plus a 12-month seasonal cycle so that clustering
    finds spatially-coherent groups.
    """
    os.makedirs(dirpath, exist_ok=True)
    lat = np.arange(nlat) * spacing + origin[0]
    lon = np.arange(nlon) * spacing + origin[1]
    time = np.arange(nmonths)
    rng = np.random.default_rng(0)

    season = np.sin(2 * np.pi * (time % 12) / 12.0)[:, None, None]
    grad = np.linspace(-1, 1, nlat)[None, :, None] + np.linspace(-1, 1, nlon)[None, None, :]

    def field(name, base, amp):
        data = base + 5 * grad + amp * season + rng.normal(0, 0.2, (nmonths, nlat, nlon))
        return xr.Dataset(
            {name: (("time", "latitude", "longitude"), data.astype("float32"))},
            coords={"time": time, "latitude": lat, "longitude": lon},
        )

    paths = DataPaths(
        precipitation=os.path.join(dirpath, "precipitation.nc"),
        temperature=os.path.join(dirpath, "temperature.nc"),
        short_wave_radiation=os.path.join(dirpath, "short_wave_radiation.nc"),
        long_wave_radiation=os.path.join(dirpath, "long_wave_radiation.nc"),
        soil_code=os.path.join(dirpath, "soil_code.nc"),
        soil_depth=os.path.join(dirpath, "soil_depth.nc"),
    )
    field("precipitation", 50.0, 20.0).to_netcdf(paths.precipitation)
    field("temperature", 15.0, 8.0).to_netcdf(paths.temperature)
    field("short_wave_radiation", 200.0, 40.0).to_netcdf(paths.short_wave_radiation)
    field("long_wave_radiation", 300.0, 15.0).to_netcdf(paths.long_wave_radiation)
    soil = np.ones((nlat, nlon), "int32")
    if invalid_cells:
        soil[0, 0] = 0
        soil[nlat // 2, nlon // 2] = 0
    xr.Dataset(
        {"soil_code": (("latitude", "longitude"), soil)},
        coords={"latitude": lat, "longitude": lon},
    ).to_netcdf(paths.soil_code)
    xr.Dataset(
        {"soil_depth": (("latitude", "longitude"), np.full((nlat, nlon), 0.5, "float32"))},
        coords={"latitude": lat, "longitude": lon},
    ).to_netcdf(paths.soil_depth)
    return paths


def load_synthetic(dirpath, n_cells=64, invalid_cells=False):
    """Write synthetic inputs and load them the way the package does.

    Returns ``(paths, datasets, registry)`` where ``datasets``/``registry`` come
    straight from :func:`climclusterpy.data.loader.create_test_data`.
    """
    paths = write_synthetic_inputs(dirpath, invalid_cells=invalid_cells)
    datasets, registry = create_test_data(paths, n_cells=n_cells)
    # Held in memory and the files closed: Windows cannot delete a folder with open files,
    # so the temporary input folder could not be removed at the end (finding 3.32).
    for ds in datasets.values():
        if ds is not None:
            ds.load()
            ds.close()
    return paths, datasets, registry


def feature_matrix(datasets, registry):
    """Build a per-valid-cell feature matrix from the synthetic climate fields.

    Returns ``(X, meta)`` where ``X`` has shape ``(n_valid_cells, 2 * n_vars)``
    (per-variable temporal mean and standard deviation) and ``meta`` is a DataFrame
    with ``cell_id``/``latitude``/``longitude`` aligned row-for-row with ``X``.
    Row order matches ``registry.get_valid_lat_lon()`` (and the original cell ids).
    """
    import pandas as pd

    mask = registry.get_valid_mask()
    lats, lons = registry.get_valid_lat_lon()
    cols = {}
    for var in _CLIMATE_VARS:
        da = datasets[var][var]
        cols[f"{var}_mean"] = da.mean("time").values[mask]
        cols[f"{var}_std"] = da.std("time").values[mask]
    X = np.column_stack(list(cols.values())).astype(float)
    meta = pd.DataFrame(
        {
            "cell_id": np.asarray(registry.get_valid_original_ids()),
            "latitude": np.asarray(lats),
            "longitude": np.asarray(lons),
        }
    )
    return X, meta


def monthly_climatology_df(datasets, registry):
    """Build the KG-supervision input: cell_id/lat/lon + tas_month_01..12 + pr_month_01..12.

    Koppen-Geiger classification needs 12 monthly temperature (deg C) and precipitation
    (mm/month) climatologies per cell plus latitude (for hemisphere).
    """
    import pandas as pd

    mask = registry.get_valid_mask()
    lats, lons = registry.get_valid_lat_lon()
    tas = datasets["temperature"]["temperature"]
    pr = datasets["precipitation"]["precipitation"]
    t = tas["time"].values

    df = pd.DataFrame(
        {
            "cell_id": np.asarray(registry.get_valid_original_ids()),
            "latitude": np.asarray(lats),
            "longitude": np.asarray(lons),
        }
    )
    for m in range(12):
        sel = t % 12 == m
        df[f"tas_month_{m + 1:02d}"] = tas.isel(time=np.where(sel)[0]).mean("time").values[mask]
        df[f"pr_month_{m + 1:02d}"] = pr.isel(time=np.where(sel)[0]).mean("time").values[mask]
    return df
