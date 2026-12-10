"""End-to-end results that must not move.

Every case runs a public entry point on a small, fixed input and compares what comes out
(cluster labels, the cells chosen for each cluster, a checksum of the written forcing
values) with the values recorded in ``tests/_pinned_baseline.py``. The baseline was
recorded before the fixes of the 0.7.0 review round, so a difference means a change in
the results of an input that already worked.

To record a new baseline on purpose (and say so in the changelog)::

    python tests/test_pinned_results.py > tests/_pinned_baseline.py
"""

from __future__ import annotations

import hashlib
import os
import pprint
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import create_clusters, create_regions, set_verbosity


def _daily_inputs(folder: str) -> dict:
    """Two years of daily data (2003-2004, with a 29 February) on a 9 x 11 grid with gaps."""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(11)
    lat = 35.0 + 0.5 * np.arange(9)
    lon = -5.0 + 0.5 * np.arange(11)
    time = pd.date_range("2003-01-01", "2004-12-31", freq="D")
    doy = time.dayofyear.to_numpy()
    season = np.cos(2 * np.pi * (doy - 200) / 365.25)[:, None, None]
    gy = np.linspace(-1, 1, lat.size)[None, :, None]
    gx = np.linspace(-1, 1, lon.size)[None, None, :]
    shape = (time.size, lat.size, lon.size)
    ocean = np.zeros((lat.size, lon.size), bool)
    ocean[0, :3] = True
    ocean[4, 5] = True
    ocean[7:, 9:] = True

    def write(name, data, units):
        data = data.astype("float32")
        data[:, ocean] = np.nan
        path = os.path.join(folder, f"{name}.nc")
        xr.Dataset(
            {name: (("time", "lat", "lon"), data, {"units": units})},
            coords={"time": time, "lat": lat, "lon": lon},
        ).to_netcdf(path)
        return path

    tas = 285.0 - 9 * gy + 3 * gx + (8 + 4 * gy) * season + rng.normal(0, 1.5, shape)
    wet = rng.random(shape) < (0.35 + 0.2 * gx + 0.1 * season)
    pr = np.where(wet, rng.gamma(0.8, 6.0 + 3 * gy + 0 * season, shape), 0.0)
    rsds = np.clip(160 - 30 * gy + 90 * season + rng.normal(0, 15, shape), 5, None)
    depth = np.broadcast_to(1.0 + 0.6 * gy[0] + 0.3 * gx[0], ocean.shape).astype("float32").copy()
    depth[ocean] = np.nan
    depth_path = os.path.join(folder, "soil_depth.nc")
    xr.Dataset({"soil_depth": (("lat", "lon"), depth)}, coords={"lat": lat, "lon": lon}).to_netcdf(
        depth_path
    )
    return {
        "climate": {
            "tas": write("tas", tas, "K"),
            "pr": write("pr", pr, "mm/day"),
            "rsds": write("rsds", rsds, "W m-2"),
        },
        "static": {"soil_depth": (depth_path, "continuous")},
    }


def _monthly_layout(folder: str):
    """The six-file LPJmL-FIT layout, monthly, with three soil classes and a few sea cells."""
    from climclusterpy.data import DataPaths

    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(5)
    lat = 40.0 + 0.5 * np.arange(8)
    lon = 10.0 + 0.5 * np.arange(8)
    time = np.arange(36)
    season = np.sin(2 * np.pi * (time % 12) / 12.0)[:, None, None]
    grad = np.linspace(-1, 1, 8)[None, :, None] + np.linspace(-1, 1, 8)[None, None, :]
    soil = rng.integers(1, 4, (8, 8)).astype("int32")
    soil[0, 0] = 0
    soil[5, 6] = 0
    paths = DataPaths(
        **{
            name: os.path.join(folder, f"{name}.nc")
            for name in (
                "precipitation",
                "temperature",
                "short_wave_radiation",
                "long_wave_radiation",
                "soil_code",
                "soil_depth",
            )
        }
    )
    for name, base, amp in (
        ("precipitation", 60.0, 25.0),
        ("temperature", 14.0, 9.0),
        ("short_wave_radiation", 190.0, 50.0),
        ("long_wave_radiation", 310.0, 12.0),
    ):
        data = base + 6 * grad + amp * season + rng.normal(0, 0.4, (36, 8, 8))
        xr.Dataset(
            {name: (("time", "latitude", "longitude"), data.astype("float32"))},
            coords={"time": time, "latitude": lat, "longitude": lon},
        ).to_netcdf(getattr(paths, name))
    xr.Dataset(
        {"soil_code": (("latitude", "longitude"), soil)},
        coords={"latitude": lat, "longitude": lon},
    ).to_netcdf(paths.soil_code)
    xr.Dataset(
        {"soil_depth": (("latitude", "longitude"), (0.4 + 0.1 * soil).astype("float32"))},
        coords={"latitude": lat, "longitude": lon},
    ).to_netcdf(paths.soil_depth)
    return paths


def _digest(result) -> dict:
    """What a run produced, in a form that is the same on every machine."""
    out = {
        "n_clusters": int(result.n_clusters),
        "labels": [int(v) for v in result.labels["cluster_label"]],
        "selected": [int(v) for v in result.selected_cells["cell_id"]],
        "feature_columns": list(result.feature_columns),
        "files": {},
    }
    for name, path in sorted(result.netcdf_files.items()):
        if name.startswith("__"):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with xr.open_dataset(path, decode_times=False) as ds:
                values = np.ascontiguousarray(ds[name].values.astype("float32"))
        values = np.where(np.isfinite(values), values, np.float32(-9999.0))
        out["files"][name] = [list(values.shape), hashlib.sha256(values.tobytes()).hexdigest()[:16]]
    return out


# The feature defaults of 0.7.0 and earlier. The defaults changed in 0.8.0; the cases
# recorded before pass these to show that the old features are still reproduced exactly, and
# the "*_feature_defaults" cases pin the new defaults.
OLD = {"aridity_index": "climclusterpy-0.6", "correlation_ignores_constant": False}

CASES = {
    "layout_default": lambda inp, out: create_clusters(
        inp["layout"], 6, output_dir=out, n_jobs=1, **OLD
    ),
    "layout_feature_defaults": lambda inp, out: create_clusters(
        inp["layout"], 6, output_dir=out, n_jobs=1
    ),
    "layout_random": lambda inp, out: create_clusters(
        inp["layout"], 5, output_dir=out, n_jobs=1, cell_selection="random", seed=3, **OLD
    ),
    "generic_daily_default": lambda inp, out: create_clusters(
        climate=inp["daily"]["climate"],
        static=inp["daily"]["static"],
        n_clusters=7,
        output_dir=out,
        n_jobs=1,
        **OLD,
    ),
    "generic_daily_feature_defaults": lambda inp, out: create_clusters(
        climate=inp["daily"]["climate"],
        static=inp["daily"]["static"],
        n_clusters=7,
        output_dir=out,
        n_jobs=1,
    ),
    "generic_daily_distributed": lambda inp, out: create_clusters(
        climate=inp["daily"]["climate"],
        static=inp["daily"]["static"],
        n_clusters=4,
        output_dir=out,
        n_jobs=1,
        cell_selection="distributed",
        cells_per_cluster=5,
        **OLD,
    ),
    "generic_daily_ward": lambda inp, out: create_clusters(
        climate=inp["daily"]["climate"],
        n_clusters=5,
        output_dir=out,
        n_jobs=1,
        linkage_method="ward",
        cell_selection="random",
        **OLD,
    ),
    # 0.7.0 switched the default climate-zone rules to Peel et al. (2007). The pinned case
    # keeps the old rules to show they are still reproduced exactly; the Peel case was
    # recorded when the new default was introduced.
    "regions_koppen": lambda inp, out: create_regions(
        climate=inp["daily"]["climate"],
        partition="koppen_geiger",
        koppen_rules="climclusterpy-0.6",
        output_dir=out,
        n_jobs=1,
        **OLD,
    ),
    "regions_koppen_peel2007": lambda inp, out: create_regions(
        climate=inp["daily"]["climate"],
        partition="koppen_geiger",
        output_dir=out,
        n_jobs=1,
        **OLD,
    ),
}


def compute(cases=None) -> dict:
    set_verbosity("quiet")
    results = {}
    with tempfile.TemporaryDirectory(prefix="ccp_pin_") as tmp:
        inputs = {
            "layout": _monthly_layout(os.path.join(tmp, "layout")),
            "daily": _daily_inputs(os.path.join(tmp, "daily")),
        }
        for name in cases or CASES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = CASES[name](inputs, os.path.join(tmp, "out_" + name))
            results[name] = _digest(result)
    set_verbosity("info")
    return results


@pytest.fixture(scope="module")
def produced():
    return compute()


@pytest.mark.parametrize("case", sorted(CASES))
def test_result_is_unchanged(produced, case):
    from _pinned_baseline import BASELINE

    assert produced[case] == BASELINE[case]


if __name__ == "__main__":
    print('"""Recorded results for tests/test_pinned_results.py (see there)."""\n')
    print("BASELINE = " + pprint.pformat(compute(), width=98, compact=True))
