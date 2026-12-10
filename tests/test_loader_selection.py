import numpy as np
import pandas as pd
import xarray as xr

from climclusterpy.data import DataPaths, create_test_data, create_test_data_by_latlon_range


def make_grid(lat_vals, lon_vals):
    return np.array(lat_vals, dtype=float), np.array(lon_vals, dtype=float)


def build_mapping_for_grid(lats, lons, soil_mask=None):
    # soiltexture: float with NaN where invalid
    if soil_mask is None:
        soil_vals = np.arange(lats.size * lons.size, dtype=float).reshape(lats.size, lons.size)
    else:
        soil_vals = np.where(soil_mask, 1.0, np.nan)
    soiltexture = xr.DataArray(
        soil_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
    )
    soil_code_ds = xr.Dataset({"soiltexture": soiltexture})

    time = pd.date_range("2000-01-01", periods=2, freq="MS")

    def make_climate(var_name):
        data = xr.DataArray(
            np.random.default_rng(0).random((lats.size, lons.size, time.size)),
            dims=("latitude", "longitude", "time"),
            coords={"latitude": lats, "longitude": lons, "time": time},
        )
        return xr.Dataset({var_name: data})

    precipitation_ds = make_climate("tpr")
    temperature_ds = make_climate("TMean")
    swr_ds = make_climate("SWR")
    lwr_ds = make_climate("LWR")

    soild = xr.DataArray(
        np.ones((lats.size, lons.size), dtype=float),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
    )
    soil_depth_ds = xr.Dataset({"soild": soild})

    mapping = {
        "precip.nc": precipitation_ds,
        "temp.nc": temperature_ds,
        "swr.nc": swr_ds,
        "lwr.nc": lwr_ds,
        "soil_code.nc": soil_code_ds,
        "soil_depth.nc": soil_depth_ds,
    }
    return mapping


def test_create_test_data_first_vs_last(monkeypatch):
    # 3x4 grid with a custom validity mask
    lats, lons = make_grid([0, 1, 2], [10, 11, 12, 13])
    # Validity pattern (row-major): T F T T | F T T F | T F F T
    soil_mask = np.array(
        [
            [True, False, True, True],
            [False, True, True, False],
            [True, False, False, True],
        ]
    )

    mapping = build_mapping_for_grid(lats, lons, soil_mask)

    def fake_open_dataset(path, **kwargs):  # the loader also passes chunks=
        return mapping[path]

    monkeypatch.setattr(xr, "open_dataset", fake_open_dataset)

    paths = DataPaths(
        precipitation="precip.nc",
        temperature="temp.nc",
        short_wave_radiation="swr.nc",
        long_wave_radiation="lwr.nc",
        soil_code="soil_code.nc",
        soil_depth="soil_depth.nc",
    )

    # Compute expected selection indices from mask, row-major
    valid_flat = soil_mask.reshape(-1)
    idx_flat = np.flatnonzero(valid_flat)

    # First N
    n = 4
    exp_first = idx_flat[:n]
    # Build expected compaction (rows/cols that contain at least one selected cell)
    sel_mask_first = np.zeros_like(soil_mask, dtype=bool).reshape(-1)
    sel_mask_first[exp_first] = True
    sel_mask_first = sel_mask_first.reshape(soil_mask.shape)
    rows_keep_first = sel_mask_first.any(axis=1)
    cols_keep_first = sel_mask_first.any(axis=0)
    exp_lats_first = lats[rows_keep_first]
    exp_lons_first = lons[cols_keep_first]

    reduced_first, _ = create_test_data(paths, n_cells=n, pick_last=False)
    # Extract soil values from canonical 'soil_code' and convert sentinel to NaN for comparison
    soil_first_raw = reduced_first["soil_code"][
        next(iter(reduced_first["soil_code"].data_vars))
    ].values
    soil_first = soil_first_raw.astype("float64")
    soil_first[soil_first == -9999] = np.nan
    got_lats_first = reduced_first["soil_code"]["latitude"].values
    got_lons_first = reduced_first["soil_code"]["longitude"].values
    assert np.array_equal(got_lats_first, exp_lats_first)
    assert np.array_equal(got_lons_first, exp_lons_first)
    # Exactly N non-NaN cells remain
    assert int(np.count_nonzero(~np.isnan(soil_first))) == n

    # Last N
    exp_last = idx_flat[-n:]
    sel_mask_last = np.zeros_like(soil_mask, dtype=bool).reshape(-1)
    sel_mask_last[exp_last] = True
    sel_mask_last = sel_mask_last.reshape(soil_mask.shape)
    rows_keep_last = sel_mask_last.any(axis=1)
    cols_keep_last = sel_mask_last.any(axis=0)
    exp_lats_last = lats[rows_keep_last]
    exp_lons_last = lons[cols_keep_last]

    reduced_last, _ = create_test_data(paths, n_cells=n, pick_last=True)
    soil_last_raw = reduced_last["soil_code"][
        next(iter(reduced_last["soil_code"].data_vars))
    ].values
    soil_last = soil_last_raw.astype("float64")
    soil_last[soil_last == -9999] = np.nan
    got_lats_last = reduced_last["soil_code"]["latitude"].values
    got_lons_last = reduced_last["soil_code"]["longitude"].values
    assert np.array_equal(got_lats_last, exp_lats_last)
    assert np.array_equal(got_lons_last, exp_lons_last)
    assert int(np.count_nonzero(~np.isnan(soil_last))) == n


def test_create_test_data_by_latlon_range_subsets(monkeypatch):
    # 4x5 grid
    lats, lons = make_grid([0, 1, 2, 3], [10, 11, 12, 13, 14])
    mapping = build_mapping_for_grid(lats, lons)

    def fake_open_dataset(path, **kwargs):  # the loader also passes chunks=
        return mapping[path]

    monkeypatch.setattr(xr, "open_dataset", fake_open_dataset)

    paths = DataPaths(
        precipitation="precip.nc",
        temperature="temp.nc",
        short_wave_radiation="swr.nc",
        long_wave_radiation="lwr.nc",
        soil_code="soil_code.nc",
        soil_depth="soil_depth.nc",
    )

    # Select lat 1..2 and lon 11..13
    lat_range = (1.0, 2.0)
    lon_range = (11.0, 13.0)
    reduced, registry_small = create_test_data_by_latlon_range(
        paths, lat_range=lat_range, lon_range=lon_range
    )

    sel_lats = np.array([1.0, 2.0])
    sel_lons = np.array([11.0, 12.0, 13.0])

    # Check soil_code grid dims/coords
    soil_ds = reduced["soil_code"]
    assert np.array_equal(soil_ds["latitude"].values, sel_lats)
    assert np.array_equal(soil_ds["longitude"].values, sel_lons)
    assert "original_cell_id" in soil_ds

    # Check a climate dataset, e.g., precipitation
    precip_ds = reduced["precipitation"]
    assert np.array_equal(precip_ds["latitude"].values, sel_lats)
    assert np.array_equal(precip_ds["longitude"].values, sel_lons)
    assert "original_cell_id" in precip_ds
