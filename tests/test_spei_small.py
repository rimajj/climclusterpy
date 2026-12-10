#!/usr/bin/env python3
"""
Test SPEI calculation with pyet package for Priestley-Taylor PET.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

# SPEI uses Priestley-Taylor PET from the 'pyet' package (part of the feature stack,
# not the light core). Skip cleanly when it is absent so the core suite stays green.
pytest.importorskip("pyet")

from climclusterpy.data import DataRegistry
from climclusterpy.features import summarize_climate_features


@pytest.fixture
def synthetic_climate_data():
    """Create minimal synthetic climate data for testing."""
    # Create simple grid
    lats = np.linspace(0, 5, 3)
    lons = np.linspace(0, 5, 4)

    # Create proper datetime index (2 years)
    times = pd.date_range("2000-01-01", periods=730, freq="D")

    # Create synthetic climate data
    tas_data = 15 + 10 * np.sin(2 * np.pi * np.arange(730) / 365)  # Seasonal temperature (5-25°C)
    tas_data = np.tile(tas_data, (len(lats), len(lons), 1)).transpose(2, 0, 1)

    pr_data = 2 + np.random.default_rng(0).random((730, len(lats), len(lons)))  # 2-3 mm/day
    rsds_data = 150 + 50 * np.sin(2 * np.pi * np.arange(730) / 365)  # 100-200 W/m^2
    rsds_data = np.tile(rsds_data, (len(lats), len(lons), 1)).transpose(2, 0, 1)

    # Add realistic humidity data (50-80%)
    hurs_data = 65 + 15 * np.sin(2 * np.pi * np.arange(730) / 365)
    hurs_data = np.tile(hurs_data, (len(lats), len(lons), 1)).transpose(2, 0, 1)

    # Create datasets
    tas_ds = xr.Dataset(
        {"tas": (["time", "latitude", "longitude"], tas_data + 273.15, {"units": "K"})},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )

    pr_ds = xr.Dataset(
        {"pr": (["time", "latitude", "longitude"], pr_data, {"units": "mm/day"})},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )

    rsds_ds = xr.Dataset(
        {"rsds": (["time", "latitude", "longitude"], rsds_data, {"units": "W/m^2"})},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )

    hurs_ds = xr.Dataset(
        {"hurs": (["time", "latitude", "longitude"], hurs_data, {"units": "%"})},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )

    # Create soil mask (all valid)
    soil_code = np.ones((len(lats), len(lons)), dtype=np.int32)
    soil_ds = xr.Dataset(
        {"soil_code": (["latitude", "longitude"], soil_code)},
        coords={"latitude": lats, "longitude": lons},
    )

    # Create registry
    registry = DataRegistry()
    registry.init_original_grid_from_soilcode(soil_ds, var_name="soil_code")

    datasets = {
        "temperature": tas_ds,
        "precipitation": pr_ds,
        "short_wave_radiation": rsds_ds,
        "humid": hurs_ds,  # Include humidity for improved PET calculation
    }

    return datasets, registry


def test_spei_calculation_basic(synthetic_climate_data):
    """Test basic SPEI calculation with pyet."""
    datasets, registry = synthetic_climate_data

    # Compute climate features including SPEI
    climate_features = summarize_climate_features(
        datasets=datasets,
        registry=registry,
        variables=["tas", "pr", "rsds", "spei"],
        include_monthly_climatology=False,
    )

    # One row per valid cell
    n_valid = len(registry.get_valid_lat_lon()[0])
    assert n_valid == 12
    assert len(climate_features) == n_valid

    # Check for SPEI columns
    spei_cols = [col for col in climate_features.columns if "spei" in col]
    assert len(spei_cols) >= 6, f"Should have SPEI mean and std features, got {spei_cols}"

    # SPEI is a standardized index: finite and within a few units of zero
    for col in spei_cols:
        values = climate_features[col]
        assert values.notna().all(), col
        assert values.between(-10, 10).all(), col

    # Verify SPEI means are approximately standardized (mean ≈ 0)
    for col in spei_cols:
        if "mean" in col:
            mean_val = climate_features[col].mean()
            assert -2 < mean_val < 2, (
                f"{col} should be approximately standardized (mean ≈ 0), got {mean_val}"
            )


def test_spei_calculation_stds(synthetic_climate_data):
    """Test SPEI standard deviations are reasonable."""
    datasets, registry = synthetic_climate_data

    climate_features = summarize_climate_features(
        datasets=datasets,
        registry=registry,
        variables=["spei"],
        include_monthly_climatology=False,
    )

    # Verify SPEI stds are approximately 1
    spei_std_cols = [col for col in climate_features.columns if "spei" in col and "std" in col]
    for col in spei_std_cols:
        std_val = climate_features[col].mean()
        assert 0.5 < std_val < 2.0, f"{col} should be approximately 1, got {std_val}"


def test_spei_no_nans(synthetic_climate_data):
    """Test that SPEI calculation doesn't produce NaN values."""
    datasets, registry = synthetic_climate_data

    climate_features = summarize_climate_features(
        datasets=datasets,
        registry=registry,
        variables=["spei"],
        include_monthly_climatology=False,
    )

    # Check for NaN values
    spei_cols = [col for col in climate_features.columns if "spei" in col]
    for col in spei_cols:
        nan_count = climate_features[col].isna().sum()
        assert nan_count == 0, f"{col} should not contain NaN values, found {nan_count}"


def test_spei_missing_pyet_fails_fast(synthetic_climate_data, monkeypatch):
    """A missing ``pyet`` must raise ImportError — never silently emit NaN SPEI columns.

    An earlier version swallowed the ImportError and filled the SPEI columns with NaN.
    pyet is blocked in-process (it may well be installed) so the absent-dependency
    path is exercised without a separate environment.
    """
    import builtins

    real_import = builtins.__import__

    def _no_pyet(name, *args, **kwargs):
        if name.split(".")[0] == "pyet":
            raise ImportError("No module named 'pyet'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_pyet)

    datasets, registry = synthetic_climate_data
    with pytest.raises(ImportError, match="pyet"):
        summarize_climate_features(
            datasets=datasets,
            registry=registry,
            variables=["spei"],
            include_monthly_climatology=False,
        )


def test_daily_values_unchanged_by_the_0_7_rework(synthetic_climate_data):
    """Recorded with 0.7.0 before the water balance was computed once (finding 3.29)."""
    datasets, registry = synthetic_climate_data
    f = summarize_climate_features(datasets, registry, variables=["spei"])
    np.testing.assert_allclose(
        f["spei_12_mean"].to_numpy()[:4], [0.037838, 0.06677, 0.036832, 0.069778], atol=2e-6
    )
    np.testing.assert_allclose(f["spei_12_std"].to_numpy()[:2], [1.019838, 1.01957], atol=2e-6)


def test_monthly_input_has_pet_per_month(monkeypatch):
    """PET is a rate per day; for monthly totals of precipitation it is scaled (2.11)."""
    from climclusterpy.features import hydro

    times = pd.date_range("2000-01-31", periods=24, freq="ME")
    dim = times.days_in_month.to_numpy()[:, None, None]
    coords = {"time": times, "latitude": [0.0], "longitude": [0.0]}
    dims = ("time", "latitude", "longitude")
    pr = xr.DataArray(3.0 * dim * np.ones((24, 1, 1)), dims=dims, coords=coords)
    tas = xr.DataArray(np.full((24, 1, 1), 15.0), dims=dims, coords=coords)
    rsds = xr.DataArray(np.full((24, 1, 1), 150.0), dims=dims, coords=coords)
    monkeypatch.setattr(hydro, "compute_priestley_taylor_pet", lambda t, r, rh=None: t * 0 + 1.0)
    wb = hydro.monthly_water_balance(tas, pr, rsds)
    np.testing.assert_allclose(wb.values[:, 0, 0], 2.0 * dim[:, 0, 0])


def test_undated_time_axis_is_named(synthetic_climate_data):
    datasets, registry = synthetic_climate_data
    undated = {k: ds.assign_coords(time=np.arange(ds.sizes["time"])) for k, ds in datasets.items()}
    with pytest.raises(ValueError, match="time axis"):
        summarize_climate_features(undated, registry, variables=["spei"])


def test_spei_with_the_generic_input(synthetic_climate_data, tmp_path):
    """``"spei"`` is accepted for ``climate=`` input when tas, pr and rsds resolve (2.12)."""
    from climclusterpy import create_clusters

    datasets, _ = synthetic_climate_data
    climate = {}
    for key, name in (
        ("temperature", "tas"),
        ("precipitation", "pr"),
        ("short_wave_radiation", "rsds"),
    ):
        path = tmp_path / f"{name}.nc"
        datasets[key].to_netcdf(path)
        climate[name] = str(path)
    res = create_clusters(
        climate=climate,
        n_clusters=3,
        climate_variables=["tas", "pr", "spei"],
        output_dir=str(tmp_path / "out"),
        n_jobs=1,
        # the fixture's cells are not square, which only the distributed grid can write
        cell_selection="distributed",
        cells_per_cluster=2,
    )
    assert res.n_clusters == 3
    del climate["rsds"]
    with pytest.raises(ValueError, match="rsds"):
        create_clusters(
            climate=climate,
            n_clusters=3,
            climate_variables=["tas", "pr", "spei"],
            output_dir=str(tmp_path / "out2"),
            n_jobs=1,
            cell_selection="distributed",
            cells_per_cluster=2,
        )
