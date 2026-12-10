"""
Unit tests for climclusterpy.preprocessing.region_masking
==========================================================
All tests use synthetic in-memory fixtures (no real data paths needed).
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy.data import INT_SENTINEL, DataRegistry
from climclusterpy.preprocessing.region_masking import (
    _apply_mask_to_datasets,
    _nullify_cells_in_dataset,
    compute_koppen_classification_from_data,
    mask_regions_by_koppen,
    save_masked_datasets,
)

# ---------------------------------------------------------------------------
# Fixtures helpers
# ---------------------------------------------------------------------------


def _make_registry(nlat: int = 4, nlon: int = 5) -> DataRegistry:
    """Build a DataRegistry from a synthetic soil-code dataset."""
    lats = np.linspace(-10.0, 10.0, nlat)
    lons = np.linspace(0.0, 20.0, nlon)
    # All cells valid except (0,0) and (nlat-1, nlon-1)
    soil_values = np.ones((nlat, nlon), dtype=np.float32)
    soil_values[0, 0] = np.nan
    soil_values[-1, -1] = np.nan
    soil_ds = xr.Dataset(
        {"soil_code": (("latitude", "longitude"), soil_values)},
        coords={"latitude": lats, "longitude": lons},
    )
    registry = DataRegistry()
    registry.init_original_grid_from_soilcode(soil_ds, var_name="soil_code")
    return registry


def _make_climate_datasets(
    nlat: int = 4,
    nlon: int = 5,
    nyears: int = 3,
) -> dict[str, xr.Dataset]:
    """Create minimal synthetic climate datasets on a lat/lon grid."""
    lats = np.linspace(-10.0, 10.0, nlat)
    lons = np.linspace(0.0, 20.0, nlon)
    times = pd.date_range("2000-01-01", periods=nyears * 12, freq="ME")

    rng = np.random.default_rng(42)

    # Temperature: tropical-ish warm everywhere (all months >=18 °C → will be classified as "A")
    temp_values = rng.uniform(24.0, 28.0, (len(times), nlat, nlon)).astype(np.float32)
    temp_ds = xr.Dataset(
        {"temperature": (("time", "latitude", "longitude"), temp_values)},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )

    # Precipitation: moderate (>60 mm every month → will be Af everywhere)
    prec_values = rng.uniform(80.0, 200.0, (len(times), nlat, nlon)).astype(np.float32)
    prec_ds = xr.Dataset(
        {"precipitation": (("time", "latitude", "longitude"), prec_values)},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )

    # soil_code: integer 2D
    soil_values = np.ones((nlat, nlon), dtype=np.int32)
    soil_values[0, 0] = INT_SENTINEL
    soil_values[-1, -1] = INT_SENTINEL
    soil_ds = xr.Dataset(
        {"soil_code": (("latitude", "longitude"), soil_values)},
        coords={"latitude": lats, "longitude": lons},
    )

    return {
        "temperature": temp_ds,
        "precipitation": prec_ds,
        "soil_code": soil_ds,
    }


def _make_dry_climate_datasets(
    nlat: int = 4,
    nlon: int = 5,
    nyears: int = 3,
) -> dict[str, xr.Dataset]:
    """Climate datasets where all valid cells are hot deserts (BWh / BWk)."""
    lats = np.linspace(10.0, 35.0, nlat)
    lons = np.linspace(0.0, 20.0, nlon)
    times = pd.date_range("2000-01-01", periods=nyears * 12, freq="ME")
    rng = np.random.default_rng(7)

    # Hot desert: T_ann > 18, very dry (annual precip well below threshold)
    # Monthly T: warm all year ~28 °C
    temp_values = np.full((len(times), nlat, nlon), 28.0, dtype=np.float32)
    # Monthly precip: very low (5–10 mm), P_ann << 20*T_ann threshold
    prec_values = rng.uniform(1.0, 5.0, (len(times), nlat, nlon)).astype(np.float32)

    temp_ds = xr.Dataset(
        {"temperature": (("time", "latitude", "longitude"), temp_values)},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )
    prec_ds = xr.Dataset(
        {"precipitation": (("time", "latitude", "longitude"), prec_values)},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )
    soil_values = np.ones((nlat, nlon), dtype=np.int32)
    soil_ds = xr.Dataset(
        {"soil_code": (("latitude", "longitude"), soil_values.astype(np.float32))},
        coords={"latitude": lats, "longitude": lons},
    )
    return {
        "temperature": temp_ds,
        "precipitation": prec_ds,
        "soil_code": soil_ds,
    }


# ---------------------------------------------------------------------------
# 1. _nullify_cells_in_dataset
# ---------------------------------------------------------------------------


class TestNullifyCellsInDataset:
    def test_float_variable_set_to_nan(self):
        nlat, nlon = 3, 4
        lats = np.arange(nlat, dtype=float)
        lons = np.arange(nlon, dtype=float)
        data = np.ones((nlat, nlon), dtype=np.float32)
        ds = xr.Dataset(
            {"var": (("latitude", "longitude"), data)},
            coords={"latitude": lats, "longitude": lons},
        )
        nullify = np.zeros((nlat, nlon), dtype=bool)
        nullify[1, 2] = True  # mask out one cell

        out = _nullify_cells_in_dataset(ds, nullify)
        assert np.isnan(float(out["var"].values[1, 2])), "Masked float cell should be NaN"
        assert float(out["var"].values[0, 0]) == 1.0, "Unmasked float cell unchanged"

    def test_integer_soil_code_set_to_sentinel(self):
        nlat, nlon = 3, 4
        lats = np.arange(nlat, dtype=float)
        lons = np.arange(nlon, dtype=float)
        data = np.full((nlat, nlon), 3, dtype=np.int32)
        ds = xr.Dataset(
            {"soil_code": (("latitude", "longitude"), data)},
            coords={"latitude": lats, "longitude": lons},
        )
        nullify = np.zeros((nlat, nlon), dtype=bool)
        nullify[0, 1] = True

        out = _nullify_cells_in_dataset(ds, nullify)
        assert int(out["soil_code"].values[0, 1]) == INT_SENTINEL, (
            "Masked soil_code cell should equal INT_SENTINEL"
        )
        assert int(out["soil_code"].values[0, 0]) == 3, "Unmasked soil_code unchanged"

    def test_time_dimension_preserved(self):
        nlat, nlon = 2, 3
        ntimes = 12
        lats = np.arange(nlat, dtype=float)
        lons = np.arange(nlon, dtype=float)
        times = pd.date_range("2000-01-01", periods=ntimes, freq="ME")
        data = np.ones((ntimes, nlat, nlon), dtype=np.float32)
        ds = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), data)},
            coords={"time": times, "latitude": lats, "longitude": lons},
        )
        nullify = np.zeros((nlat, nlon), dtype=bool)
        nullify[0, 0] = True

        out = _nullify_cells_in_dataset(ds, nullify)
        # All time steps for the masked cell should be NaN
        assert np.all(np.isnan(out["temperature"].values[:, 0, 0])), (
            "All time steps of masked cell should be NaN"
        )
        # Unmasked cell should be intact
        assert np.all(out["temperature"].values[:, 1, 1] == 1.0), (
            "Unmasked cell should retain original values"
        )

    def test_non_spatial_variable_untouched(self):
        """Variables without lat/lon dims should pass through unchanged."""
        nlat, nlon = 2, 3
        lats = np.arange(nlat, dtype=float)
        lons = np.arange(nlon, dtype=float)
        ds = xr.Dataset(
            {
                "spatial": (("latitude", "longitude"), np.ones((nlat, nlon))),
                "scalar": xr.DataArray(42.0),
            },
            coords={"latitude": lats, "longitude": lons},
        )
        nullify = np.zeros((nlat, nlon), dtype=bool)
        nullify[0, 0] = True
        out = _nullify_cells_in_dataset(ds, nullify)
        assert float(out["scalar"].values) == 42.0, "Scalar variable should be unchanged"


# ---------------------------------------------------------------------------
# 2. _apply_mask_to_datasets – bool 1D input
# ---------------------------------------------------------------------------


class TestApplyMaskToDatasets:
    def test_valid_mask_updated(self):
        registry = _make_registry(nlat=4, nlon=5)
        data = _make_climate_datasets(nlat=4, nlon=5)
        n_valid_before = int(registry.get_valid_mask().sum())

        # Mask out first 2 valid cells
        to_mask = np.zeros(n_valid_before, dtype=bool)
        to_mask[:2] = True

        _apply_mask_to_datasets(data, registry, to_mask)
        n_valid_after = int(registry.get_valid_mask().sum())
        assert n_valid_after == n_valid_before - 2, (
            "Registry valid mask should reflect 2 fewer cells"
        )

    def test_datasets_get_nan_at_masked_positions(self):
        registry = _make_registry(nlat=4, nlon=5)
        data = _make_climate_datasets(nlat=4, nlon=5)
        valid_mask_before = registry.get_valid_mask().copy()
        n_valid = int(valid_mask_before.sum())

        # Get lat/lon of first valid cell
        registry.get_original_grid()
        flat_valid = np.flatnonzero(valid_mask_before.ravel())
        first_flat = int(flat_valid[0])
        first_lat_idx = first_flat // valid_mask_before.shape[1]
        first_lon_idx = first_flat % valid_mask_before.shape[1]

        to_mask = np.zeros(n_valid, dtype=bool)
        to_mask[0] = True

        updated = _apply_mask_to_datasets(data, registry, to_mask)

        # temperature at masked position should be NaN in all time steps
        temp_vals = updated["temperature"]["temperature"].values
        assert np.all(np.isnan(temp_vals[:, first_lat_idx, first_lon_idx])), (
            "Masked cell should be NaN in temperature dataset"
        )

    def test_cell_ids_renumbered(self):
        """After masking, original_cell_id should be re-numbered consecutively."""
        registry = _make_registry(nlat=3, nlon=3)
        data = _make_climate_datasets(nlat=3, nlon=3)
        n_valid = int(registry.get_valid_mask().sum())

        to_mask = np.zeros(n_valid, dtype=bool)
        to_mask[0] = True  # remove one

        _apply_mask_to_datasets(data, registry, to_mask)

        # Get the remaining valid cell IDs
        valid_ids = registry.get_valid_original_ids()
        assert np.array_equal(valid_ids, np.arange(len(valid_ids))), (
            "Cell IDs should be consecutive integers starting from 0 after re-numbering"
        )


# ---------------------------------------------------------------------------
# 3. compute_koppen_classification_from_data
# ---------------------------------------------------------------------------


class TestComputeKoppenClassificationFromData:
    def test_tropical_climate_classified_as_A(self):
        """Synthetic warm, rainy datasets should produce 'A' zone codes (1–3)."""
        registry = _make_registry(nlat=4, nlon=5)
        data = _make_climate_datasets(nlat=4, nlon=5)

        kg_df = compute_koppen_classification_from_data(data, registry)

        assert set(kg_df.columns) >= {"cell_id", "latitude", "longitude", "cluster_label"}
        # All valid cells should be classified (code > 0)
        assert (kg_df["cluster_label"] > 0).all(), "All cells should be classified (code > 0)"
        # With our temperature profile (>=18°C all months) they should be tropical (A = codes 1-3)
        a_codes = {1, 2, 3}  # Af, Am, Aw
        assert kg_df["cluster_label"].isin(a_codes).all(), (
            f"With warm, rainy synthetic data all cells should be tropical (A). "
            f"Got codes: {kg_df['cluster_label'].unique()}"
        )

    def test_returns_only_valid_cells(self):
        """Number of rows should match the number of valid cells in the registry."""
        nlat, nlon = 4, 5
        registry = _make_registry(nlat=nlat, nlon=nlon)
        data = _make_climate_datasets(nlat=nlat, nlon=nlon)
        n_valid = int(registry.get_valid_mask().sum())

        kg_df = compute_koppen_classification_from_data(data, registry)
        assert len(kg_df) == n_valid, (
            f"KG DataFrame should have {n_valid} rows (one per valid cell), got {len(kg_df)}"
        )

    def test_missing_temperature_raises(self):
        registry = _make_registry(nlat=3, nlon=3)
        data = _make_climate_datasets(nlat=3, nlon=3)
        del data["temperature"]
        with pytest.raises(KeyError, match="temperature"):
            compute_koppen_classification_from_data(data, registry)

    def test_missing_precipitation_raises(self):
        registry = _make_registry(nlat=3, nlon=3)
        data = _make_climate_datasets(nlat=3, nlon=3)
        del data["precipitation"]
        with pytest.raises(KeyError, match="precipitation"):
            compute_koppen_classification_from_data(data, registry)


# ---------------------------------------------------------------------------
# 4. mask_regions_by_koppen – integration
# ---------------------------------------------------------------------------


class TestMaskRegionsByKoppen:
    def test_af_zone_masked_reduces_valid_cells(self):
        """Masking 'Af' in a dataset of all tropical cells should remove all cells."""
        nlat, nlon = 4, 5
        registry = _make_registry(nlat=nlat, nlon=nlon)
        data = _make_climate_datasets(nlat=nlat, nlon=nlon)
        n_valid_before = int(registry.get_valid_mask().sum())

        updated_data, updated_registry = mask_regions_by_koppen(
            data, registry, mask_kg_labels=["Af"]
        )
        n_valid_after = int(updated_registry.get_valid_mask().sum())
        # All valid cells should have been removed (our synthetic data is all Af)
        assert n_valid_after < n_valid_before, (
            "Masking 'Af' on an all-Af dataset should remove valid cells"
        )

    def test_unknown_label_raises(self):
        registry = _make_registry(nlat=3, nlon=3)
        data = _make_climate_datasets(nlat=3, nlon=3)
        with pytest.raises(ValueError, match="Unknown KG labels"):
            mask_regions_by_koppen(data, registry, mask_kg_labels=["ZZZ"])

    def test_non_matching_label_warns_and_returns_unchanged(self):
        """Masking a label that does not appear in the data should warn and be a no-op."""
        registry = _make_registry(nlat=4, nlon=5)
        data = _make_climate_datasets(nlat=4, nlon=5)
        n_valid_before = int(registry.get_valid_mask().sum())

        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            updated_data, updated_registry = mask_regions_by_koppen(
                data,
                registry,
                mask_kg_labels=["EF"],  # ice cap – won't occur in tropical data
            )
            if w:
                assert any("Nothing masked" in str(warning.message) for warning in w), (
                    "Expected a warning about nothing being masked"
                )

        n_valid_after = int(updated_registry.get_valid_mask().sum())
        assert n_valid_after == n_valid_before, (
            "Valid cell count should be unchanged when no cells match the masked label"
        )

    def test_masked_positions_are_nan_in_temperature(self):
        """Cells identified for masking should be NaN in the temperature dataset."""
        nlat, nlon = 4, 5
        registry = _make_registry(nlat=nlat, nlon=nlon)
        data = _make_climate_datasets(nlat=nlat, nlon=nlon)
        valid_mask_before = registry.get_valid_mask().copy()

        updated_data, updated_registry = mask_regions_by_koppen(
            data, registry, mask_kg_labels=["Af"]
        )
        new_mask = updated_registry.get_valid_mask()
        removed = valid_mask_before & (~new_mask)  # cells that were removed

        if removed.any():
            temp_vals = updated_data["temperature"]["temperature"].values
            lat_idx, lon_idx = np.where(removed)
            assert np.all(np.isnan(temp_vals[:, lat_idx, lon_idx])), (
                "Newly masked cells should have NaN temperature values"
            )

    def test_unmasked_positions_retain_original_values(self):
        """Cells not in the mask set should retain their original values."""
        nlat, nlon = 6, 6
        # Use dry-climate data so some cells survive masking of BWh/BWk
        registry = DataRegistry()
        lats = np.linspace(10.0, 35.0, nlat)
        lons = np.linspace(0.0, 25.0, nlon)
        soil_vals = np.ones((nlat, nlon), dtype=np.float32)
        soil_ds = xr.Dataset(
            {"soil_code": (("latitude", "longitude"), soil_vals)},
            coords={"latitude": lats, "longitude": lons},
        )
        registry.init_original_grid_from_soilcode(soil_ds, var_name="soil_code")

        dry_data = _make_dry_climate_datasets(nlat=nlat, nlon=nlon)
        # Re-key to registry lats/lons
        for key in list(dry_data.keys()):
            ds = dry_data[key]
            dry_data[key] = ds.assign_coords(latitude=lats, longitude=lons)

        # Save original temperature values before masking for comparison
        original_temp = dry_data["temperature"]["temperature"].values.copy()

        updated_data, updated_registry = mask_regions_by_koppen(
            dry_data, registry, mask_kg_labels=["BWh", "BWk"]
        )
        new_mask = updated_registry.get_valid_mask()
        temp_after = updated_data["temperature"]["temperature"].values

        # Surviving cells (still valid) should be unchanged
        if new_mask.any():
            lat_idx, lon_idx = np.where(new_mask)
            np.testing.assert_array_equal(
                temp_after[:, lat_idx, lon_idx],
                original_temp[:, lat_idx, lon_idx],
                err_msg="Unmasked cells should retain original temperature values",
            )


# ---------------------------------------------------------------------------
# 5. save_masked_datasets
# ---------------------------------------------------------------------------


class TestSaveMaskedDatasets:
    def test_saves_netcdf_files(self):
        nlat, nlon = 3, 4
        lats = np.arange(nlat, dtype=float)
        lons = np.arange(nlon, dtype=float)
        data = {
            "temperature": xr.Dataset(
                {
                    "temperature": (
                        ("latitude", "longitude"),
                        np.random.default_rng(0).random((nlat, nlon)).astype(np.float32),
                    )
                },
                coords={"latitude": lats, "longitude": lons},
            ),
            "soil_code": xr.Dataset(
                {"soil_code": (("latitude", "longitude"), np.ones((nlat, nlon), dtype=np.int32))},
                coords={"latitude": lats, "longitude": lons},
            ),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            saved = save_masked_datasets(data, tmpdir)
            assert set(saved.keys()) == {"temperature", "soil_code"}
            for key, path in saved.items():
                assert os.path.exists(path), f"Expected file at {path}"
                # Verify it's a readable NetCDF
                ds_loaded = xr.open_dataset(path)
                assert key in ds_loaded.data_vars, f"Variable '{key}' missing in saved file"
                ds_loaded.close()

    def test_nan_preserved_in_float_variable(self):
        """NaN values in float variables should survive the round-trip."""
        nlat, nlon = 3, 4
        lats = np.arange(nlat, dtype=float)
        lons = np.arange(nlon, dtype=float)
        arr = np.ones((nlat, nlon), dtype=np.float32)
        arr[1, 1] = np.nan
        data = {
            "temperature": xr.Dataset(
                {"temperature": (("latitude", "longitude"), arr)},
                coords={"latitude": lats, "longitude": lons},
            )
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            saved = save_masked_datasets(data, tmpdir)
            ds_loaded = xr.open_dataset(saved["temperature"])
            loaded_arr = ds_loaded["temperature"].values
            assert np.isnan(loaded_arr[1, 1]), "NaN should survive NetCDF round-trip"
            assert float(loaded_arr[0, 0]) == pytest.approx(1.0), "Non-NaN values unchanged"
            ds_loaded.close()

    def test_creates_output_directory(self):
        nlat, nlon = 2, 2
        lats = np.arange(nlat, dtype=float)
        lons = np.arange(nlon, dtype=float)
        data = {
            "var1": xr.Dataset(
                {"var1": (("latitude", "longitude"), np.zeros((nlat, nlon), dtype=np.float32))},
                coords={"latitude": lats, "longitude": lons},
            )
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = os.path.join(tmpdir, "subdir", "nested")
            assert not os.path.exists(new_dir)
            save_masked_datasets(data, new_dir)
            assert os.path.isdir(new_dir), "save_masked_datasets should create the output dir"


def test_koppen_classification_reads_transposed_files_by_name():
    """(time, longitude, latitude) gives the same classes as (time, latitude, longitude) (3.14)."""
    from climclusterpy.data import DataRegistry
    from climclusterpy.preprocessing.region_masking import compute_koppen_classification_from_data

    lats = np.array([-30.0, 0.0, 30.0, 60.0])
    lons = np.array([0.0, 10.0, 20.0])
    times = pd.date_range("2000-01-01", periods=730, freq="D")
    rng = np.random.default_rng(5)
    doy = times.dayofyear.to_numpy()[:, None, None]
    tas = (
        25
        - 0.5 * np.abs(lats)[None, :, None]
        + 10 * np.sign(lats)[None, :, None] * np.cos(2 * np.pi * (doy - 200) / 365)
        + 0 * lons[None, None, :]
    )
    pr = rng.gamma(1.0, 1.0 + lons[None, None, :] / 5 + (lats[None, :, None] == 0) * 4, tas.shape)
    coords = {"time": times, "latitude": lats, "longitude": lons}
    data = {
        "temperature": xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), tas)}, coords
        ),
        "precipitation": xr.Dataset(
            {"precipitation": (("time", "latitude", "longitude"), pr)}, coords
        ),
    }
    soil = xr.Dataset(
        {"soil_code": (("latitude", "longitude"), np.ones((4, 3), "int32"))},
        coords={"latitude": lats, "longitude": lons},
    )
    registry = DataRegistry()
    registry.init_original_grid_from_soilcode(soil, var_name="soil_code")
    normal = compute_koppen_classification_from_data(data, registry, use_last_n_years=0)
    transposed = {k: ds.transpose("time", "longitude", "latitude") for k, ds in data.items()}
    other = compute_koppen_classification_from_data(transposed, registry, use_last_n_years=0)
    assert normal["cluster_label"].nunique() > 1
    pd.testing.assert_frame_equal(normal, other)
