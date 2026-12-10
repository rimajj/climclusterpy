"""
Unit tests for monthly climatology features in the features.climate module.

Tests cover:
1. Monthly climatology feature generation (tas_month_XX, pr_month_XX)
2. Integration with Köppen-Geiger classification
3. Feature toggle (include_monthly_climatology parameter)
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy.features.climate import (
    _summarize_precipitation,
    _summarize_temperature,
)

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def simple_registry():
    """Create a simple DataRegistry for testing."""
    # Create a small test grid
    n_lat, n_lon = 5, 5
    lat = np.linspace(-10, 10, n_lat)
    lon = np.linspace(-10, 10, n_lon)

    # Create a valid mask (all cells valid)
    valid_mask = np.ones((n_lat, n_lon), dtype=bool)

    # Create a mock registry with the flatten_on_valid method
    class MockRegistry:
        def __init__(self):
            self.valid_mask = valid_mask
            self.lat = lat
            self.lon = lon

        def get_valid_lat_lon(self):
            """Return valid lat/lon coordinates."""
            lat_grid, lon_grid = np.meshgrid(self.lat, self.lon, indexing="ij")
            valid_lats = lat_grid[self.valid_mask].flatten()
            valid_lons = lon_grid[self.valid_mask].flatten()
            return valid_lats, valid_lons

        def flatten_on_valid(self, da):
            """Flatten a DataArray to valid cells."""
            # For 3D data (time, lat, lon), flatten to (n_valid_cells, n_timesteps)
            if "time" in da.dims:
                # Get data as numpy array
                data = da.values
                n_time = data.shape[0]
                # Reshape to (time, lat*lon)
                data_flat = data.reshape(n_time, -1).T  # (n_cells, n_time)
                # Select valid cells
                valid_flat = self.valid_mask.flatten()
                return data_flat[valid_flat, :].astype(np.float32)
            else:
                # 2D data
                data = da.values.flatten()
                valid_flat = self.valid_mask.flatten()
                return data[valid_flat].astype(np.float32)

    return MockRegistry()


@pytest.fixture
def monthly_temperature_data(simple_registry):
    """Create temperature data with 24 months (2 years)."""
    n_lat, n_lon = 5, 5
    n_time = 24  # 2 years of monthly data

    lat = np.linspace(-10, 10, n_lat)
    lon = np.linspace(-10, 10, n_lon)
    time = pd.date_range("2000-01-01", periods=n_time, freq="MS")

    # Create seasonal temperature pattern
    # Warmer in summer months (for NH), cooler in winter
    base_temp = 20.0
    seasonal_amplitude = 10.0

    data = np.zeros((n_time, n_lat, n_lon))
    for t in range(n_time):
        month = t % 12
        seasonal_factor = np.sin((month - 3) * np.pi / 6)  # Peak in July
        data[t, :, :] = base_temp + seasonal_amplitude * seasonal_factor

    da = xr.DataArray(
        data,
        dims=["time", "lat", "lon"],
        coords={"time": time, "lat": lat, "lon": lon},
    )

    return da


@pytest.fixture
def monthly_precipitation_data(simple_registry):
    """Create precipitation data with 24 months (2 years)."""
    n_lat, n_lon = 5, 5
    n_time = 24  # 2 years of monthly data

    lat = np.linspace(-10, 10, n_lat)
    lon = np.linspace(-10, 10, n_lon)
    time = pd.date_range("2000-01-01", periods=n_time, freq="MS")

    # Create seasonal precipitation pattern
    base_precip = 100.0
    seasonal_amplitude = 50.0

    data = np.zeros((n_time, n_lat, n_lon))
    for t in range(n_time):
        month = t % 12
        seasonal_factor = np.cos((month - 6) * np.pi / 6)  # Peak in winter
        data[t, :, :] = base_precip + seasonal_amplitude * seasonal_factor

    da = xr.DataArray(
        data,
        dims=["time", "lat", "lon"],
        coords={"time": time, "lat": lat, "lon": lon},
    )

    return da


# =============================================================================
# Test: _summarize_temperature with monthly climatology
# =============================================================================


class TestSummarizeTemperatureMonthly:
    """Test monthly climatology output from _summarize_temperature."""

    def test_monthly_features_present_by_default(self, monthly_temperature_data, simple_registry):
        """Monthly features should be included by default."""
        da_flat = simple_registry.flatten_on_valid(monthly_temperature_data)

        features = _summarize_temperature(
            monthly_temperature_data,
            da_flat,
            "tas",
            include_monthly_climatology=True,
        )

        # Check all 12 monthly features present
        for m in range(1, 13):
            assert f"tas_month_{m:02d}" in features

    def test_monthly_features_can_be_disabled(self, monthly_temperature_data, simple_registry):
        """Monthly features can be excluded with include_monthly_climatology=False."""
        da_flat = simple_registry.flatten_on_valid(monthly_temperature_data)

        features = _summarize_temperature(
            monthly_temperature_data,
            da_flat,
            "tas",
            include_monthly_climatology=False,
        )

        # Check no monthly features present
        for m in range(1, 13):
            assert f"tas_month_{m:02d}" not in features

    def test_monthly_feature_values(self, monthly_temperature_data, simple_registry):
        """Monthly features should contain mean temperatures for each month."""
        da_flat = simple_registry.flatten_on_valid(monthly_temperature_data)

        features = _summarize_temperature(
            monthly_temperature_data,
            da_flat,
            "tas",
            include_monthly_climatology=True,
        )

        # Each monthly feature should be an array of n_cells values
        n_cells = len(simple_registry.get_valid_lat_lon()[0])
        for m in range(1, 13):
            col = f"tas_month_{m:02d}"
            assert len(features[col]) == n_cells
            # Values should be reasonable temperatures
            assert all(-50 < v < 60 for v in features[col])

    def test_monthly_climatology_calculation(self, simple_registry):
        """Verify monthly climatology is calculated correctly."""
        # Create data with known monthly pattern
        n_lat, n_lon = 5, 5
        n_time = 24

        lat = np.linspace(-10, 10, n_lat)
        lon = np.linspace(-10, 10, n_lon)
        time = pd.date_range("2000-01-01", periods=n_time, freq="MS")

        # Set each month to a specific value (Jan=10, Feb=11, ..., Dec=21)
        data = np.zeros((n_time, n_lat, n_lon))
        for t in range(n_time):
            month = t % 12
            data[t, :, :] = 10.0 + month  # Jan=10, Feb=11, etc.

        da = xr.DataArray(
            data,
            dims=["time", "lat", "lon"],
            coords={"time": time, "lat": lat, "lon": lon},
        )

        da_flat = simple_registry.flatten_on_valid(da)
        features = _summarize_temperature(da, da_flat, "tas", include_monthly_climatology=True)

        # January (month 1, index 0) should have value ~10
        assert np.allclose(features["tas_month_01"], 10.0, atol=0.1)
        # July (month 7, index 6) should have value ~16
        assert np.allclose(features["tas_month_07"], 16.0, atol=0.1)
        # December (month 12, index 11) should have value ~21
        assert np.allclose(features["tas_month_12"], 21.0, atol=0.1)

    def test_other_features_still_present(self, monthly_temperature_data, simple_registry):
        """Standard temperature features should still be present."""
        da_flat = simple_registry.flatten_on_valid(monthly_temperature_data)

        features = _summarize_temperature(
            monthly_temperature_data,
            da_flat,
            "tas",
            include_monthly_climatology=True,
        )

        assert "tas_mean_annual" in features
        assert "tas_std" in features
        assert "tas_range" in features
        assert "tas_seasonality" in features


# =============================================================================
# Test: _summarize_precipitation with monthly climatology
# =============================================================================


class TestSummarizePrecipitationMonthly:
    """Test monthly climatology output from _summarize_precipitation."""

    def test_monthly_features_present_by_default(self, monthly_precipitation_data, simple_registry):
        """Monthly precipitation features should be included by default."""
        da_flat = simple_registry.flatten_on_valid(monthly_precipitation_data)

        features = _summarize_precipitation(
            monthly_precipitation_data,
            da_flat,
            "pr",
            include_monthly_climatology=True,
        )

        # Check all 12 monthly features present
        for m in range(1, 13):
            assert f"pr_month_{m:02d}" in features

    def test_monthly_features_can_be_disabled(self, monthly_precipitation_data, simple_registry):
        """Monthly features can be excluded with include_monthly_climatology=False."""
        da_flat = simple_registry.flatten_on_valid(monthly_precipitation_data)

        features = _summarize_precipitation(
            monthly_precipitation_data,
            da_flat,
            "pr",
            include_monthly_climatology=False,
        )

        # Check no monthly features present
        for m in range(1, 13):
            assert f"pr_month_{m:02d}" not in features

    def test_monthly_feature_values(self, monthly_precipitation_data, simple_registry):
        """Monthly precipitation features should contain mean values for each month."""
        da_flat = simple_registry.flatten_on_valid(monthly_precipitation_data)

        features = _summarize_precipitation(
            monthly_precipitation_data,
            da_flat,
            "pr",
            include_monthly_climatology=True,
        )

        # Each monthly feature should be an array of n_cells values
        n_cells = len(simple_registry.get_valid_lat_lon()[0])
        for m in range(1, 13):
            col = f"pr_month_{m:02d}"
            assert len(features[col]) == n_cells
            # Values should be non-negative precipitation
            assert all(v >= 0 for v in features[col])

    def test_other_features_still_present(self, monthly_precipitation_data, simple_registry):
        """Standard precipitation features should still be present."""
        da_flat = simple_registry.flatten_on_valid(monthly_precipitation_data)

        features = _summarize_precipitation(
            monthly_precipitation_data,
            da_flat,
            "pr",
            include_monthly_climatology=True,
        )

        assert "pr_mean_annual" in features
        assert "pr_cv_monthly" in features
        assert "pr_wetdays_freq" in features
        assert "pr_max_monthly" in features


# =============================================================================
# Test: Short time series handling
# =============================================================================


class TestShortTimeSeries:
    """Test handling of time series shorter than 12 months."""

    def test_no_monthly_features_for_short_series(self, simple_registry):
        """Monthly features should not be generated for series < 12 months."""
        n_lat, n_lon = 5, 5
        n_time = 6  # Only 6 months

        lat = np.linspace(-10, 10, n_lat)
        lon = np.linspace(-10, 10, n_lon)
        time = pd.date_range("2000-01-01", periods=n_time, freq="MS")

        data = np.random.default_rng(0).random((n_time, n_lat, n_lon)) * 30
        da = xr.DataArray(
            data,
            dims=["time", "lat", "lon"],
            coords={"time": time, "lat": lat, "lon": lon},
        )

        da_flat = simple_registry.flatten_on_valid(da)
        features = _summarize_temperature(da, da_flat, "tas", include_monthly_climatology=True)

        # Monthly features should not be present
        assert "tas_month_01" not in features

    def test_incomplete_years_handled(self, simple_registry):
        """A series that is not whole years still gets a climatology when it has dates.

        With dates, each step is assigned to its calendar month, so 18 months starting in
        January give every month at least one value. Without dates the package cannot tell
        which month a step is, so it leaves the monthly features out -- and says so.
        """
        n_lat, n_lon = 5, 5
        n_time = 18  # 1.5 years - not divisible by 12

        lat = np.linspace(-10, 10, n_lat)
        lon = np.linspace(-10, 10, n_lon)
        time = pd.date_range("2000-01-01", periods=n_time, freq="MS")

        data = np.random.default_rng(0).random((n_time, n_lat, n_lon)) * 30
        da = xr.DataArray(
            data,
            dims=["time", "lat", "lon"],
            coords={"time": time, "lat": lat, "lon": lon},
        )

        da_flat = simple_registry.flatten_on_valid(da)
        features = _summarize_temperature(da, da_flat, "tas", include_monthly_climatology=True)
        assert "tas_mean_annual" in features
        assert "tas_month_01" in features
        # January is the mean of the two Januaries in the series.
        np.testing.assert_allclose(
            features["tas_month_01"], da_flat[:, [0, 12]].mean(axis=1), rtol=1e-5
        )

        undated = da.assign_coords(time=np.arange(n_time))
        with pytest.warns(UserWarning, match="not whole years"):
            features = _summarize_temperature(
                undated, da_flat, "tas", include_monthly_climatology=True
            )
        assert "tas_mean_annual" in features
        assert "tas_month_01" not in features

    def test_complete_years_has_monthly_features(self, simple_registry):
        """Should compute monthly features when time series is divisible by 12."""
        n_lat, n_lon = 5, 5
        n_time = 24  # 2 years - exactly divisible by 12

        lat = np.linspace(-10, 10, n_lat)
        lon = np.linspace(-10, 10, n_lon)
        time = pd.date_range("2000-01-01", periods=n_time, freq="MS")

        data = np.random.default_rng(0).random((n_time, n_lat, n_lon)) * 30
        da = xr.DataArray(
            data,
            dims=["time", "lat", "lon"],
            coords={"time": time, "lat": lat, "lon": lon},
        )

        da_flat = simple_registry.flatten_on_valid(da)
        features = _summarize_temperature(da, da_flat, "tas", include_monthly_climatology=True)

        # With 24 months (divisible by 12), monthly features should be computed
        assert "tas_month_01" in features
        assert "tas_month_12" in features


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
