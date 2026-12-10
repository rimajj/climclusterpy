"""
Test grid expansion for 1D cases.

Verifies that grids with only 1 latitude or 1 longitude dimension
are properly expanded to 2D by adding NaN rows/columns.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy.grid import create_regular_grid_from_dataset


def test_single_latitude_expansion():
    """Test that a grid with only 1 unique latitude gets expanded to 2D."""
    # Create a dataset with clusters all at the same latitude but different longitudes
    n_clusters = 5
    n_repeat = 3

    lats = np.full(n_clusters, 45.0)  # All same latitude
    lons = np.linspace(-120, -100, n_clusters)  # Different longitudes

    ds = xr.Dataset(
        {
            "center_lat": (["cluster"], lats),
            "center_lon": (["cluster"], lons),
            "cluster_label": (["cluster"], np.arange(n_clusters)),
        }
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create grid
        grid_lats, grid_lons, adjusted_lats, global_lons, lat_spacing, lat_offset = (
            create_regular_grid_from_dataset(
                ds,
                n_repeat,
                tmpdir,
                labels_csv=None,
                min_grid_spacing=0.1,
                max_grid_spacing=5.0,
                grid_spacing_steps=100,
            )
        )

        # Check that adjusted_lats still has original values
        assert len(np.unique(adjusted_lats)) == 1, "Should have 1 unique latitude"

        # The actual NetCDF grid should be expanded - we can't check that here
        # since it happens in create_netcdf_from_dataset, but we verified
        # the spacing and offset are calculated correctly
        assert lat_spacing > 0, "Spacing should be positive"
        assert lat_offset is not None, "Offset should be calculated"


def test_single_longitude_expansion():
    """Test that a grid with only 1 unique longitude gets expanded to 2D."""
    # Create a dataset with clusters all at the same longitude but different latitudes
    n_clusters = 5
    n_repeat = 3

    lats = np.linspace(30, 50, n_clusters)  # Different latitudes
    lons = np.full(n_clusters, -110.0)  # All same longitude

    ds = xr.Dataset(
        {
            "center_lat": (["cluster"], lats),
            "center_lon": (["cluster"], lons),
            "cluster_label": (["cluster"], np.arange(n_clusters)),
        }
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create grid
        grid_lats, grid_lons, adjusted_lats, global_lons, lat_spacing, lat_offset = (
            create_regular_grid_from_dataset(
                ds,
                n_repeat,
                tmpdir,
                labels_csv=None,
                min_grid_spacing=0.1,
                max_grid_spacing=5.0,
                grid_spacing_steps=100,
            )
        )

        # Check that latitudes are properly spaced
        assert len(np.unique(adjusted_lats)) == n_clusters, (
            f"Should have {n_clusters} unique latitudes"
        )

        # Check that longitudes are created properly
        # When all clusters have same longitude, special case creates n_repeat distinct values
        # (tiny spread around center to preserve n_repeat columns)
        assert len(global_lons) == n_repeat, (
            f"Should have {n_repeat} longitude values (special case for same lon)"
        )

        # Verify they are distinct
        assert len(np.unique(global_lons)) == n_repeat, "Longitude values should be distinct"


def test_single_cluster_expansion():
    """Test that a grid with only 1 cluster (single lat AND lon) gets expanded to 2D."""
    n_repeat = 5

    lats = np.array([42.5])
    lons = np.array([-105.0])

    ds = xr.Dataset(
        {
            "center_lat": (["cluster"], lats),
            "center_lon": (["cluster"], lons),
            "cluster_label": (["cluster"], np.array([0])),
        }
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create grid
        grid_lats, grid_lons, adjusted_lats, global_lons, lat_spacing, lat_offset = (
            create_regular_grid_from_dataset(
                ds,
                n_repeat,
                tmpdir,
                labels_csv=None,
                min_grid_spacing=0.1,
                max_grid_spacing=5.0,
                grid_spacing_steps=100,
            )
        )

        # Check that we have proper arrays
        assert len(adjusted_lats) == 1, "Should have 1 cluster"
        assert len(global_lons) == n_repeat, (
            f"Should have {n_repeat} longitude values for n_repeat spreading"
        )

        # The actual grid expansion happens in create_netcdf_from_dataset
        # Here we just verify the grid parameters are sensible
        assert lat_spacing == pytest.approx(0.1), (
            "A single point falls back to the minimum grid spacing"
        )
        assert len(grid_lats) == n_repeat, "The single cluster is spread over n_repeat cells"


def test_grid_expansion_preserves_data():
    """
    Integration test: verify that grid expansion doesn't affect valid cell data.

    This test creates a NetCDF with 1D grid, verifies expansion happened,
    and confirms that valid cells still have correct data while expanded
    dimensions are NaN.
    """
    from climclusterpy.grid.build import create_netcdf_from_dataset

    n_clusters = 3
    n_repeat = 2
    n_time = 10

    # All clusters at same latitude, different longitudes
    lats = np.full(n_clusters, 40.0)
    lons = np.array([-120.0, -110.0, -100.0])

    # Create timeseries dataset
    time_vals = pd.date_range("2015-01-01", periods=n_time, freq="D")
    vegc_data = np.random.default_rng(0).random((n_clusters, n_time)) * 100

    ds = xr.Dataset(
        {
            "center_lat": (["cluster"], lats),
            "center_lon": (["cluster"], lons),
            "cluster_label": (["cluster"], np.arange(n_clusters)),
            "VegC": (["cluster", "time"], vegc_data),
            "time": time_vals,
        }
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        # First create grid
        grid_lats, grid_lons, adjusted_lats, global_lons, lat_spacing, lat_offset = (
            create_regular_grid_from_dataset(
                ds,
                n_repeat,
                tmpdir,
                labels_csv=None,
                min_grid_spacing=0.1,
                max_grid_spacing=5.0,
                grid_spacing_steps=100,
            )
        )

        # Now create NetCDF
        create_netcdf_from_dataset(
            "VegC",
            ds,
            grid_lats,
            grid_lons,
            adjusted_lats,
            global_lons,
            n_clusters,
            n_repeat,
            tmpdir,
            "mean",
            n_clusters,
            25,
            25,
            "random",
            cluster_method="hierarchical_ward",
            lat_spacing=lat_spacing,
            lat_offset=lat_offset,
            id_mapping_csv=None,
        )

        # Load the created NetCDF
        nc_file = next(iter(Path(tmpdir).glob("VegC_*.nc")))
        ds_out = xr.open_dataset(nc_file)

        # Verify grid was expanded to 2D
        assert len(ds_out["latitude"]) >= 2, "Latitude dimension should be at least 2"
        assert len(ds_out["longitude"]) >= 2, "Longitude dimension should be at least 2"

        # Verify valid cells have data (not all NaN)
        vegc_out = ds_out["VegC"].values
        n_valid_cells = np.sum(~np.isnan(vegc_out[0, :, :]) & (vegc_out[0, :, :] != -1e32))
        assert n_valid_cells == n_clusters * n_repeat, (
            f"Should have {n_clusters * n_repeat} valid cells, got {n_valid_cells}"
        )

        # The expanded second latitude row holds no data: all clusters sit on one latitude.
        assert len(ds_out["latitude"]) > 1
        row_1 = vegc_out[0, 1, :]
        assert np.all(np.isnan(row_1) | (row_1 == -1e32))
        # The first row carries the clusters' values, each repeated n_repeat times.
        row_0 = vegc_out[0, 0, :]
        assert np.allclose(np.sort(row_0), np.sort(np.repeat(vegc_data[:, 0], n_repeat)))

        ds_out.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
