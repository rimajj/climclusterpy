import numpy as np
import pandas as pd
import xarray as xr

from climclusterpy.data import DataPaths, load_climate_and_soil_data


def make_grid(lat_vals, lon_vals):
    return np.array(lat_vals, dtype=float), np.array(lon_vals, dtype=float)


def test_load_climate_and_soil_data_alignment_and_registry(monkeypatch):
    # Build a small original soil_code grid (2x2)
    lats, lons = make_grid([0.0, 1.0], [10.0, 11.0])
    soiltexture = xr.DataArray(
        np.array([[1, 2], [3, 4]], dtype=float),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
    )
    soil_code_ds = xr.Dataset({"soiltexture": soiltexture})

    # Climate datasets share the same grid and include a time dimension
    time = pd.date_range("2000-01-01", periods=3, freq="MS")

    def make_climate(var_name):
        data = xr.DataArray(
            np.random.default_rng(0).random((2, 2, 3)),
            dims=("latitude", "longitude", "time"),
            coords={"latitude": lats, "longitude": lons, "time": time},
        )
        return xr.Dataset({var_name: data})

    precipitation_ds = make_climate("tpr")
    temperature_ds = make_climate("TMean")
    swr_ds = make_climate("SWR")
    lwr_ds = make_climate("LWR")

    # Soil depth on the exact same grid (no interpolation permitted by loader)
    soild = xr.DataArray(
        np.array([[5, 6], [7, 8]], dtype=float),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
    )
    soil_depth_ds = xr.Dataset({"soild": soild})

    # Map fake paths to datasets
    mapping = {
        "precip.nc": precipitation_ds,
        "temp.nc": temperature_ds,
        "swr.nc": swr_ds,
        "lwr.nc": lwr_ds,
        "soil_code.nc": soil_code_ds,
        "soil_depth.nc": soil_depth_ds,
    }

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

    climate_data, registry = load_climate_and_soil_data(paths)

    # Registry initialized from soil_code
    orig = registry.get_original_grid()
    assert np.array_equal(orig.latitudes, lats)
    assert np.array_equal(orig.longitudes, lons)

    # All returned datasets are aligned to original and have original_cell_id
    for key in [
        "precipitation",
        "temperature",
        "short_wave_radiation",
        "long_wave_radiation",
        "soil_code",
        "soil_depth",
    ]:
        ds = climate_data[key]
        assert "original_cell_id" in ds
        assert np.array_equal(ds["latitude"].values, lats)
        assert np.array_equal(ds["longitude"].values, lons)
