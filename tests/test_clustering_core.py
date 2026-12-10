import numpy as np
import xarray as xr

from climclusterpy.clustering.hierarchical import calculate_temporal_means


def test_calculate_temporal_means_seasonal_with_integer_time_coords():
    # Create a small synthetic DataArray with dims (latitude, longitude, time)
    lats = np.array([0.0, 1.0])
    lons = np.array([10.0, 20.0])
    time_len = 6  # 6 monthly steps -> should produce 2 seasons (Jan-Mar, Apr-Jun) in one year

    data = np.arange(lats.size * lons.size * time_len, dtype=float).reshape(
        (lats.size, lons.size, time_len)
    )

    # Use integer time coordinates to trigger _ensure_datetime_coord coercion
    time_coords = np.arange(time_len, dtype=int)

    da = xr.DataArray(
        data,
        dims=("latitude", "longitude", "time"),
        coords={"latitude": lats, "longitude": lons, "time": time_coords},
        name="testvar",
    )

    out = calculate_temporal_means(da, time_dim="time", aggregation="seasonal")

    # Expected dims after seasonal aggregation: latitude, longitude, year, season
    assert tuple(out.dims) == ("latitude", "longitude", "year", "season")

    # Expect shapes: (2 lat, 2 lon, 1 year, 2 seasons)
    assert out.shape == (2, 2, 1, 2)

    # Values should be finite numbers (no NaNs introduced by the simple synthetic data)
    assert np.isfinite(out.values).all()


from climclusterpy.clustering import compute_dendrogram, stack_feature_arrays


def _synthetic_da(time=12, lat=4, lon=3, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(lat, lon, time)).astype(np.float32)
    return xr.DataArray(
        data,
        dims=("latitude", "longitude", "time"),
        coords={
            "latitude": np.linspace(-1, 1, lat),
            "longitude": np.linspace(10, 12, lon),
            "time": np.arange(time, dtype=np.int32),
        },
        name="var",
    )


def test_calculate_temporal_means_seasonal():
    da = _synthetic_da(time=12)
    out = calculate_temporal_means(da, aggregation="seasonal")
    assert set(out.dims) == {"latitude", "longitude", "year", "season"}
    # 12 months -> 4 seasons
    assert out.sizes["season"] == 4


def test_stack_feature_arrays_shape():
    a = _synthetic_da(time=6, lat=2, lon=2)
    b = _synthetic_da(time=6, lat=2, lon=2, seed=1)
    X = stack_feature_arrays(a, b)
    # n_spatial = 4; n_time = 6; stacked features -> 12 cols
    assert X.shape == (4, 12)


def test_compute_dendrogram_returns_Z():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(6, 5))
    Z = compute_dendrogram(X)
    # linkage matrix has n_samples - 1 rows and 4 columns
    assert Z.shape == (5, 4)
