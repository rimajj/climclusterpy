import numpy as np
import xarray as xr

from climclusterpy.preprocessing import align_coords, build_features


def _make_ds(lat, lon, t=4):
    time = np.arange(t)
    arr = np.random.RandomState(0).randn(t, len(lat), len(lon))
    return xr.Dataset(
        {
            "temp": (("time", "latitude", "longitude"), arr.transpose(0, 1, 2)),
            "prec": (("time", "latitude", "longitude"), arr.transpose(0, 1, 2) + 1.0),
        },
        coords={"time": time, "latitude": lat, "longitude": lon},
    )


def test_align_coords_to_dict_grid_nearest():
    src = _make_ds(lat=np.array([10.0, 10.5, 11.0]), lon=np.array([20.0, 20.5]))
    grid = {"latitudes": np.array([10.0, 11.0]), "longitudes": np.array([20.25])}
    out = align_coords(src, grid)
    assert np.allclose(out.latitude.values, grid["latitudes"])
    assert np.allclose(out.longitude.values, grid["longitudes"])
    # shape should reflect new coords
    assert out["temp"].shape[1:] == (2, 1) or out["temp"].shape == (2, 2, 1)


def test_build_features_monthly_and_normalize():
    lat = np.array([0.0, 1.0])
    lon = np.array([100.0, 101.0])
    # 6 months
    time = np.arange(6)
    data = np.tile(np.linspace(0, 5, 6)[:, None, None], (1, 2, 2))
    ds = xr.Dataset(
        {"var": (("time", "latitude", "longitude"), data)},
        coords={"time": time, "latitude": lat, "longitude": lon},
    )

    spec = {"name": "var", "temporal_agg": "monthly", "normalize": True}
    out = build_features(ds, spec)
    assert "var_monthly" in out
    # dims order (lat, lon, month)
    assert out["var_monthly"].dims[-1] == "month"
    # normalization: mean approx 0 over last axis per pixel
    vals = out["var_monthly"].values
    mu = np.nanmean(vals, axis=2)
    assert np.allclose(mu, 0.0, atol=1e-6)
