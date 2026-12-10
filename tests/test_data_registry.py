import numpy as np
import pandas as pd
import xarray as xr

from climclusterpy import DataRegistry


def _soil_ds(lat, lon):
    data = np.random.RandomState(0).randn(len(lat), len(lon))
    # Tests now use canonical 'soil_code' variable name
    return xr.Dataset(
        {"soil_code": (("latitude", "longitude"), data)}, coords={"latitude": lat, "longitude": lon}
    )


def _var_on_original(lat, lon):
    t = np.arange(3)
    data = np.random.RandomState(1).randn(3, len(lat), len(lon))
    return xr.Dataset(
        {"var": (("time", "latitude", "longitude"), data)},
        coords={"time": t, "latitude": lat, "longitude": lon},
    )


def test_original_grid_init_and_align():
    lat = np.array([10.0, 11.0])
    lon = np.array([20.0, 21.0, 22.0])
    reg = DataRegistry()
    reg.init_original_grid_from_soilcode(_soil_ds(lat, lon))
    og = reg.get_original_grid()
    assert og.cell_ids.shape == (2, 3)
    ds = _var_on_original(lat + 0.01, lon + 0.01)
    aligned = reg.align_to_original(ds)
    assert aligned["original_cell_id"].shape == (2, 3)


def test_artificial_grid_projection_and_mapping():
    lat = np.array([0.0, 1.0])
    lon = np.array([10.0, 11.0])
    reg = DataRegistry()
    reg.init_original_grid_from_soilcode(_soil_ds(lat, lon))
    # artificial grid doubled horizontally
    alat = np.array([0.0, 1.0])
    alon = np.array([10.0, 10.5, 11.0, 11.5])
    # mapping: repeat each original cell twice (simple mapping for test)
    orig_ids = reg.get_original_grid().cell_ids.ravel()
    new_ids = np.arange(alat.size * alon.size)
    # size mismatch is ok: mapping may contain subset; here resize to grid in attach_new_cell_id
    mp = pd.DataFrame(
        {"new_cell_id": new_ids, "original_cell_id": np.resize(orig_ids, new_ids.size)}
    )
    reg.set_artificial_grid(alat, alon, mp)
    ds = _var_on_original(lat, lon)
    projected = reg.project_to_artificial(ds)
    assert projected["var"].shape[1:] == (2, 4)
    with_ids = reg.attach_new_cell_id(projected)
    assert with_ids["new_cell_id"].shape == (2, 4)
