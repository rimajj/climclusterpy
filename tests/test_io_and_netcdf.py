import os
import tempfile

import numpy as np
import xarray as xr

from climclusterpy.io import enforce_precision, inspect_structure, read_nc, write_nc


def test_write_read_roundtrip_and_inspect():
    ds = xr.Dataset(
        {"v": (("lat", "lon"), np.array([[1.0, 2.0], [3.0, 4.0]]))},
        coords={
            "lat": ("lat", np.array([0.000001, 1.000009])),
            "lon": ("lon", np.array([10.0, 11.0])),
        },
    )
    ds2 = enforce_precision(ds, lat_decimals=5, lon_decimals=5)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "test.nc")
        write_nc(ds2, path)
        info = inspect_structure(path)
        assert "dims" in info and "data_vars" in info
        # Closed before the folder is removed (Windows cannot delete an open file).
        with read_nc(path) as ds_loaded:
            np.testing.assert_allclose(ds2["v"].values, ds_loaded["v"].values)

        # var_map rename
        with read_nc(path, var_map={"v": "var"}) as ds_loaded2:
            assert "var" in ds_loaded2.data_vars
