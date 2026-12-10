"""The two coordinate canonicalizers are public, in ``climclusterpy.data``.

They are the operation *every* caller performs before joining two grids: round to a fixed
precision, cast to a fixed dtype, rename to canonical names.

The behavioural assertions here are deliberate: a re-export that promoted the *name* while
the function silently stopped canonicalizing would satisfy an import test and still corrupt
a join.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

import climclusterpy.data as ccp
from climclusterpy.data.coords import COORD_DTYPE


def test_both_symbols_are_public_in_the_data_package():
    for name in ("standardize_coordinates", "standardize_dataset_coordinates"):
        assert hasattr(ccp, name), f"{name} is not reachable as climclusterpy.data.{name}"
        assert name in ccp.__all__, f"{name} is importable but absent from __all__"


def test_standardize_coordinates_rounds_and_casts():
    out = ccp.standardize_coordinates([0.1250001, -49.7499999])
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.dtype(COORD_DTYPE)
    np.testing.assert_allclose(out, [0.125, -49.75], atol=1e-9)


def test_standardize_coordinates_preserves_a_series_and_its_index():
    """Cell identity is usually carried by the index; losing it silently misaligns a join."""
    s = pd.Series([1.2300001, 4.5599999], index=[7, 9], name="latitude")
    out = ccp.standardize_coordinates(s)
    assert isinstance(out, pd.Series)
    assert list(out.index) == [7, 9]
    assert out.name == "latitude"


def test_standardize_dataset_coordinates_renames_rounds_and_wraps_longitude():
    """The three things it does at once, each of which a caller would otherwise redo."""
    ds = xr.Dataset(
        {"vegc": (("lat", "lon"), np.zeros((2, 2), dtype=np.float32))},
        coords={"lat": [0.2500001, 1.7499999], "lon": [10.25, 350.25]},
    )
    out = ccp.standardize_dataset_coordinates(ds)

    assert "latitude" in out.coords and "longitude" in out.coords
    assert "lat" not in out.coords and "lon" not in out.coords
    np.testing.assert_allclose(out["latitude"].values, [0.25, 1.75], atol=1e-9)
    # 350.25 is east of the antimeridian in [0, 360]; the CLM tools require [-180, 180].
    np.testing.assert_allclose(out["longitude"].values, [10.25, -9.75], atol=1e-9)


def test_standardize_dataset_coordinates_names_the_missing_coordinate():
    ds = xr.Dataset({"vegc": (("a", "b"), np.zeros((1, 1)))}, coords={"a": [0], "b": [0]})
    try:
        ccp.standardize_dataset_coordinates(ds)
    except ValueError as exc:
        assert "latitude" in str(exc)
        assert "Available" in str(exc), "the error must list what it did find"
    else:
        raise AssertionError("a dataset with no recognizable lat/lon must raise")
