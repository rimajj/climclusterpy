"""Tests for DataRegistry's model-agnostic land-mask constructors (PLAN_THREE_MODELS.md §9
item 3): from_mask, from_complete_data, from_cell_list -- the counterparts to
from_soil_code for an input with no LPJmL soil-code convention.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy.data import DataRegistry

_LAT = np.array([10.0, 11.0, 12.0])
_LON = np.array([20.0, 21.0])


class TestFromMask:
    def test_nonzero_non_nan_cells_are_land(self):
        mask = xr.Dataset(
            {"mask": (("latitude", "longitude"), np.array([[1, 0], [1, 1], [0, np.nan]]))},
            coords={"latitude": _LAT, "longitude": _LON},
        )
        registry = DataRegistry.from_mask(mask)
        valid = registry.get_valid_mask()
        assert valid.tolist() == [[True, False], [True, True], [False, False]]

    def test_no_lpjml_soil_code_zero_heuristic(self):
        """Unlike from_soil_code, a 0 in the mask variable is not special-cased away."""
        mask = xr.Dataset(
            {"mask": (("latitude", "longitude"), np.array([[1, 1], [1, 1], [1, 1]]))},
            coords={"latitude": _LAT, "longitude": _LON},
        )
        registry = DataRegistry.from_mask(mask)
        assert registry.get_valid_mask().sum() == 6


class TestFromCompleteData:
    def test_land_is_where_every_input_has_data(self):
        temp = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), np.ones((2, 3, 2)))},
            coords={"time": [0, 1], "latitude": _LAT, "longitude": _LON},
        )
        prec_data = np.ones((2, 3, 2))
        prec_data[0, 2, 1] = np.nan  # one cell missing in only one input
        prec = xr.Dataset(
            {"precipitation": (("time", "latitude", "longitude"), prec_data)},
            coords={"time": [0, 1], "latitude": _LAT, "longitude": _LON},
        )
        registry = DataRegistry.from_complete_data({"temperature": temp, "precipitation": prec})
        assert registry.get_valid_mask().sum() == 5

    def test_needs_at_least_one_dataset(self):
        with pytest.raises(ValueError, match="at least one"):
            DataRegistry.from_complete_data({})


class TestFromCellList:
    def test_only_listed_cells_are_valid(self):
        df = pd.DataFrame({"lat": [10.0, 10.0, 11.0], "lon": [20.0, 21.0, 20.0]})
        registry = DataRegistry.from_cell_list(df)
        valid = registry.get_valid_mask()
        assert valid.shape == (2, 2)  # unique lat values x unique lon values
        assert valid.sum() == 3

    def test_accepts_a_csv_path(self, tmp_path):
        df = pd.DataFrame({"lat": [10.0, 11.0], "lon": [20.0, 21.0]})
        csv_path = tmp_path / "gridlist.csv"
        df.to_csv(csv_path, index=False)
        registry = DataRegistry.from_cell_list(str(csv_path))
        assert registry.get_valid_mask().sum() == 2

    def test_missing_columns_raise_a_clear_error(self):
        df = pd.DataFrame({"latitude": [10.0], "longitude": [20.0]})
        with pytest.raises(ValueError, match="missing column"):
            DataRegistry.from_cell_list(df)
