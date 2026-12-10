"""A shapefile that does not cover the grid is refused (findings 2.7, 3.16)."""

from __future__ import annotations

import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box

from climclusterpy.data.registry import DataRegistry
from climclusterpy.supervision.ecoregions import assign_cells_to_ecoregions

pytestmark = pytest.mark.geo


def _italy():
    lat, lon = np.meshgrid(np.arange(42.25, 46.0, 0.5), np.arange(8.25, 12.0, 0.5))
    import pandas as pd

    return DataRegistry.from_cell_list(pd.DataFrame({"lat": lat.ravel(), "lon": lon.ravel()}))


def test_polygons_on_another_continent_are_refused():
    australia = gpd.GeoDataFrame(
        {"ECO_ID": [7]}, geometry=[box(130, -30, 140, -20)], crs="EPSG:4326"
    )
    with pytest.raises(ValueError, match="km"):
        assign_cells_to_ecoregions(_italy(), australia)
    # without the limit: the old behaviour, every cell gets the far polygon
    df = assign_cells_to_ecoregions(_italy(), australia, max_nearest_km=None)
    assert set(df["cluster_label"]) == {7}


def test_nearby_coast_still_takes_the_nearest_polygon():
    reg = _italy()
    land = gpd.GeoDataFrame(
        {"ECO_ID": [1, 2]},
        geometry=[box(7.9, 41.9, 10.0, 46.1), box(10.0, 41.9, 11.6, 46.1)],
        crs="EPSG:4326",
    )
    df = assign_cells_to_ecoregions(reg, land)  # the 11.75 column is ~10 km outside
    assert len(df) == 64 and set(df["cluster_label"]) == {1, 2}


def test_projected_coordinates_without_crs_are_refused():
    utm = gpd.GeoDataFrame({"ECO_ID": [1]}, geometry=[box(400000, 4600000, 700000, 5100000)])
    with pytest.raises(ValueError, match="no coordinate system"):
        assign_cells_to_ecoregions(_italy(), utm)
