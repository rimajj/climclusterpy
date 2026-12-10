"""Merging small ecoregions into larger ones, and one ecoregion per cell.

The merge itself needs no geo stack (cells are latitude/longitude rows), so most tests run on
the light core; the end-to-end tests build tiny polygons with geopandas and skip without it.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from climclusterpy.supervision import merge_small_ecoregions
from climclusterpy.supervision.ecoregions import _one_label_per_cell


def _cells(regions: dict[int, list[tuple[float, float]]]) -> pd.DataFrame:
    rows = [
        {"latitude": lat, "longitude": lon, "cluster_label": rid}
        for rid, points in regions.items()
        for lat, lon in points
    ]
    frame = pd.DataFrame(rows)
    frame.insert(0, "cell_id", np.arange(len(frame)))
    return frame


def _block(lat0: float, lon0: float, n: int) -> list[tuple[float, float]]:
    """``n`` cells on a half-degree row starting at (lat0, lon0)."""
    return [(lat0, lon0 + 0.5 * i) for i in range(n)]


def test_small_region_goes_to_the_nearest_large_region():
    labels = _cells({1: _block(0, 0, 12), 2: _block(0, 20, 12), 3: _block(0, 6.5, 3)})
    merged, merges = merge_small_ecoregions(labels, min_cells=10)
    assert set(merged["cluster_label"]) == {1, 2}
    assert (merged.loc[labels["cluster_label"] == 3, "cluster_label"] == 1).all()
    row = merges.iloc[0]
    assert (row["source_id"], row["target_id"], row["source_cells"]) == (3, 1, 3)
    assert row["rule"] == "near_any"  # no biome or realm given
    # one degree of longitude on the equator: from the last cell of 1 (5.5) to the first of 3 (6.5)
    assert row["distance_km"] == pytest.approx(6371.0 * np.deg2rad(1.0), rel=1e-6)


def test_same_biome_and_realm_win_within_the_cap_even_when_farther():
    labels = _cells({1: _block(0, 0, 12), 2: _block(0, 10, 12), 3: _block(0, 7, 3)})
    biome = {1: "forest", 2: "grassland", 3: "grassland"}
    realm = {1: "A", 2: "A", 3: "A"}
    merged, merges = merge_small_ecoregions(labels, 10, biome=biome, realm=realm)
    # region 1 is nearer, but region 2 shares the biome and lies within 1,500 km
    assert merges.iloc[0]["target_id"] == 2
    assert merges.iloc[0]["rule"] == "near_same_biome_same_realm"
    assert merges.iloc[0][["source_biome", "target_biome"]].tolist() == ["grassland"] * 2


def test_distance_cap_beats_a_shared_biome_far_away():
    # same biome 60 degrees away (~6,700 km) loses to a different biome next door
    labels = _cells({1: _block(0, 0, 12), 2: _block(0, 70, 12), 3: _block(0, 8, 3)})
    biome = {1: "forest", 2: "grassland", 3: "grassland"}
    realm = {1: "A", 2: "A", 3: "A"}
    _, merges = merge_small_ecoregions(labels, 10, biome=biome, realm=realm)
    assert merges.iloc[0]["target_id"] == 1
    assert merges.iloc[0]["rule"] == "near_same_realm_any_biome"


def test_beyond_the_cap_the_same_biome_is_preferred_at_any_distance():
    # a remote island: nothing large within 1,500 km, so biome decides among far regions
    labels = _cells({1: _block(0, 0, 12), 2: _block(0, 100, 12), 3: _block(0, 40, 2)})
    biome = {1: "forest", 2: "grassland", 3: "grassland"}
    realm = {1: "A", 2: "B", 3: "C"}
    _, merges = merge_small_ecoregions(labels, 10, biome=biome, realm=realm)
    assert merges.iloc[0]["target_id"] == 2
    assert merges.iloc[0]["rule"] == "far_same_biome"


def test_only_large_regions_are_targets_so_no_chains_form():
    # 3 is next to 4, both small; each must land on a LARGE region, never on the other
    labels = _cells({1: _block(0, 0, 12), 3: _block(0, 7, 2), 4: _block(0, 8, 2)})
    merged, merges = merge_small_ecoregions(labels, 10)
    assert set(merged["cluster_label"]) == {1}
    assert set(merges["target_id"]) == {1}


def test_result_does_not_depend_on_row_order():
    labels = _cells(
        {1: _block(0, 0, 12), 2: _block(5, 20, 12), 3: _block(1, 9, 3), 4: _block(4, 15, 2)}
    )
    shuffled = labels.sample(frac=1.0, random_state=0)
    a, _ = merge_small_ecoregions(labels, 10)
    b, _ = merge_small_ecoregions(shuffled, 10)
    assert a.set_index("cell_id")["cluster_label"].equals(
        b.set_index("cell_id")["cluster_label"].sort_index()
    )


def test_zero_or_one_merges_nothing_and_other_columns_are_kept():
    labels = _cells({1: _block(0, 0, 12), 3: _block(0, 7, 3)})
    labels["extra"] = "kept"
    for n in (0, 1):
        merged, merges = merge_small_ecoregions(labels, n)
        assert merged.equals(labels)
        assert merges.empty
    merged, _ = merge_small_ecoregions(labels, 10)
    assert (merged["extra"] == "kept").all()


@pytest.mark.parametrize("bad", [-1, 2.5])
def test_min_cells_must_be_a_whole_number(bad):
    with pytest.raises(ValueError, match="min_cells"):
        merge_small_ecoregions(_cells({1: _block(0, 0, 3)}), bad)


def test_threshold_above_every_region_is_refused():
    with pytest.raises(ValueError, match="No ecoregion has 50 or more cells"):
        merge_small_ecoregions(_cells({1: _block(0, 0, 12), 2: _block(0, 20, 3)}), 50)


def test_a_region_without_a_biome_is_refused():
    labels = _cells({1: _block(0, 0, 12), 3: _block(0, 7, 3)})
    with pytest.raises(ValueError, match="No biome given for ecoregion"):
        merge_small_ecoregions(labels, 10, biome={1: "forest"})


def test_one_label_per_cell_keeps_the_lowest_id_and_warns(caplog):
    df = pd.DataFrame(
        {
            "cell_id": [0, 1, 1, 2],
            "latitude": [0.0, -14.25, -14.25, 1.0],
            "longitude": [0.0, -38.75, -38.75, 1.0],
            "cluster_label": [5, 442, 441, 7],
        }
    )
    with caplog.at_level("WARNING"):
        out = _one_label_per_cell(df)
    assert out["cell_id"].tolist() == [0, 1, 2]
    assert out["cluster_label"].tolist() == [5, 441, 7]
    assert "1 cell(s) matched more than one ecoregion" in caplog.text
    assert "[441, 442]" in caplog.text


# --- end to end, with real polygons ---------------------------------------------------------


def _squares(tmp_path, *, biome=True):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    frame = gpd.GeoDataFrame(
        {
            "ECO_ID": [10, 20, 30],
            "BIOME_NUM": [1, 2, 2],
            "REALM": ["A", "A", "A"],
            # 10 and 20 share the edge at longitude 5; 30 is a small square next to 20
            "geometry": [box(0, 0, 5, 5), box(5, 0, 10, 5), box(10, 0, 11, 1)],
        },
        crs="EPSG:4326",
    )
    if not biome:
        frame = frame.drop(columns=["BIOME_NUM", "REALM"])
    path = os.path.join(tmp_path, "squares.shp")
    frame.to_file(path)
    return path


def _registry(lats, lons):
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    grid = SimpleNamespace(latitudes=lats, longitudes=lons, cell_ids=np.arange(len(lats)))
    return SimpleNamespace(get_valid_lat_lon=lambda: (lats, lons), get_original_grid=lambda: grid)


@pytest.mark.geo
def test_a_cell_on_a_shared_border_gets_one_label(tmp_path):
    from climclusterpy.supervision import assign_cells_to_ecoregions, load_ecoregions_shapefile

    gdf = load_ecoregions_shapefile(_squares(tmp_path))
    out = assign_cells_to_ecoregions(_registry([2.25, 2.25], [5.0, 2.25]), gdf)
    assert out["cell_id"].tolist() == [0, 1]
    assert out["cluster_label"].tolist() == [10, 10]


@pytest.mark.geo
def test_assignment_merges_by_default_only_when_asked_and_caches_each_separately(tmp_path):
    from climclusterpy.supervision import perform_ecoregion_assignment

    shp = _squares(tmp_path)
    # 4 cells in 10, 4 in 20, 1 in 30 (the small square)
    lats = [1, 2, 3, 4, 1, 2, 3, 4, 0.5]
    lons = [1, 1, 1, 1, 6, 6, 6, 6, 10.5]
    registry = _registry(lats, lons)
    out = str(tmp_path / "out")

    raw = perform_ecoregion_assignment(registry, shp, out)
    assert raw["n_clusters"] == 3 and raw["merges_csv"] is None

    merged = perform_ecoregion_assignment(registry, shp, out, min_cells=2)
    assert merged["n_clusters"] == 2 and merged["labels_csv"] != raw["labels_csv"]
    labels = pd.read_csv(merged["labels_csv"]).sort_values("cell_id")
    assert labels["cluster_label"].tolist()[-1] == 20  # same biome, adjacent
    merges = pd.read_csv(merged["merges_csv"])
    assert merges[["source_id", "target_id", "rule"]].values.tolist() == [
        [30, 20, "near_same_biome_same_realm"]
    ]

    # each is read back for its own settings, never the other's
    assert perform_ecoregion_assignment(registry, shp, out)["labels_csv"] == raw["labels_csv"]
    again = perform_ecoregion_assignment(registry, shp, out, min_cells=2)
    assert again["labels_csv"] == merged["labels_csv"] and again["n_clusters"] == 2


@pytest.mark.geo
def test_without_biome_and_realm_columns_distance_alone_decides(tmp_path):
    from climclusterpy.supervision import perform_ecoregion_assignment

    shp = _squares(tmp_path, biome=False)
    registry = _registry([1, 2, 3, 1, 2, 3, 0.5], [1, 1, 1, 6, 6, 6, 10.5])
    result = perform_ecoregion_assignment(registry, shp, str(tmp_path / "o"), min_cells=2)
    merges = pd.read_csv(result["merges_csv"])
    assert merges[["source_id", "target_id", "rule"]].values.tolist() == [[30, 20, "near_any"]]
