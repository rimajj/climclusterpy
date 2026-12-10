"""Choosing one real cell to stand for each cluster (``timeseries.representative``).

The world here is a 3 x 2 grid whose six cells carry levels 0, 1, 5, 10, 13 and 14. Cluster
0 is the top three cells (mean 2, so the cell at level 1 is nearest), cluster 1 the bottom
three (mean 12.3, so the cell at level 13 is nearest). Soil codes and depths differ per cell so
it is visible which cell or which majority a value came from.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy.data import DataRegistry
from climclusterpy.timeseries import (
    extract_representative_cells,
    get_most_common_soil,
    load_and_clean_cluster_labels,
    sample_cluster_indices,
    select_representative_by_features,
)
from climclusterpy.timeseries.representative import (
    _select_representative_by_precomputed_cells,
    draw_random_cells,
    process_single_cluster,
)

LATS = np.array([0.5, 1.5, 2.5])
LONS = np.array([10.5, 11.5])
TIME = np.arange(4)
LEVEL = np.array([[0.0, 1.0], [5.0, 10.0], [13.0, 14.0]])
SOIL = np.array([[1, 2], [2, 3], [3, 3]], dtype="int32")
DEPTH = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
#: cell_id -> (lat index, lon index); ids are row-major
POS = {i * 2 + j: (i, j) for i in range(3) for j in range(2)}
CLUSTER_OF = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}


def _labels(with_cell_id=True) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "cell_id": list(POS),
            "cluster_label": [CLUSTER_OF[c] for c in POS],
            "latitude": [LATS[i] for i, _ in POS.values()],
            "longitude": [LONS[j] for _, j in POS.values()],
        }
    )
    return df if with_cell_id else df.drop(columns="cell_id")


def _field(name, values):
    data = values[None, :, :] + 0.1 * TIME[:, None, None]
    return xr.Dataset(
        {name: (("time", "latitude", "longitude"), data)},
        coords={"time": TIME, "latitude": LATS, "longitude": LONS},
    )


def _climate():
    return {"temperature": _field("temperature", LEVEL), "precipitation": _field("pr", 2 * LEVEL)}


def _grid(name, values, lat="latitude", lon="longitude"):
    return xr.Dataset({name: ((lat, lon), values)}, coords={lat: LATS, lon: LONS})


def _soil_tables(name="soil_code"):
    ds = _grid(name, SOIL)
    return ds.to_dataframe().reset_index(), ds


def _features(**extra) -> pd.DataFrame:
    df = _labels(with_cell_id=False).drop(columns="cluster_label")
    df["f1"] = [LEVEL[p] for p in POS.values()]
    for name, values in extra.items():
        df[name] = values
    return df


def _cells(cluster, with_cell_id=True):
    df = _labels(with_cell_id)
    return df[df["cluster_label"] == cluster]


def _one(cluster=0, *, method="precomputed_features", soil=True, depth=None, **kw):
    df_soil, ds_soil = _soil_tables() if soil else (None, None)
    kw.setdefault("features_df", _features())
    return process_single_cluster(
        cluster,
        kw.pop("cells", _cells(cluster)),
        kw.pop("climate", _climate()),
        df_soil_code=kw.pop("df_soil_code", df_soil),
        soil_code_data=kw.pop("soil_code_data", ds_soil),
        soildepth_data=depth,
        selection_method=method,
        **kw,
    )


# --- get_most_common_soil -------------------------------------------------------------------


def test_most_common_soil_is_the_mode():
    assert get_most_common_soil([3, 1, 3, 2]) == 3


def test_most_common_soil_tie_goes_to_the_smallest_code():
    assert get_most_common_soil([2, 1, 2, 1]) == 1


def test_most_common_soil_ignores_missing_codes():
    assert get_most_common_soil(pd.Series([np.nan, np.nan, np.nan, 4.0, 5.0, 5.0])) == 5.0


def test_most_common_soil_reads_a_2d_dataarray():
    da = xr.DataArray([[1.0, 2.0], [2.0, np.nan]], dims=("latitude", "longitude"))
    assert get_most_common_soil(da) == 2.0


def test_most_common_soil_keeps_integer_codes_integer():
    result = get_most_common_soil(np.array([7, 7, 9], dtype="int32"))
    assert result == 7
    assert isinstance(result, np.integer)


@pytest.mark.parametrize("values", [[], [np.nan, np.nan], pd.Series([], dtype=float)])
def test_most_common_soil_of_no_codes_is_nan(values):
    assert np.isnan(get_most_common_soil(values))


# --- select_representative_by_features ------------------------------------------------------


def test_features_choose_the_member_nearest_the_cluster_centroid():
    i, j, info = select_representative_by_features(_cells(0), _features(), LATS, LONS)
    assert (i, j) == (0, 1)
    assert info == {"latitude": 0.5, "longitude": 11.5}
    i, j, _ = select_representative_by_features(_cells(1), _features(), LATS, LONS)
    assert (i, j) == (2, 0)


def test_features_of_cells_outside_the_cluster_do_not_move_the_centroid():
    """Cluster 0 alone has centroid 2; with all six cells it would be 7.2 (-> the level-5 cell)."""
    i, j, _ = select_representative_by_features(_cells(0), _features(), LATS, LONS)
    assert LEVEL[i, j] == 1.0


def test_features_ignore_metadata_columns():
    # As features, these would pull the choice to the level-0 cell (row 0, column 0).
    meta = [0, 1000, -1000, 0, 0, 0]
    feats = _features(ecoregion_id=meta, cluster_label=meta)
    cells = _cells(0)[["latitude", "longitude"]]
    i, j, _ = select_representative_by_features(cells, feats, LATS, LONS)
    assert (i, j) == (0, 1)


def test_features_use_every_feature_column():
    # f2 makes the level-5 cell the one nearest the 2-D centroid (2, 0).
    feats = _features(f2=[10.0, -10.0, 0.0, 0.0, 0.0, 0.0])
    i, j, _ = select_representative_by_features(_cells(0), feats, LATS, LONS)
    assert (i, j) == (1, 0)


def test_features_tie_goes_to_the_first_cell_in_table_order():
    feats = _features()
    feats.loc[:1, "f1"] = [-1.0, 1.0]  # both one unit from the centroid of the first two cells
    cells = _cells(0).iloc[:2]
    i, j, _ = select_representative_by_features(cells, feats, LATS, LONS)
    assert (i, j) == (0, 0)


def test_features_on_other_coordinates_are_refused():
    feats = _features()
    feats["latitude"] += 0.25
    with pytest.raises(ValueError, match="coordinate mismatch"):
        select_representative_by_features(_cells(0), feats, LATS, LONS)


def test_features_table_without_feature_columns_is_refused():
    feats = _features().drop(columns="f1")
    with pytest.raises(ValueError, match="No feature columns"):
        select_representative_by_features(_cells(0), feats, LATS, LONS)


def test_features_ignore_cell_ids_present_in_both_tables():
    ids = [0, 100, 50]  # as features, these ids would favour the level-5 cell (id 50)
    cells = _cells(0).assign(cell_id=ids)
    feats = _features()
    feats.insert(0, "cell_id", [*ids, 3, 4, 5])
    i, j, _ = select_representative_by_features(cells, feats, LATS, LONS)
    assert (i, j) == (0, 1)


# --- precomputed cells ----------------------------------------------------------------------


def _rep_table(*rows):
    return pd.DataFrame(rows, columns=["cluster_label", "latitude", "longitude"])


def test_precomputed_cell_is_used_as_given():
    table = _rep_table((0, 2.5, 10.5), (1, 0.5, 11.5))
    i, j, info = _select_representative_by_precomputed_cells(1, table, LATS, LONS)
    assert (i, j) == (0, 1)
    assert info == {"latitude": 0.5, "longitude": 11.5}


def test_precomputed_cells_must_cover_every_cluster():
    with pytest.raises(ValueError, match="No precomputed representative cell for cluster 7"):
        _select_representative_by_precomputed_cells(7, _rep_table((0, 0.5, 10.5)), LATS, LONS)


def test_precomputed_cell_off_the_climate_grid_is_refused():
    with pytest.raises(ValueError, match="is not on the climate grid"):
        _select_representative_by_precomputed_cells(0, _rep_table((0, 0.7, 10.5)), LATS, LONS)


# --- process_single_cluster -----------------------------------------------------------------


def test_one_cluster_returns_the_chosen_cells_timeseries_and_soil():
    info, ts, _clat, _clon = _one(0, depth=_grid("soil_depth", DEPTH))
    assert info["cluster_label"] == 0
    assert (info["latitude"], info["longitude"]) == (0.5, 11.5)
    np.testing.assert_allclose(ts["temperature"], 1.0 + 0.1 * TIME)
    np.testing.assert_allclose(ts["precipitation"], 2.0 + 0.1 * TIME)
    assert info["soil_code"] == 2  # majority of codes 1, 2, 2
    assert info["soil_depth"] == pytest.approx(0.2)  # the chosen cell's own depth


def test_timeseries_distance_chooses_the_member_nearest_the_mean_series():
    info, ts, _, _ = _one(1, method="timeseries_distance", features_df=None)
    assert (info["latitude"], info["longitude"]) == (2.5, 10.5)
    np.testing.assert_allclose(ts["temperature"], 13.0 + 0.1 * TIME)


def test_timeseries_distance_uses_the_given_distance_metric():
    # cityblock and euclidean agree here; an unknown metric must reach scipy and fail there.
    info, _, _, _ = _one(0, method="timeseries_distance", distance_metric="cityblock")
    assert (info["latitude"], info["longitude"]) == (0.5, 11.5)
    with pytest.raises(ValueError):
        _one(0, method="timeseries_distance", distance_metric="no-such-metric")


def test_variable_inside_a_dataset_is_found_by_name_or_by_partial_name():
    exact = _field("temperature", LEVEL)
    exact["other"] = exact["temperature"] * 0 - 99
    partial = _field("tas_adjusted", 3 * LEVEL)
    partial["zzz"] = partial["tas_adjusted"] * 0 - 99
    unknown = _field("alpha", 5 * LEVEL)
    unknown["beta"] = unknown["alpha"] * 0 - 99
    climate = {"temperature": exact, "tas": partial, "wind": unknown}
    for method in ("precomputed_features", "timeseries_distance"):
        info, ts, _, _ = _one(0, method=method, climate=climate)
        assert (info["latitude"], info["longitude"]) == (0.5, 11.5)
        np.testing.assert_allclose(ts["temperature"], 1.0 + 0.1 * TIME)
        np.testing.assert_allclose(ts["tas"], 3.0 + 0.1 * TIME)
        np.testing.assert_allclose(ts["wind"], 5.0 + 0.1 * TIME)  # first variable


def test_cluster_center_keeps_the_sign_of_the_median_absolute_latitude():
    cells = pd.DataFrame({"latitude": [-10.0, 2.0, 8.0], "longitude": [1.0, 2.0, 6.0]})
    climate = {
        "t": xr.Dataset(
            {"t": (("time", "latitude", "longitude"), np.zeros((1, 3, 3)))},
            coords={"time": [0], "latitude": [-10.0, 2.0, 8.0], "longitude": [1.0, 2.0, 6.0]},
        )
    }
    _, _, clat, clon = process_single_cluster(
        0, cells, climate, selection_method="timeseries_distance"
    )
    assert clat == 8.0  # |lat| median is 8 -> the +8 cell
    assert clon == pytest.approx(3.0)
    cells["latitude"] = [-10.0, 2.0, -8.0]
    climate["t"] = climate["t"].assign_coords(latitude=[-10.0, 2.0, -8.0])
    _, _, clat, _ = process_single_cluster(
        0, cells, climate, selection_method="timeseries_distance"
    )
    assert clat == -8.0


def test_unknown_selection_method_is_refused():
    with pytest.raises(ValueError, match="Unknown selection_method: medoid"):
        _one(0, method="medoid")


def test_features_method_needs_a_feature_table():
    with pytest.raises(ValueError, match="features_df must be provided"):
        _one(0, features_df=None)


def test_precomputed_cells_method_needs_the_table():
    with pytest.raises(ValueError, match="representative_cells must be provided"):
        _one(0, method="precomputed_cells")


def test_random_choice_is_a_member_and_reproducible_for_a_seeded_generator():
    picks = [
        _one(1, method="random", rng=np.random.default_rng(seed))[0]["latitude"]
        for seed in (5, 5, 6, 7, 8, 9, 10)
    ]
    assert picks[0] == picks[1]
    assert set(picks) <= {1.5, 2.5}
    info, _, _, _ = _one(1, method="random")  # no generator given
    assert info["latitude"] in {1.5, 2.5}


def test_random_choice_uses_its_own_soil_not_the_cluster_majority():
    table = _rep_table((0, 0.5, 10.5))  # the code-1 cell of a code-2-majority cluster
    info, _, _, _ = _one(0, method="random", representative_cells=table)
    assert info["soil_code"] == 1
    info, _, _, _ = _one(0, method="precomputed_cells", representative_cells=table)
    assert info["soil_code"] == 2


@pytest.mark.parametrize("method", ["random", "precomputed_cells"])
@pytest.mark.parametrize(
    ("var", "expected"), [("soiltexture", 1), ("soil_class", 1), ("texture", None)]
)
def test_soil_code_variable_found_under_other_names(method, var, expected):
    """Older inputs name the soil field ``soiltexture``; any ``soil*`` name is accepted."""
    table = _rep_table((0, 0.5, 10.5))
    df = _soil_tables()[0]
    df["soil_code"] = np.nan  # no majority available -> the chosen cell's own code is read
    info, _, _, _ = _one(
        0,
        method=method,
        representative_cells=table,
        df_soil_code=df,
        soil_code_data=_grid(var, SOIL),
    )
    if expected is None:
        assert np.isnan(info["soil_code"])
    else:
        assert info["soil_code"] == expected


def test_no_soil_input_reports_missing_soil():
    info, _, _, _ = _one(0, soil=False)
    assert np.isnan(info["soil_code"])
    assert np.isnan(info["soil_depth"])


def test_soil_majority_by_cell_id_when_the_soil_table_has_ids():
    df = pd.DataFrame({"original_cell_id": list(POS), "soiltexture": [9, 9, 4, 4, 4, 4]})
    info, _, _, _ = _one(0, df_soil_code=df)
    assert info["soil_code"] == 9
    df = df.rename(columns={"original_cell_id": "cell_id", "soiltexture": "soil_code"})
    info, _, _, _ = _one(0, df_soil_code=df)
    assert info["soil_code"] == 9


def test_soil_majority_by_coordinates_when_the_cells_have_no_id():
    info, _, _, _ = _one(0, cells=_cells(0, with_cell_id=False))
    assert info["soil_code"] == 2


def test_soil_table_with_ids_but_no_code_column_falls_back_to_the_chosen_cell():
    df = pd.DataFrame({"cell_id": list(POS), "something": 0})
    info, _, _, _ = _one(0, df_soil_code=df)
    assert info["soil_code"] == 2  # the chosen cell (0.5, 11.5) has code 2


def test_soil_depth_read_on_lpjml_style_coordinate_names():
    depth = _grid("soildepth", DEPTH, lat="lat", lon="lon")
    info, _, _, _ = _one(1, depth=depth)
    assert info["soil_depth"] == pytest.approx(0.5)


def test_missing_soil_depth_stays_missing():
    depth = DEPTH.copy()
    depth[0, 1] = np.nan
    info, _, _, _ = _one(0, depth=_grid("soil_depth", depth))
    assert np.isnan(info["soil_depth"])
    info, _, _, _ = _one(0, depth=xr.Dataset(coords={"latitude": LATS, "longitude": LONS}))
    assert np.isnan(info["soil_depth"])


def test_soil_depth_under_a_name_without_soil_is_read():
    info, _, _, _ = _one(0, depth=_grid("depth", DEPTH))
    assert info["soil_depth"] == pytest.approx(0.2)


def test_soil_depth_dataset_with_several_unnamed_variables_is_refused():
    depth = _grid("depth", DEPTH)
    depth["other"] = depth["depth"] * 2
    with pytest.raises(ValueError, match=r"Cannot tell which variable.*\['depth', 'other'\]"):
        _one(0, depth=depth)


def test_soil_depth_is_preferred_over_another_soil_variable():
    depth = _grid("soil_code", DEPTH * 100)
    depth["soil_depth"] = _grid("soil_depth", DEPTH)["soil_depth"]
    info, _, _, _ = _one(0, depth=depth)
    assert info["soil_depth"] == pytest.approx(0.2)


# --- draw_random_cells ----------------------------------------------------------------------


def test_random_draw_is_one_member_per_cluster_and_reproducible():
    a = draw_random_cells([1, 0], _labels(), random_seed=3)
    b = draw_random_cells([1, 0], _labels(), random_seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert list(a["cluster_label"]) == [1, 0]
    assert list(a.columns) == ["cluster_label", "latitude", "longitude", "cell_id"]
    for _, row in a.iterrows():
        assert CLUSTER_OF[row["cell_id"]] == row["cluster_label"]
        i, j = POS[row["cell_id"]]
        assert (row["latitude"], row["longitude"]) == (LATS[i], LONS[j])


def test_random_draw_varies_with_the_seed():
    draws = {tuple(draw_random_cells([0, 1], _labels(), s)["cell_id"]) for s in range(20)}
    assert len(draws) > 1


def test_random_draw_without_cell_ids():
    out = draw_random_cells([0], _labels(with_cell_id=False), random_seed=0)
    assert list(out.columns) == ["cluster_label", "latitude", "longitude"]


def test_random_draw_from_an_empty_cluster_is_refused():
    with pytest.raises(ValueError, match="Cluster 5 has no cells"):
        draw_random_cells([0, 5], _labels(), random_seed=0)


# --- extract_representative_cells ----------------------------------------------------------


def _extract(**kw):
    df_soil, ds_soil = _soil_tables()
    args = dict(
        clusters=[0, 1],
        df_labels=_labels(),
        preprocessed_climate_data=_climate(),
        df_soil_code=df_soil,
        soil_code_data=ds_soil,
        soildepth_data=_grid("soil_depth", DEPTH),
        n_jobs=1,
        features_df=_features(),
    )
    args.update(kw)
    return extract_representative_cells(**args)


def _chosen(ds):
    return list(zip(ds["latitude"].values.tolist(), ds["longitude"].values.tolist()))


def test_extract_builds_one_entry_per_cluster():
    ds = _extract(n_jobs=2)
    assert ds["temperature"].dims == ("cluster", "time")
    np.testing.assert_array_equal(ds["cluster_label"], [0, 1])
    np.testing.assert_array_equal(ds["time"], TIME)
    assert _chosen(ds) == [(0.5, 11.5), (2.5, 10.5)]
    np.testing.assert_allclose(ds["temperature"].values, [1.0 + 0.1 * TIME, 13.0 + 0.1 * TIME])
    np.testing.assert_allclose(ds["precipitation"].values[:, 0], [2.0, 26.0])
    np.testing.assert_array_equal(ds["soil_code"], [2, 3])
    np.testing.assert_allclose(ds["soil_depth"], [0.2, 0.5])
    np.testing.assert_allclose(ds["center_lat"], [0.5, 2.5])
    np.testing.assert_allclose(ds["center_lon"], [32.5 / 3, 33.5 / 3])
    assert ds["center_lat"].attrs["units"] == "degrees_north"
    assert ds["center_lon"].attrs["units"] == "degrees_east"


def test_extract_by_timeseries_distance_agrees_with_features_here():
    ds = _extract(selection_method="timeseries_distance", features_df=None)
    assert _chosen(ds) == [(0.5, 11.5), (2.5, 10.5)]


def test_extract_honours_precomputed_cells():
    table = _rep_table((0, 0.5, 10.5), (1, 1.5, 11.5))
    ds = _extract(selection_method="precomputed_cells", representative_cells=table)
    assert _chosen(ds) == [(0.5, 10.5), (1.5, 11.5)]
    np.testing.assert_array_equal(ds["soil_code"], [2, 3])  # cluster majorities


def test_extract_random_is_reproducible_at_any_thread_count():
    one = _extract(selection_method="random", seed=11, n_jobs=1)
    many = _extract(selection_method="random", seed=11, n_jobs=3)
    assert _chosen(one) == _chosen(many)
    expected = draw_random_cells([0, 1], _labels(), 11)
    assert _chosen(one) == list(zip(expected["latitude"], expected["longitude"]))
    # each draw carries its own cell's soil
    own = [SOIL[POS[c]] for c in expected["cell_id"]]
    np.testing.assert_array_equal(one["soil_code"], own)


def test_extract_on_a_sample_chooses_among_the_sampled_cells_only():
    labels = _labels()
    sampled = sample_cluster_indices(
        {0: [0, 1, 2], 1: [3, 4, 5]}, n_samples=1, min_samples=1, seed=4
    )
    ds = _extract(selection_method="timeseries_distance", features_df=None, n_samples=1, seed=4)
    expected = [
        (labels.loc[sampled[c][0], "latitude"], labels.loc[sampled[c][0], "longitude"])
        for c in (0, 1)
    ]
    assert _chosen(ds) == expected


def test_extract_without_soil_inputs_reports_missing_soil():
    ds = _extract(df_soil_code=None, soil_code_data=None, soildepth_data=None)
    assert np.isnan(ds["soil_code"].values).all()
    assert np.isnan(ds["soil_depth"].values).all()


def test_extract_needs_a_feature_table_for_the_default_method():
    with pytest.raises(ValueError, match="features_df must be provided"):
        _extract(features_df=None)


def test_extract_needs_the_table_for_precomputed_cells():
    with pytest.raises(ValueError, match="representative_cells must be provided"):
        _extract(selection_method="precomputed_cells")


# --- load_and_clean_cluster_labels ----------------------------------------------------------


def _registry():
    land = np.ones((LATS.size, LONS.size), dtype="int8")
    land[2, 1] = 0  # cell ids 0..4; the last grid cell is ocean
    return DataRegistry.from_mask(
        xr.Dataset(
            {"mask": (("latitude", "longitude"), land)},
            coords={"latitude": LATS, "longitude": LONS},
        )
    )


def test_label_table_is_cleaned_and_placed_by_cell_id(tmp_path):
    path = tmp_path / "labels.csv"
    pd.DataFrame(
        {
            "cell_id": [0, 1, 2, 3, 4],
            "cluster_label": ["0", "x", "-1", "2.0", None],
            # stale coordinates: they must be replaced by the registry's
            "latitude": [99.0] * 5,
            "longitude": [99.0] * 5,
        }
    ).to_csv(path, index=False)
    out = load_and_clean_cluster_labels(str(path), _registry())
    assert list(out["cell_id"]) == [0, 3]
    assert list(out["cluster_label"]) == [0, 2]
    assert out["cluster_label"].dtype.kind == "i"
    assert list(out["latitude"]) == [0.5, 1.5]
    assert list(out["longitude"]) == [10.5, 11.5]


def test_label_table_without_required_columns_is_refused(tmp_path):
    path = tmp_path / "labels.csv"
    pd.DataFrame({"cell_id": [0], "cluster_label": [0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"\['latitude', 'longitude'\]"):
        load_and_clean_cluster_labels(str(path), _registry())


def test_label_table_without_cell_id_is_refused(tmp_path):
    path = tmp_path / "labels.csv"
    _labels(with_cell_id=False).to_csv(path, index=False)
    with pytest.raises(ValueError, match="'cell_id'"):
        load_and_clean_cluster_labels(str(path), _registry())


def test_label_table_with_a_repeated_cell_keeps_the_first(tmp_path, caplog):
    path = tmp_path / "labels.csv"
    pd.DataFrame(
        {"cell_id": [1, 1, 2], "cluster_label": [0, 1, 1], "latitude": 0.0, "longitude": 0.0}
    ).to_csv(path, index=False)
    with caplog.at_level(logging.WARNING, logger="climclusterpy.timeseries.representative"):
        out = load_and_clean_cluster_labels(str(path), _registry())
    assert "1 duplicate" in caplog.text
    assert list(out["cell_id"]) == [1, 2]
    assert list(out["cluster_label"]) == [0, 1]


def test_label_table_with_cells_off_the_grid_is_refused(tmp_path):
    path = tmp_path / "labels.csv"
    pd.DataFrame(
        {"cell_id": [0, 77, -1], "cluster_label": [0, 0, 1], "latitude": 0.0, "longitude": 0.0}
    ).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_and_clean_cluster_labels(str(path), _registry())
