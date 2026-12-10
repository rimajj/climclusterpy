"""Unit tests for ``climclusterpy.timeseries.mean`` -- one averaged series per cluster."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy.data import DataRegistry
from climclusterpy.timeseries import (
    build_cluster_mean_timeseries,
    compute_mean_timeseries,
    find_center_cell,
)

LAT = np.array([10.0, 10.5, 11.0])
LON = np.array([20.0, 20.5, 21.0, 21.5])
N_TIME = 4


def _cube(offset: float = 0.0) -> np.ndarray:
    """(time, lat, lon) values where every cell and step is distinguishable."""
    t = np.arange(N_TIME)[:, None, None] * 100.0
    cell = np.arange(LAT.size * LON.size, dtype=float).reshape(LAT.size, LON.size)[None]
    return t + cell + offset


def _ds(values=None, dims=("time", "latitude", "longitude"), name="v", with_time=True):
    values = _cube() if values is None else values
    coords = {"latitude": LAT, "longitude": LON}
    if with_time and "time" in dims:
        coords["time"] = np.arange(N_TIME)
    return xr.Dataset({name: (dims, values)}, coords=coords)


def _labels(cells: list[tuple[int, int]], clusters: list[int], **extra) -> xr.Dataset:
    data = {
        "latitude": ("point", [LAT[i] for i, _ in cells]),
        "longitude": ("point", [LON[j] for _, j in cells]),
        "cluster_label": ("point", clusters),
    }
    data.update({k: ("point", v) for k, v in extra.items()})
    return xr.Dataset(data)


# --------------------------------------------------------- compute_mean_timeseries


def test_each_cluster_gets_the_mean_of_exactly_its_member_cells():
    ds = _ds()
    labels = _labels([(0, 0), (0, 1), (2, 3), (1, 2)], [1, 1, 2, 2])
    out = compute_mean_timeseries(ds, "v", labels)["v_mean"]

    assert out.dims == ("time", "cluster")
    assert out["cluster"].values.tolist() == [1, 2]
    cube = _cube()
    np.testing.assert_allclose(out.sel(cluster=1), (cube[:, 0, 0] + cube[:, 0, 1]) / 2)
    np.testing.assert_allclose(out.sel(cluster=2), (cube[:, 2, 3] + cube[:, 1, 2]) / 2)
    np.testing.assert_array_equal(out["time"].values, np.arange(N_TIME))


def test_lat_lon_time_layout_gives_the_same_means():
    labels = _labels([(0, 0), (2, 3), (1, 1)], [3, 3, 7])
    a = compute_mean_timeseries(_ds(), "v", labels)["v_mean"]
    lat_lon_time = _ds(np.transpose(_cube(), (1, 2, 0)), dims=("latitude", "longitude", "time"))
    b = compute_mean_timeseries(lat_lon_time, "v", labels)["v_mean"]
    np.testing.assert_allclose(a.values, b.values)


def test_a_two_dimensional_field_is_one_time_step():
    field = _cube()[0]
    ds = xr.Dataset(
        {"v": (("latitude", "longitude"), field)}, coords={"latitude": LAT, "longitude": LON}
    )
    out = compute_mean_timeseries(ds, "v", _labels([(0, 1), (0, 2)], [1, 1]))["v_mean"]
    assert out.shape == (1, 1)
    assert out.item() == pytest.approx((field[0, 1] + field[0, 2]) / 2)


def test_labels_of_zero_or_below_are_ignored_and_clusters_are_sorted():
    labels = _labels([(0, 0), (0, 1), (1, 0), (2, 2)], [5, 0, -1, 2])
    out = compute_mean_timeseries(_ds(), "v", labels)["v_mean"]
    assert out["cluster"].values.tolist() == [2, 5]
    np.testing.assert_allclose(out.sel(cluster=5), _cube()[:, 0, 0])


def test_no_positive_label_is_refused():
    # An empty result would only fail later, in whatever reads it; say so here instead.
    with pytest.raises(ValueError, match="no cluster to average"):
        compute_mean_timeseries(_ds(), "v", _labels([(0, 0)], [0]))


def test_missing_variable_is_refused():
    with pytest.raises(ValueError, match="'nope' not found"):
        compute_mean_timeseries(_ds(), "nope", _labels([(0, 0)], [1]))


def test_a_point_between_cells_is_snapped_to_the_nearest_on_each_axis():
    labels = xr.Dataset(
        {
            "latitude": ("point", [10.9]),  # nearest row: 11.0
            "longitude": ("point", [20.1]),  # nearest column: 20.0
            "cluster_label": ("point", [1]),
        }
    )
    out = compute_mean_timeseries(_ds(), "v", labels)["v_mean"]
    np.testing.assert_allclose(out.sel(cluster=1), _cube()[:, 2, 0])


def test_missing_values_are_skipped_not_propagated():
    cube = _cube()
    cube[:, 0, 0] = np.nan
    out = compute_mean_timeseries(_ds(cube), "v", _labels([(0, 0), (0, 1)], [1, 1]))["v_mean"]
    np.testing.assert_allclose(out.sel(cluster=1), cube[:, 0, 1])


def test_without_a_time_coordinate_steps_are_numbered():
    ds = _ds(with_time=False)
    assert "time" not in ds.coords
    out = compute_mean_timeseries(ds, "v", _labels([(1, 1)], [1]), output_var_name="tas")
    assert list(out.data_vars) == ["tas"]
    np.testing.assert_array_equal(out["time"].values, np.arange(N_TIME))


def test_sampled_mean_is_reproducible_and_built_from_member_cells():
    cells = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]
    labels = _labels(cells, [1] * len(cells))
    a = compute_mean_timeseries(_ds(), "v", labels, n_samples=1, seed=3)["v_mean"]
    b = compute_mean_timeseries(_ds(), "v", labels, n_samples=1, seed=3)["v_mean"]
    np.testing.assert_array_equal(a.values, b.values)
    member_series = [_cube()[:, i, j] for i, j in cells]
    assert any(np.allclose(a.sel(cluster=1), s) for s in member_series)

    # A fraction of 0.5 of six cells is three cells: the mean of three distinct members.
    half = compute_mean_timeseries(_ds(), "v", labels, n_samples=0.5, seed=0)["v_mean"]
    triples = [np.mean(c, axis=0) for c in combinations(member_series, 3)]
    assert any(np.allclose(half.sel(cluster=1), t) for t in triples)


def test_cell_id_wins_over_coordinates_when_both_sides_carry_ids():
    ids = np.arange(LAT.size * LON.size).reshape(LAT.size, LON.size)
    ds = _ds().assign(original_cell_id=(("latitude", "longitude"), ids))
    # The coordinates point at cell (0, 0); the id points at cell (2, 3).
    labels = _labels([(0, 0)], [1], cell_id=[int(ids[2, 3])])
    out = compute_mean_timeseries(ds, "v", labels)["v_mean"]
    np.testing.assert_allclose(out.sel(cluster=1), _cube()[:, 2, 3])


# ---------------------------------------------------------------- find_center_cell


def test_center_of_an_empty_cluster_is_missing():
    empty = xr.Dataset(
        {"cluster_label": ("point", np.array([], dtype=int))},
        coords={"latitude": ("point", []), "longitude": ("point", [])},
    )
    out = find_center_cell(empty)
    assert np.isnan(out["center_lat"]) and np.isnan(out["center_lon"])


def test_center_is_a_member_near_the_median_position():
    group = xr.Dataset(
        coords={
            "latitude": ("point", [10.0, 10.5, 11.0, 14.0]),
            "longitude": ("point", [20.0, 20.5, 21.0, 25.0]),
        }
    )
    group = group.assign_coords(point=np.arange(4))
    out = find_center_cell(group)
    # Medians are 10.75 / 20.75; the members at 10.5/20.5 and 11.0/21.0 are equally near,
    # and argmin picks the first.
    assert (out["center_lat"], out["center_lon"]) == (10.5, 20.5)


def test_center_of_a_cluster_across_the_equator_uses_absolute_latitude():
    group = xr.Dataset(
        coords={"latitude": ("point", [30.0, -30.0, 31.0]), "longitude": ("point", [5.0, 5.0, 5.0])}
    )
    out = find_center_cell(group)
    # Median |lat| is 30, so a member at +-30 is chosen, never the empty equator.
    assert abs(out["center_lat"]) == 30.0
    assert out["center_lon"] == 5.0


# ---------------------------------------------------- build_cluster_mean_timeseries


@pytest.fixture
def grid():
    """A 3 x 4 grid where cell (2, 3) is ocean, plus a registry on it."""
    soil = np.array([[1, 1, 2, 2], [1, 3, 2, 2], [3, 3, 2, 0]], dtype="int32")
    soil_ds = xr.Dataset(
        {"soil_code": (("latitude", "longitude"), soil)},
        coords={"latitude": LAT, "longitude": LON},
    )
    depth = np.arange(12, dtype=float).reshape(3, 4) / 10
    depth_ds = xr.Dataset(
        {"soil_depth": (("latitude", "longitude"), depth)},
        coords={"latitude": LAT, "longitude": LON},
    )
    registry = DataRegistry()
    registry.init_original_grid_from_soilcode(soil_ds, var_name="soil_code")
    return soil_ds, depth_ds, registry


def _id_of(registry, i, j) -> int:
    return int(registry.get_original_grid().cell_ids[i, j])


def _write_labels(tmp_path, registry, assignment: dict[tuple[int, int], int]) -> str:
    rows = [
        {
            "cell_id": _id_of(registry, i, j),
            "latitude": LAT[i],
            "longitude": LON[j],
            "cluster_label": c,
        }
        for (i, j), c in assignment.items()
    ]
    path = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


ASSIGNMENT = {
    (0, 0): 1,
    (0, 1): 1,
    (1, 0): 1,
    (1, 1): 1,
    (0, 2): 2,
    (1, 2): 2,
    (1, 3): 2,
    (2, 2): 2,
}


def test_mean_of_every_input_with_centres_and_soil(tmp_path, grid):
    soil_ds, depth_ds, registry = grid
    climate = {
        "temperature": _ds(name="temperature"),
        # An older input naming: precipitation stored as 'tpr'.
        "precipitation": _ds(_cube(1000.0), name="tpr"),
        # A non-standard input is averaged under its own key.
        "wind": _ds(_cube(5000.0), name="sfcwind"),
        "soil_code": soil_ds,
        "soil_depth": depth_ds,
    }
    labels_csv = _write_labels(tmp_path, registry, ASSIGNMENT)
    out = build_cluster_mean_timeseries(climate, registry, labels_csv)

    assert out["cluster"].values.tolist() == [1, 2]
    assert out["cluster_label"].values.tolist() == [1, 2]
    assert {"temperature", "precipitation", "wind"} <= set(out.data_vars)

    cube = _cube()
    members = {c: [ij for ij, lab in ASSIGNMENT.items() if lab == c] for c in (1, 2)}
    for c, cells in members.items():
        expected = np.mean([cube[:, i, j] for i, j in cells], axis=0)
        np.testing.assert_allclose(out["temperature"].sel(cluster=c), expected)
        np.testing.assert_allclose(out["precipitation"].sel(cluster=c), expected + 1000.0)
        np.testing.assert_allclose(out["wind"].sel(cluster=c), expected + 5000.0)

    # Most common soil code (cluster 1: codes 1, 1, 1, 3; cluster 2: all 2) and mean depth.
    assert out["soil_code"].values.tolist() == [1.0, 2.0]
    depth = depth_ds["soil_depth"].values
    np.testing.assert_allclose(
        out["soil_depth"].values,
        [np.mean([depth[i, j] for i, j in members[c]]) for c in (1, 2)],
    )

    # Every centre is one of the cluster's own members.
    for c, cells in members.items():
        lat, lon = float(out["center_lat"].sel(cluster=c)), float(out["center_lon"].sel(cluster=c))
        assert (lat, lon) in {(LAT[i], LON[j]) for i, j in cells}
        assert float(out["latitude"].sel(cluster=c)) == lat
    assert out["center_lat"].attrs["units"] == "degrees_north"


def test_labels_of_zero_are_dropped_from_the_label_table(tmp_path, grid):
    _, _, registry = grid
    labels_csv = _write_labels(tmp_path, registry, {(0, 0): 1, (0, 1): 0, (1, 1): 4})
    out = build_cluster_mean_timeseries(
        {"temperature": _ds(name="temperature")}, registry, labels_csv
    )
    assert out["cluster"].values.tolist() == [1, 4]
    np.testing.assert_allclose(out["temperature"].sel(cluster=1), _cube()[:, 0, 0])


def test_label_table_without_cell_id_is_refused(tmp_path, grid):
    _, _, registry = grid
    path = tmp_path / "labels.csv"
    pd.DataFrame({"latitude": [10.0], "longitude": [20.0], "cluster_label": [1]}).to_csv(path)
    with pytest.raises(ValueError, match="cell_id"):
        build_cluster_mean_timeseries({"temperature": _ds(name="temperature")}, registry, str(path))


def test_label_table_without_required_columns_is_refused(tmp_path, grid):
    _, _, registry = grid
    path = tmp_path / "labels.csv"
    pd.DataFrame({"cell_id": [0], "cluster_label": [1]}).to_csv(path)
    with pytest.raises(ValueError, match="Missing required columns"):
        build_cluster_mean_timeseries({"temperature": _ds(name="temperature")}, registry, str(path))


def test_soil_grid_that_does_not_hold_the_labelled_cells_is_refused(tmp_path, grid):
    soil_ds, _, registry = grid
    shifted = soil_ds.assign_coords(latitude=LAT + 0.25)
    labels_csv = _write_labels(tmp_path, registry, ASSIGNMENT)
    climate = {"temperature": _ds(name="temperature"), "soil_code": shifted}
    with pytest.raises(ValueError, match="not found on soil_code grid"):
        build_cluster_mean_timeseries(climate, registry, labels_csv)


def test_only_soil_inputs_still_give_the_cluster_structure(tmp_path, grid):
    soil_ds, depth_ds, registry = grid
    labels_csv = _write_labels(tmp_path, registry, ASSIGNMENT)
    out = build_cluster_mean_timeseries(
        {"soil_code": soil_ds, "soil_depth": depth_ds}, registry, labels_csv
    )
    assert out["cluster"].values.tolist() == [1, 2]
    assert out["soil_code"].values.tolist() == [1.0, 2.0]


def test_input_with_several_series_uses_the_one_named_like_the_field(tmp_path, grid):
    _, _, registry = grid
    ds = _ds(name="daily_temperature_max").assign(other=_ds(_cube(9000.0))["v"])
    labels_csv = _write_labels(tmp_path, registry, ASSIGNMENT)
    out = build_cluster_mean_timeseries({"temperature": ds}, registry, labels_csv)
    np.testing.assert_allclose(
        out["temperature"].sel(cluster=1),
        np.mean([_cube()[:, i, j] for (i, j), c in ASSIGNMENT.items() if c == 1], axis=0),
    )


def test_label_table_without_positive_labels_is_refused(tmp_path, grid):
    _, _, registry = grid
    labels_csv = _write_labels(tmp_path, registry, {(0, 0): 0, (0, 1): 0})
    with pytest.raises(ValueError, match="no cell with a positive cluster label"):
        build_cluster_mean_timeseries(
            {"temperature": _ds(name="temperature")}, registry, labels_csv
        )


def test_label_table_with_a_cell_off_the_grid_is_refused(tmp_path, grid):
    _, _, registry = grid
    labels_csv = _write_labels(tmp_path, registry, {(0, 0): 1, (0, 1): 1})
    df = pd.read_csv(labels_csv)
    df.loc[0, "cell_id"] = 10_000
    df.to_csv(labels_csv, index=False)
    with pytest.raises(ValueError, match=r"not valid cells of the original grid.*10000"):
        build_cluster_mean_timeseries(
            {"temperature": _ds(name="temperature")}, registry, labels_csv
        )
