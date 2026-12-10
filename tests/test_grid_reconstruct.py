"""Projecting reduced-grid model output back onto the original grid (``grid.reconstruct``).

Every test builds its own tiny world in ``tmp_path``: a 3 x 4 original grid with two
ocean cells, three clusters of land cells, the two mapping CSVs a grid build writes, and a
model-output NetCDF on a 2 x 3 reduced grid. Nothing runs the clustering workflow.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy.data import DataRegistry
from climclusterpy.grid import (
    reconstruct_from_distributed,
    reconstruct_output_netcdf,
    validate_reconstruction_grid,
)
from climclusterpy.grid.reconstruct import _axis_positions, _spatial_names

# --- the original grid --------------------------------------------------------------------

ORIG_LATS = np.array([10.25, 10.75, 11.25])
ORIG_LONS = np.array([20.25, 20.75, 21.25, 21.75])
# Ocean at (0, 3) and (2, 0); the 10 land cells get ids 0..9 in row-major order.
LAND = np.array(
    [
        [1, 1, 1, 0],
        [1, 1, 1, 1],
        [0, 1, 1, 1],
    ],
    dtype=bool,
)
#: cell_id -> cluster label
MEMBERS = {0: 0, 1: 0, 3: 0, 2: 1, 5: 1, 6: 1, 4: 2, 7: 2, 8: 2, 9: 2}

# --- the reduced grid the model ran on ------------------------------------------------------

RED_LATS = np.array([50.25, 50.75])
RED_LONS = np.array([0.25, 0.75, 1.25])
#: cluster label -> (row, first column, last column) on the reduced grid
PLACES = {0: (0, 0, 1), 1: (0, 2, 2), 2: (1, 0, 0)}


def _registry(land=LAND, lats=ORIG_LATS, lons=ORIG_LONS) -> DataRegistry:
    mask = xr.Dataset(
        {"mask": (("latitude", "longitude"), land.astype("int8"))},
        coords={"latitude": lats, "longitude": lons},
    )
    return DataRegistry.from_mask(mask)


def _write_id_mapping(path, members=MEMBERS) -> str:
    pd.DataFrame(
        {
            "original_cell_id": list(members),
            "cluster_index": list(members.values()),
            "cluster_label": list(members.values()),
        }
    ).to_csv(path, index=False)
    return str(path)


def _write_position_table(path, places=PLACES, *, with_coords=True, with_ranges=True) -> str:
    rows = []
    for lbl, (i, a, b) in places.items():
        row = {"cluster_label": lbl, "lat_index": i}
        if with_ranges:
            row.update(cluster_index_start=a, cluster_index_end=b)
        if with_coords:
            row.update(
                grid_latitude=RED_LATS[i],
                grid_longitude_start=RED_LONS[a],
                grid_longitude_end=RED_LONS[b],
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _model_values():
    """(time, lat, lon) output: cluster 0 averages to 2 / 20, cluster 1 is 5 / 50, cluster 2 7 / 70."""
    v = np.full((2, RED_LATS.size, RED_LONS.size), np.nan)
    v[0, 0, 0], v[0, 0, 1], v[0, 0, 2], v[0, 1, 0] = 1.0, 3.0, 5.0, 7.0
    v[1] = v[0] * 10
    return v


def _write_model_output(path, values=None, *, lat="lat", lon="lon", attrs=None, extra=None):
    values = _model_values() if values is None else values
    ds = xr.Dataset(
        {"vegc": (("time", lat, lon), values, {"units": "gC/m2", "long_name": "veg carbon"})},
        coords={"time": [2000, 2001], lat: RED_LATS, lon: RED_LONS},
    )
    ds.attrs.update(attrs or {})
    for name, var in (extra or {}).items():
        ds[name] = var
    ds.to_netcdf(path)
    return str(path)


@pytest.fixture
def world(tmp_path):
    """Registry + both mapping CSVs + model output, all consistent with each other."""
    return {
        "registry": _registry(),
        "id_map": _write_id_mapping(tmp_path / "cluster_id_mapping_3.csv"),
        "pos": _write_position_table(tmp_path / "cluster_compact_map_3.csv"),
        "nc": _write_model_output(tmp_path / "vegc.nc"),
        "dir": tmp_path,
    }


def _expected_full_grid(per_cluster: dict[int, float]) -> np.ndarray:
    """The full original grid holding each cluster's value on its members, NaN elsewhere."""
    ids = _registry().get_original_grid().cell_ids
    out = np.full(ids.shape, np.nan)
    for cid, lbl in MEMBERS.items():
        out[ids == cid] = per_cluster[lbl]
    return out


def _run(world, **kw):
    args = dict(
        clustered_nc=world["nc"],
        registry=world["registry"],
        id_mapping_csv=world["id_map"],
        compact_map_csv=world["pos"],
    )
    args.update(kw)
    return reconstruct_output_netcdf(**args)


# --- reconstruct_output_netcdf: what lands where --------------------------------------------


def test_each_cluster_value_lands_on_exactly_its_member_cells(world):
    path = _run(world)
    assert path == os.path.splitext(world["nc"])[0] + "_reconstructed.nc"
    with xr.open_dataset(path) as ds:
        da = ds["vegc"]
        assert da.dims == ("time", "latitude", "longitude")
        np.testing.assert_allclose(ds["latitude"], ORIG_LATS)
        np.testing.assert_allclose(ds["longitude"], ORIG_LONS)
        np.testing.assert_array_equal(ds["time"], [2000, 2001])
        np.testing.assert_array_equal(da.isel(time=0), _expected_full_grid({0: 2, 1: 5, 2: 7}))
        np.testing.assert_array_equal(da.isel(time=1), _expected_full_grid({0: 20, 1: 50, 2: 70}))
        # ocean stays missing
        assert np.isnan(da.values[:, ~LAND]).all()


def test_units_and_names_survive_but_not_fill_value(world):
    with xr.open_dataset(_run(world)) as ds:
        attrs = ds["vegc"].attrs
    assert attrs["units"] == "gC/m2"
    assert attrs["long_name"] == "veg carbon"
    assert "_FillValue" not in attrs and "missing_value" not in attrs


def test_explicit_output_path_is_used(world):
    target = str(world["dir"] / "elsewhere.nc")
    assert _run(world, output_path=target) == target
    assert os.path.exists(target)


def test_missing_cells_inside_a_cluster_are_ignored_when_averaging(world, tmp_path):
    vals = _model_values()
    vals[:, 0, 1] = np.nan  # cluster 0 now only has its value 1 / 10
    nc = _write_model_output(tmp_path / "gap.nc", vals)
    with xr.open_dataset(_run(world, clustered_nc=nc)) as ds:
        got = ds["vegc"].isel(time=0).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 1, 1: 5, 2: 7}))


def test_lpjml_fill_values_are_treated_as_missing(world, tmp_path):
    vals = _model_values()
    vals[:, 0, 1] = -1e32  # a raw LPJmL fill value written without a _FillValue attribute
    nc = _write_model_output(tmp_path / "fill.nc", vals)
    with xr.open_dataset(_run(world, clustered_nc=nc)) as ds:
        got = ds["vegc"].isel(time=1).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 10, 1: 50, 2: 70}))


def test_cluster_without_any_value_stays_missing_and_warns(world, tmp_path):
    vals = _model_values()
    vals[:, 0, 2] = np.nan  # cluster 1 has no value at all
    nc = _write_model_output(tmp_path / "hole.nc", vals)
    with pytest.warns(UserWarning, match=r"1 of 3 clusters have no value.*\[1\]"):
        path = _run(world, clustered_nc=nc)
    with xr.open_dataset(path) as ds:
        got = ds["vegc"].isel(time=0).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 2, 1: np.nan, 2: 7}))


def test_package_written_latitude_longitude_dims_are_accepted(world, tmp_path):
    nc = _write_model_output(tmp_path / "pkg.nc", lat="latitude", lon="longitude")
    with xr.open_dataset(_run(world, clustered_nc=nc)) as ds:
        got = ds["vegc"].isel(time=0).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 2, 1: 5, 2: 7}))


def test_output_with_a_flipped_latitude_axis_is_matched_by_coordinate(world, tmp_path):
    """LPJmL may write north-to-south; the coordinates in the table still find each cluster."""
    nc = _write_model_output(tmp_path / "plain.nc")
    with xr.open_dataset(nc) as ds:
        flipped = ds.isel(lat=slice(None, None, -1)).load()
    flipped.to_netcdf(tmp_path / "flipped.nc")
    with xr.open_dataset(_run(world, clustered_nc=str(tmp_path / "flipped.nc"))) as ds:
        got = ds["vegc"].isel(time=0).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 2, 1: 5, 2: 7}))


def test_static_output_without_time_is_reconstructed(world, tmp_path):
    ds = xr.Dataset(
        {"soilc": (("lat", "lon"), _model_values()[0])},
        coords={"lat": RED_LATS, "lon": RED_LONS},
    )
    ds.to_netcdf(tmp_path / "static.nc")
    with xr.open_dataset(_run(world, clustered_nc=str(tmp_path / "static.nc"))) as out:
        assert out["soilc"].dims == ("latitude", "longitude")
        np.testing.assert_array_equal(out["soilc"].values, _expected_full_grid({0: 2, 1: 5, 2: 7}))


def test_helper_variables_are_not_reconstructed(world, tmp_path):
    """``cluster_label_for_lat`` is dropped; ``cluster_label`` may cover the whole grid."""
    everywhere = xr.DataArray(np.ones((RED_LATS.size, RED_LONS.size)), dims=("lat", "lon"))
    nc = _write_model_output(
        tmp_path / "helpers.nc",
        extra={"cluster_label_for_lat": everywhere, "cluster_label": everywhere},
    )
    with xr.open_dataset(_run(world, clustered_nc=nc)) as ds:
        assert "cluster_label_for_lat" not in ds
        assert "vegc" in ds


def test_old_position_table_with_only_indices_still_works(world, tmp_path):
    pos = _write_position_table(tmp_path / "old_map.csv", with_coords=False)
    with xr.open_dataset(_run(world, compact_map_csv=pos)) as ds:
        got = ds["vegc"].isel(time=0).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 2, 1: 5, 2: 7}))


def test_position_table_without_column_ranges_averages_whole_rows(world, tmp_path, caplog):
    # One cluster per row, so averaging the whole row is what a range-less table means.
    places = {0: (0, 0, 2), 2: (1, 0, 2)}
    members = {cid: (0 if lbl == 0 else 2) for cid, lbl in MEMBERS.items()}
    id_map = _write_id_mapping(tmp_path / "ids.csv", members)
    pos = _write_position_table(tmp_path / "rows.csv", places, with_coords=False, with_ranges=False)
    vals = np.full((2, 2, 3), np.nan)
    vals[:, 0, :] = [[1.0, 2.0, 6.0]]  # row mean 3
    vals[:, 1, :2] = [[4.0, 8.0]]  # row mean 6
    nc = _write_model_output(tmp_path / "rows.nc", vals)
    with caplog.at_level(logging.WARNING, logger="climclusterpy.grid.reconstruct"):
        path = _run(world, clustered_nc=nc, id_mapping_csv=id_map, compact_map_csv=pos)
    assert "no column ranges" in caplog.text
    with xr.open_dataset(path) as ds:
        got = ds["vegc"].isel(time=0).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 3, 1: 6, 2: 6}))


# --- reconstruct_output_netcdf: what is refused ----------------------------------------------


def test_missing_model_output_is_refused(world):
    with pytest.raises(FileNotFoundError, match="Model output not found"):
        _run(world, clustered_nc=str(world["dir"] / "nope.nc"))


@pytest.mark.parametrize("id_map", [None, "missing.csv"])
def test_missing_id_mapping_is_refused(world, id_map):
    if id_map is not None:
        id_map = str(world["dir"] / id_map)
    with pytest.raises(FileNotFoundError, match="cluster_id_mapping"):
        _run(world, id_mapping_csv=id_map)


def test_position_table_is_required(world):
    with pytest.raises(ValueError, match=r"position table .* is required"):
        _run(world, compact_map_csv=None)


def test_missing_position_table_file_is_refused(world):
    with pytest.raises(FileNotFoundError, match="Position table"):
        _run(world, compact_map_csv=str(world["dir"] / "missing.csv"))


def test_id_mapping_passed_as_position_table_is_refused(world):
    with pytest.raises(ValueError, match=r"is not a position table.*\['lat_index'\]"):
        _run(world, compact_map_csv=world["id_map"])


def test_position_table_passed_as_id_mapping_is_refused(world):
    with pytest.raises(ValueError, match=r"is not an ID mapping.*original_cell_id"):
        _run(world, id_mapping_csv=world["pos"])


def test_mappings_of_different_cluster_sets_are_refused(world, tmp_path):
    pos = _write_position_table(tmp_path / "two.csv", {0: (0, 0, 1), 1: (0, 2, 2)})
    with pytest.raises(ValueError, match="do not belong to the same reduced grid"):
        _run(world, compact_map_csv=pos)


def test_output_written_for_another_cluster_count_is_refused(world, tmp_path):
    nc = _write_model_output(tmp_path / "k5.nc", attrs={"n_clusters": 5})
    with pytest.raises(
        ValueError, match="written for 5 clusters, but the mapping files describe 3"
    ):
        _run(world, clustered_nc=nc)


def test_output_with_matching_cluster_count_attribute_is_accepted(world, tmp_path):
    nc = _write_model_output(tmp_path / "k3.nc", attrs={"n_clusters": 3})
    assert os.path.exists(_run(world, clustered_nc=nc))


def test_output_without_spatial_dimensions_is_refused(world, tmp_path):
    xr.Dataset({"vegc": (("cell",), [1.0, 2.0])}).to_netcdf(tmp_path / "flat.nc")
    with pytest.raises(ValueError, match="Cannot find latitude/longitude dimensions"):
        _run(world, clustered_nc=str(tmp_path / "flat.nc"))


def test_output_without_a_gridded_variable_is_refused(world, tmp_path):
    xr.Dataset(
        {"total": (("time",), [1.0, 2.0])},
        coords={"time": [0, 1], "lat": RED_LATS, "lon": RED_LONS},
    ).to_netcdf(tmp_path / "scalar.nc")
    with pytest.raises(ValueError, match="has no variable on its lat/lon grid"):
        _run(world, clustered_nc=str(tmp_path / "scalar.nc"))


def test_output_with_values_where_no_cluster_sits_is_refused(world, tmp_path):
    vals = _model_values()
    vals[0, 1, 2] = 4.0  # an unoccupied cell holds a value -> another reduced grid
    nc = _write_model_output(tmp_path / "stray.nc", vals)
    with pytest.raises(ValueError, match=r"'vegc' in 1 grid cell\(s\) where the reduced grid"):
        _run(world, clustered_nc=nc)


def test_fill_value_placeholders_in_unoccupied_cells_are_not_refused(world, tmp_path):
    vals = _model_values()
    vals[:, 1, 1:] = 1e32
    nc = _write_model_output(tmp_path / "placeholder.nc", vals)
    with xr.open_dataset(_run(world, clustered_nc=nc)) as ds:
        got = ds["vegc"].isel(time=0).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 2, 1: 5, 2: 7}))


def test_output_on_another_latitude_axis_is_refused(world, tmp_path):
    vals = _model_values()
    ds = xr.Dataset(
        {"vegc": (("time", "lat", "lon"), vals)},
        coords={"time": [0, 1], "lat": RED_LATS + 3.0, "lon": RED_LONS},
    )
    ds.to_netcdf(tmp_path / "shifted.nc")
    with pytest.raises(ValueError, match="latitude that is not on the latitude axis"):
        _run(world, clustered_nc=str(tmp_path / "shifted.nc"))


def test_old_position_table_beyond_the_output_shape_is_refused(world, tmp_path):
    pos = _write_position_table(
        tmp_path / "old.csv", {0: (0, 0, 1), 1: (0, 2, 2), 2: (5, 0, 0)}, with_coords=False
    )
    with pytest.raises(ValueError, match="places clusters up to row 5"):
        _run(world, compact_map_csv=pos)


def test_id_mapping_naming_cells_off_the_original_grid_is_refused(world, tmp_path):
    members = dict(MEMBERS)
    members[42] = 1  # no such cell on a 10-cell grid
    id_map = _write_id_mapping(tmp_path / "ids42.csv", members)
    with pytest.raises(ValueError, match=r"1 of 11 cells .* do not exist on the original grid"):
        _run(world, id_mapping_csv=id_map)


# --- validate_reconstruction_grid -----------------------------------------------------------


def test_validation_passes_for_a_faithful_reconstruction(world):
    assert validate_reconstruction_grid(_run(world), world["registry"], var_name="vegc") is True


def _write_full_grid(path, field, *, lats=ORIG_LATS, lons=ORIG_LONS, dims=None, name="vegc"):
    dims = dims or ("latitude", "longitude")
    xr.Dataset(
        {name: (dims, field)},
        coords={"latitude": lats, "longitude": lons},
    ).to_netcdf(path)
    return str(path)


def test_validation_accepts_a_static_field(tmp_path):
    field = np.where(LAND, 1.0, np.nan)
    path = _write_full_grid(tmp_path / "static.nc", field)
    assert validate_reconstruction_grid(path, _registry(), var_name="vegc") is True


def test_validation_fails_when_the_variable_is_missing(world):
    assert validate_reconstruction_grid(_run(world), world["registry"], var_name="npp") is False


def test_validation_fails_on_another_grid_shape(tmp_path):
    path = _write_full_grid(
        tmp_path / "small.nc", np.ones((2, 4)), lats=ORIG_LATS[:2], lons=ORIG_LONS
    )
    assert validate_reconstruction_grid(path, _registry(), var_name="vegc") is False


def test_validation_fails_on_shifted_latitudes(tmp_path):
    field = np.where(LAND, 1.0, np.nan)
    path = _write_full_grid(tmp_path / "lat.nc", field, lats=ORIG_LATS + 1.0)
    assert validate_reconstruction_grid(path, _registry(), var_name="vegc") is False


def test_validation_fails_on_shifted_longitudes(tmp_path):
    field = np.where(LAND, 1.0, np.nan)
    path = _write_full_grid(tmp_path / "lon.nc", field, lons=ORIG_LONS + 1.0)
    assert validate_reconstruction_grid(path, _registry(), var_name="vegc") is False


def test_validation_fails_on_a_transposed_variable(tmp_path):
    field = np.where(LAND, 1.0, np.nan).T
    path = _write_full_grid(tmp_path / "t.nc", field, dims=("longitude", "latitude"))
    assert validate_reconstruction_grid(path, _registry(), var_name="vegc") is False


def test_validation_fails_when_an_ocean_cell_holds_a_value(tmp_path):
    field = np.where(LAND, 1.0, np.nan)
    field[0, 3] = 1.0
    path = _write_full_grid(tmp_path / "ocean.nc", field)
    assert validate_reconstruction_grid(path, _registry(), var_name="vegc") is False


def test_validation_accepts_a_reconstruction_of_a_subset_of_cells(tmp_path, caplog):
    """Clustering only part of the land (e.g. one ecoregion) leaves the rest missing."""
    field = np.where(LAND, 1.0, np.nan)
    field[1, :] = np.nan
    path = _write_full_grid(tmp_path / "subset.nc", field)
    with caplog.at_level(logging.WARNING, logger="climclusterpy.grid.reconstruct"):
        assert (
            validate_reconstruction_grid(path, _registry(), var_name="vegc", allow_missing=True)
            is True
        )
    assert "fewer valid cells" in caplog.text
    # without saying so, missing cells are a failure: a cluster the model wrote no value for
    # looks the same
    assert validate_reconstruction_grid(path, _registry(), var_name="vegc") is False


# --- reconstruct_from_distributed -----------------------------------------------------------

#: the distributed grid the model ran on: four simulated cells per row
DIST_LATS = np.array([60.25, 60.75])
DIST_LONS = np.array([5.25, 5.75, 6.25, 6.75])
#: (cluster label, row, column) of each simulated cell
DIST_SLOTS = [(0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 3), (1, 1, 0), (2, 1, 1), (2, 1, 2)]


def _dist_values():
    """(time, lat, lon): cluster 0 has 1, 2, 6 (mean 3, median 2); 1 has 4, 8; 2 has 10, 30."""
    v = np.full((2, DIST_LATS.size, DIST_LONS.size), np.nan)
    for (_, i, j), x in zip(DIST_SLOTS, [1, 2, 6, 4, 8, 10, 30]):
        v[0, i, j] = x
    v[1] = v[0] * 100
    return v


def _write_dist_mapping(path, slots=DIST_SLOTS, lats=DIST_LATS, lons=DIST_LONS) -> str:
    pd.DataFrame(
        {
            "cluster_label": [c for c, _, _ in slots],
            "grid_latitude": [lats[i] for _, i, _ in slots],
            "grid_longitude": [lons[j] for _, _, j in slots],
        }
    ).to_csv(path, index=False)
    return str(path)


def _write_labels(path, members=MEMBERS, id_col="cell_id", extra=None) -> str:
    rows = [{id_col: cid, "cluster_label": lbl} for cid, lbl in members.items()]
    rows += extra or []
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _write_dist_output(path, values=None, *, lat="lat", lon="lon", extra=None):
    values = _dist_values() if values is None else values
    ds = xr.Dataset(
        {"vegc": (("time", lat, lon), values, {"units": "gC/m2", "history": "made by the model"})},
        coords={"time": [2000, 2001], lat: DIST_LATS, lon: DIST_LONS},
    )
    for name, var in (extra or {}).items():
        ds[name] = var
    ds.to_netcdf(path)
    return str(path)


@pytest.fixture
def dist(tmp_path):
    return {
        "registry": _registry(),
        "map": _write_dist_mapping(tmp_path / "cluster_distributed_mapping_3.csv"),
        "labels": _write_labels(tmp_path / "labels.csv"),
        "nc": _write_dist_output(tmp_path / "vegc_dist.nc"),
        "dir": tmp_path,
    }


def _run_dist(dist, **kw):
    args = dict(
        cluster_file_path=dist["nc"],
        distributed_mapping_csv=dist["map"],
        output_dir=None,
        registry=dist["registry"],
        labels_csv=dist["labels"],
    )
    args.update(kw)
    return reconstruct_from_distributed(**args)


def test_distributed_mean_is_written_to_every_member_cell(dist):
    path = _run_dist(dist)
    assert path == os.path.join(str(dist["dir"]), "vegc_dist_reconstructed_distributed.nc")
    with xr.open_dataset(path) as ds:
        da = ds["vegc"]
        assert da.dims == ("time", "latitude", "longitude")
        np.testing.assert_array_equal(ds["time"], [2000, 2001])
        np.testing.assert_allclose(ds["latitude"], ORIG_LATS)
        np.testing.assert_array_equal(da.isel(time=0), _expected_full_grid({0: 3, 1: 6, 2: 20}))
        np.testing.assert_array_equal(
            da.isel(time=1), _expected_full_grid({0: 300, 1: 600, 2: 2000})
        )
        assert da.attrs["distributed_aggregate"] == "mean"
        assert da.attrs["units"] == "gC/m2"
        assert "history" not in da.attrs


def test_distributed_median_reproduces_the_published_reconstruction(dist):
    with xr.open_dataset(_run_dist(dist, aggregate="median")) as ds:
        got = ds["vegc"].isel(time=0).values
        assert ds["vegc"].attrs["distributed_aggregate"] == "median"
    np.testing.assert_array_equal(got, _expected_full_grid({0: 2, 1: 6, 2: 20}))


def test_distributed_ignores_missing_and_fill_values_among_chosen_cells(dist, tmp_path):
    vals = _dist_values()
    vals[:, 0, 2] = 1e32  # cluster 0 keeps 1 and 2
    vals[:, 1, 0] = np.nan  # cluster 1 keeps 4
    nc = _write_dist_output(tmp_path / "gaps.nc", vals)
    with xr.open_dataset(_run_dist(dist, cluster_file_path=nc)) as ds:
        got = ds["vegc"].isel(time=0).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 1.5, 1: 4, 2: 20}))


def test_distributed_cluster_without_values_stays_missing(dist, tmp_path, caplog):
    vals = _dist_values()
    vals[:, 1, 1:3] = np.nan  # cluster 2 lost every chosen cell
    nc = _write_dist_output(tmp_path / "lost.nc", vals)
    with caplog.at_level(logging.WARNING, logger="climclusterpy.grid.reconstruct"):
        path = _run_dist(dist, cluster_file_path=nc)
    assert "1 of 3 clusters have no value" in caplog.text
    with xr.open_dataset(path) as ds:
        got = ds["vegc"].isel(time=0).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 3, 1: 6, 2: np.nan}))


def test_distributed_labels_may_use_original_cell_id_and_skip_unclustered_cells(dist, tmp_path):
    labels = _write_labels(
        tmp_path / "orig_ids.csv",
        id_col="original_cell_id",
        extra=[],
    )
    # cell 9 marked unclustered (-1): it must stay missing
    df = pd.read_csv(labels)
    df.loc[df["original_cell_id"] == 9, "cluster_label"] = -1
    df.to_csv(labels, index=False)
    with xr.open_dataset(_run_dist(dist, labels_csv=labels)) as ds:
        got = ds["vegc"].isel(time=0).values
    expected = _expected_full_grid({0: 3, 1: 6, 2: 20})
    expected[2, 3] = np.nan  # cell 9 sits at row 2, column 3
    np.testing.assert_array_equal(got, expected)


def test_distributed_package_written_forcing_dims_are_accepted(dist, tmp_path):
    nc = _write_dist_output(tmp_path / "forcing.nc", lat="latitude", lon="longitude")
    with xr.open_dataset(_run_dist(dist, cluster_file_path=nc)) as ds:
        got = ds["vegc"].isel(time=0).values
    np.testing.assert_array_equal(got, _expected_full_grid({0: 3, 1: 6, 2: 20}))


def test_distributed_output_dir_and_output_path(dist, tmp_path):
    out_dir = tmp_path / "new" / "dir"
    path = _run_dist(dist, output_dir=str(out_dir))
    assert path == str(out_dir / "vegc_dist_reconstructed_distributed.nc")
    assert os.path.exists(path)
    exact = tmp_path / "deep" / "exact.nc"
    assert _run_dist(dist, output_dir=str(out_dir), output_path=str(exact)) == str(exact)
    assert exact.exists()


def test_distributed_variable_selects_one_variable(dist, tmp_path):
    other = xr.DataArray(np.ones((DIST_LATS.size, DIST_LONS.size)), dims=("lat", "lon"))
    nc = _write_dist_output(tmp_path / "two.nc", extra={"npp": other})
    with xr.open_dataset(_run_dist(dist, cluster_file_path=nc, variable="vegc")) as ds:
        assert list(ds.data_vars) == ["vegc"]


def test_distributed_unknown_variable_is_refused(dist):
    with pytest.raises(ValueError, match="Variable 'npp' not found"):
        _run_dist(dist, variable="npp")


def test_distributed_file_without_gridded_variable_is_refused(dist, tmp_path):
    xr.Dataset(
        {"total": (("time",), [1.0, 2.0])},
        coords={"time": [0, 1], "lat": DIST_LATS, "lon": DIST_LONS},
    ).to_netcdf(tmp_path / "scalar.nc")
    with pytest.raises(ValueError, match="holds no variable on the lat/lon grid"):
        _run_dist(dist, cluster_file_path=str(tmp_path / "scalar.nc"))


def test_distributed_unknown_aggregate_is_refused(dist):
    with pytest.raises(ValueError, match="aggregate must be one of"):
        _run_dist(dist, aggregate="max")


def test_distributed_missing_inputs_are_refused(dist):
    missing = str(dist["dir"] / "missing")
    with pytest.raises(FileNotFoundError):
        _run_dist(dist, cluster_file_path=missing + ".nc")
    with pytest.raises(FileNotFoundError, match="Distributed mapping not found"):
        _run_dist(dist, distributed_mapping_csv=missing + ".csv")
    for labels in (None, missing + ".csv"):
        with pytest.raises(ValueError, match="labels_csv is required"):
            _run_dist(dist, labels_csv=labels)


def test_distributed_output_on_another_grid_is_refused(dist, tmp_path):
    mapping = _write_dist_mapping(tmp_path / "off.csv", lons=DIST_LONS + 0.2)
    with pytest.raises(ValueError, match="longitude that is not on the longitude axis"):
        _run_dist(dist, distributed_mapping_csv=mapping)


def test_distributed_keeps_time_values_when_a_static_variable_follows(dist, tmp_path):
    static = xr.DataArray(np.ones((DIST_LATS.size, DIST_LONS.size)), dims=("lat", "lon"))
    nc = _write_dist_output(tmp_path / "mixed.nc", extra={"soilc": static})
    with xr.open_dataset(_run_dist(dist, cluster_file_path=nc)) as ds:
        np.testing.assert_array_equal(ds["time"].values, [2000, 2001])


def test_distributed_labelled_cell_off_the_grid_is_refused(dist, tmp_path):
    labels = _write_labels(tmp_path / "off.csv", extra=[{"cell_id": 77, "cluster_label": 0}])
    with pytest.raises(ValueError, match=r"1 of 11 labelled cells .* do not exist"):
        _run_dist(dist, labels_csv=labels)


def test_distributed_cluster_missing_from_the_mapping_is_refused(dist, tmp_path):
    mapping = _write_dist_mapping(tmp_path / "two.csv", slots=DIST_SLOTS[:5])  # no cluster 2
    with pytest.raises(ValueError, match=r"1 cluster\(s\) .* have no cell in two\.csv"):
        _run_dist(dist, distributed_mapping_csv=mapping)


# --- small helpers ---------------------------------------------------------------------------


def test_spatial_names_prefer_package_names_and_accept_lpjml_names():
    both = xr.Dataset(coords={"latitude": [0.0], "longitude": [0.0], "lat": [1.0], "lon": [1.0]})
    assert _spatial_names(both) == ("latitude", "longitude")
    lpj = xr.Dataset(coords={"lat": [1.0], "lon": [1.0]})
    assert _spatial_names(lpj) == ("lat", "lon")


def test_axis_positions_finds_nearest_index_on_unsorted_axis():
    axis = np.array([3.0, 1.0, 2.0])  # descending/unsorted axes are allowed
    np.testing.assert_array_equal(_axis_positions(axis, [1.0, 3.1, 2.0], "x", "f"), [1, 0, 2])


def test_axis_positions_on_a_single_point_axis():
    np.testing.assert_array_equal(_axis_positions(np.array([5.0]), [5.0, 5.1], "x", "f"), [0, 0])
    with pytest.raises(ValueError, match="2 cell"):
        _axis_positions(np.array([5.0]), [6.0, 4.0], "x", "f")


def test_axis_positions_refuses_values_between_grid_points():
    with pytest.raises(ValueError, match=r"1 cell\(s\).*worst 0.5 deg off"):
        _axis_positions(np.array([0.0, 1.0, 2.0]), [1.0, 1.5], "latitude", "out.nc")


# --- band dimensions in the check; the time axis in the output -------------------------------


def test_validation_accepts_a_field_with_a_band_dimension(tmp_path):
    """LPJmL's ``fpc`` is (time, pft, lat, lon); the check used to report a mask mismatch."""
    bands = np.stack([np.where(LAND, float(b), np.nan) for b in range(3)])
    bands[1, 1, 1] = np.nan  # one band missing in one land cell is still a valid cell
    field = np.stack([bands, bands * 2])
    path = tmp_path / "fpc.nc"
    xr.Dataset(
        {"fpc": (("time", "pft", "latitude", "longitude"), field)},
        coords={"time": [0, 1], "latitude": ORIG_LATS, "longitude": ORIG_LONS},
    ).to_netcdf(path)
    assert validate_reconstruction_grid(str(path), _registry(), var_name="fpc") is True

    field[:, :, 0, 3] = 1.0  # an ocean cell holding a value still fails
    bad = tmp_path / "fpc_bad.nc"
    xr.Dataset(
        {"fpc": (("time", "pft", "latitude", "longitude"), field)},
        coords={"time": [0, 1], "latitude": ORIG_LATS, "longitude": ORIG_LONS},
    ).to_netcdf(bad)
    assert validate_reconstruction_grid(str(bad), _registry(), var_name="fpc") is False


def _write_lpjml_like_time(path, values, lats, lons):
    """Model output with LPJmL's time axis: double days since 1901-1-1, with ``time_bnds``."""
    import netCDF4

    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("bnds", 2)
        nc.createDimension("lat", lats.size)
        nc.createDimension("lon", lons.size)
        time = nc.createVariable("time", "f8", ("time",))
        time.units, time.calendar, time.bounds = "days since 1901-1-1 0:0:0", "noleap", "time_bnds"
        time[:] = [182.0, 547.0]
        bnds = nc.createVariable("time_bnds", "f8", ("time", "bnds"))
        bnds[:] = [[0.0, 365.0], [365.0, 730.0]]
        nc.createVariable("lat", "f8", ("lat",))[:] = lats
        nc.createVariable("lon", "f8", ("lon",))[:] = lons
        var = nc.createVariable("vegc", "f4", ("time", "lat", "lon"), fill_value=-1e32)
        var.units = "gC/m2"
        var[:] = np.where(np.isnan(values), -1e32, values)
    return str(path)


def _assert_time_axis_unchanged(source, written):
    import netCDF4

    with netCDF4.Dataset(source) as src, netCDF4.Dataset(written) as out:
        for name in ("time", "time_bnds"):
            a, b = src[name], out[name]
            assert b.dtype == a.dtype == np.float64
            np.testing.assert_array_equal(b[:], a[:])
        assert out["time"].units == "days since 1901-1-1 0:0:0"
        assert out["time"].calendar == "noleap"
        assert out["time"].bounds == "time_bnds"
        assert "_FillValue" not in out["time"].ncattrs()


def test_reconstruction_keeps_the_time_axis_and_its_bounds(world, tmp_path):
    """It used to write ``days since 1901-07-02`` as int64 (0, 365) and drop ``time_bnds``."""
    nc = _write_lpjml_like_time(tmp_path / "lpjml.nc", _model_values(), RED_LATS, RED_LONS)
    out = _run(world, clustered_nc=nc)
    _assert_time_axis_unchanged(nc, out)
    with xr.open_dataset(out) as ds:
        np.testing.assert_array_equal(
            ds["vegc"].isel(time=1), _expected_full_grid({0: 20, 1: 50, 2: 70})
        )
        assert str(ds["time"].values[0]).startswith("1901-07-02")


def test_distributed_reconstruction_keeps_the_time_axis_and_its_bounds(dist, tmp_path):
    nc = _write_lpjml_like_time(tmp_path / "lpjml_dist.nc", _dist_values(), DIST_LATS, DIST_LONS)
    with xr.open_dataset(_run_dist(dist)) as ref:
        expected = ref["vegc"].values
    out = _run_dist(dist, cluster_file_path=nc)
    _assert_time_axis_unchanged(nc, out)
    with xr.open_dataset(out) as ds:
        np.testing.assert_array_equal(ds["vegc"].values, expected)
