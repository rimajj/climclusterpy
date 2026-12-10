"""The reduced cell goes where its climate came from — asserted, not just documented.

On 26 real cluster sets the older cluster-centre construction separated 17–100 % of
clusters from the latitude of the cell whose climate they carry, by up to 107°, hemispheres
flipped, worth up to 9.545 hours of day length. ``build_reduced_grid`` /
``create_native_grid_from_dataset`` replace it.

These tests pin the four rules and the five checks. A name test alone would pass while the
placement silently moved every cell, so each rule is asserted on the array the builder
returns *and*, where it decides the file, on the NetCDF that came out.

Import-light: numpy / pandas / xarray only, no external data files, no extras.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import climclusterpy as ccp
from climclusterpy import build_reduced_grid
from climclusterpy.grid import create_native_grid_from_dataset, create_regular_grid_from_dataset

# A half-degree source grid, cell centres on the .25/.75 offsets — the real global grid's
# convention, and the reason a representative latitude never needs snapping.
SOURCE_SPACING = 0.5


def make_timeseries(
    rep_lat,
    rep_lon,
    *,
    n_time: int = 3,
    flip_centres: bool = True,
) -> xr.Dataset:
    """One entry per cluster: the representative cell's coordinates, and a value to write.

    ``center_lat``/``center_lon`` are deliberately put in the *other hemisphere*. The old
    construction would place every cell there; the new one must ignore them completely, and a
    test whose centres coincided with the representative cells could not tell the difference.
    """
    rep_lat = np.asarray(rep_lat, dtype=float)
    rep_lon = np.asarray(rep_lon, dtype=float)
    k = len(rep_lat)
    labels = np.arange(1, k + 1)
    temp = (labels[None, :] * 100.0 + np.arange(n_time)[:, None]).astype("float32")
    return xr.Dataset(
        {
            "cluster_label": ("cluster", labels),
            "latitude": ("cluster", rep_lat),
            "longitude": ("cluster", rep_lon),
            "center_lat": ("cluster", -rep_lat if flip_centres else rep_lat),
            "center_lon": ("cluster", rep_lon + 3.0),
            "temperature": (("time", "cluster"), temp),
        },
        coords={"time": np.arange(n_time)},
    )


def write_labels_csv(path: str, n_clusters: int, n_cells_per_cluster: int = 4) -> np.ndarray:
    """A ``cell_id,cluster_label`` table for the whole original grid, and the labels."""
    labels = np.repeat(np.arange(1, n_clusters + 1), n_cells_per_cluster)
    pd.DataFrame({"cell_id": np.arange(len(labels)), "cluster_label": labels}).to_csv(
        path, index=False
    )
    return labels


# --------------------------------------------------------------------------- the surface ---


def test_both_symbols_are_public_and_declared():
    import climclusterpy.grid as grid

    assert "build_reduced_grid" in ccp.__all__ and "build_reduced_grid" in dir(ccp)
    assert ccp.build_reduced_grid is grid.build_reduced_grid
    for name in ("build_reduced_grid", "create_native_grid_from_dataset"):
        assert name in grid.__all__, f"{name} is absent from climclusterpy.grid.__all__"


# ------------------------------------------------------- rule 1: the cell's own latitude ---


def test_cell_is_placed_at_its_own_latitude_not_the_cluster_centre():
    """The whole point: the coordinate is the representative cell's, exactly, and unmoved."""
    rep_lat = [-0.25, 10.25, 10.25, 44.75, -33.25]
    ds = make_timeseries(rep_lat, [12.25, -3.75, 40.25, 8.75, 150.25])
    placement = create_native_grid_from_dataset(ds, source_spacing=SOURCE_SPACING)

    assert placement.adjusted_lats.tolist() == rep_lat
    assert np.max(np.abs(placement.adjusted_lats - np.asarray(rep_lat))) == 0.0
    # and nowhere near the centres the old construction would have used
    assert not np.allclose(placement.adjusted_lats, ds["center_lat"].values)


def test_hemisphere_is_never_flipped():
    """The failure mode seen on real cluster sets: a cluster spanning the equator placed on the wrong
    side of it. Under this construction the sign of the placement is the sign of the climate.
    """
    rep_lat = np.array([-0.25, 0.25, -20.75, 35.25])
    ds = make_timeseries(rep_lat, [0.25, 1.25, 2.25, 3.25])
    placed = create_native_grid_from_dataset(ds, source_spacing=SOURCE_SPACING).adjusted_lats
    assert np.all(np.sign(placed) == np.sign(rep_lat))


# ----------------------------------------------- rule 2: the source grid's own lattice -----


def test_lattice_is_the_source_spacing_anchored_on_a_real_source_latitude():
    rep_lat = [-0.25, 10.25, 44.75]
    ds = make_timeseries(rep_lat, [0.25, 1.25, 2.25])
    placement = create_native_grid_from_dataset(ds, source_spacing=SOURCE_SPACING)
    assert placement.lat_spacing == SOURCE_SPACING
    assert placement.lat_offset == min(rep_lat)
    assert placement.lat_offset in rep_lat, "the anchor must be a latitude that really exists"


def test_off_lattice_latitudes_fail_the_build_rather_than_being_snapped():
    """A 0.0004° snap is what this line was opened on; it is now a build failure, not a cost.

    The message has to send the caller somewhere, so it names the spacing search: a caller
    whose latitudes genuinely are irregular still needs it, explicitly.
    """
    ds = make_timeseries([-0.25, 10.31, 44.75], [0.25, 1.25, 2.25])
    with pytest.raises(ValueError, match="do not lie on a"):
        create_native_grid_from_dataset(ds, source_spacing=SOURCE_SPACING)
    with pytest.raises(ValueError, match="create_regular_grid_from_dataset"):
        create_native_grid_from_dataset(ds, source_spacing=SOURCE_SPACING)


def test_a_wrong_source_spacing_is_caught_not_absorbed():
    """0.5° cell centres are not on a 1° lattice, and being told the wrong cell size is the
    likeliest way to get a silently wrong grid — so it fails.
    """
    ds = make_timeseries([-0.25, 10.25, 44.75], [0.25, 1.25, 2.25])
    with pytest.raises(ValueError, match="do not lie on a"):
        create_native_grid_from_dataset(ds, source_spacing=1.0)


# ------------------------------------------ rule 3: columns one source cell apart ----------


def test_columns_are_one_source_cell_apart():
    """Two clusters share a latitude row, so the row is two columns wide, one cell apart."""
    ds = make_timeseries([10.25, 10.25, 44.75], [0.25, 1.25, 2.25])
    placement = create_native_grid_from_dataset(ds, source_spacing=SOURCE_SPACING)
    assert len(placement.global_lons) == 2
    assert np.isclose(float(np.diff(placement.global_lons)[0]), SOURCE_SPACING)


def test_the_column_block_stays_inside_the_range_the_clm_tools_accept():
    """Requesting an origin that would run the block off the east edge is a build failure."""
    ds = make_timeseries([10.25, 10.25, 10.25], [0.25, 1.25, 2.25])
    with pytest.raises(ValueError, match=r"±180"):
        create_native_grid_from_dataset(ds, source_spacing=SOURCE_SPACING, lon_origin=179.9)


def test_a_dataset_with_several_cells_per_cluster_is_refused():
    """Distributed mode reaches the grid through another branch and is out of scope
    here; silently averaging its cells would be the wrong answer.
    """
    ds = xr.Dataset(
        {
            "cluster_label": ("cell", np.array([1, 1, 2, 2])),
            "latitude": ("cell", np.array([10.25, 10.75, 44.75, 45.25])),
            "longitude": ("cell", np.array([0.25, 0.75, 1.25, 1.75])),
        }
    )
    with pytest.raises(ValueError, match=r"one row per cluster|one coordinate pair per cluster"):
        create_native_grid_from_dataset(ds, source_spacing=SOURCE_SPACING)


# ---------------------------------------- the file: what actually reaches the model --------


def test_written_grid_declares_the_source_cell_size_on_both_axes(tmp_path):
    """The axis steps `cdf2clm` reads out of the header, on the file that was written.

    Both rows here hold two clusters, so the grid is 2 × 2 and neither axis is padded.
    """
    out = tmp_path / "grid"
    labels_csv = str(tmp_path / "labels.csv")
    write_labels_csv(labels_csv, 4)
    ds = make_timeseries([10.25, 10.25, 44.75, 44.75], [0.25, 1.25, 2.25, 3.25])

    files = build_reduced_grid(
        ds, str(out), source_spacing=SOURCE_SPACING, labels_csv=labels_csv, n_repeat=1
    )
    with xr.open_dataset(files["temperature"]) as written:
        lat = written["latitude"].values.astype(float)
        lon = written["longitude"].values.astype(float)
        assert np.allclose(np.diff(lat), SOURCE_SPACING)
        assert np.allclose(np.diff(lon), SOURCE_SPACING)
        assert written.sizes == {"time": 3, "latitude": 70, "longitude": 2}


def test_a_single_column_grid_is_padded_at_the_source_spacing_not_at_0p1(tmp_path):
    """Every cluster on its own row makes the grid one column wide, and the CLM tools reject
    a 1-wide grid — so a column is appended. It used to be appended 0.1° away, which declared
    a cell size 5× too small on the longitude axis; the padding now follows the source grid.
    """
    out = tmp_path / "grid"
    labels_csv = str(tmp_path / "labels.csv")
    write_labels_csv(labels_csv, 3)
    ds = make_timeseries([10.25, 44.75, -0.25], [0.25, 1.25, 2.25])

    files = build_reduced_grid(
        ds, str(out), source_spacing=SOURCE_SPACING, labels_csv=labels_csv, n_repeat=1
    )
    with xr.open_dataset(files["temperature"]) as written:
        lon = written["longitude"].values.astype(float)
        assert len(lon) == 2
        assert np.isclose(float(lon[1] - lon[0]), SOURCE_SPACING)


def test_every_cluster_owns_its_slots_and_the_compact_map_points_at_them(tmp_path):
    """The check that makes the round trip safe: the map the projection back reads is the
    only thing connecting a simulated cell to the original cells it stands for, so it must
    agree with the file, slot for slot. ``build_reduced_grid`` fails the build if it does not.
    """
    out = tmp_path / "grid"
    labels_csv = str(tmp_path / "labels.csv")
    write_labels_csv(labels_csv, 5)
    ds = make_timeseries([10.25, 10.25, 44.75, -0.25, 10.25], [0.25, 1.25, 2.25, 3.25, 4.25])

    files = build_reduced_grid(
        ds, str(out), source_spacing=SOURCE_SPACING, labels_csv=labels_csv, n_repeat=2
    )
    compact = pd.read_csv(str(out / "cluster_compact_map_5.csv"))
    with xr.open_dataset(files["temperature"]) as written:
        grid_labels = written["cluster_label"].values
        values = written["temperature"].values

    assert int((grid_labels >= 0).sum()) == 5 * 2
    for _, row in compact.iterrows():
        label = int(row["cluster_label"])
        block = grid_labels[
            int(row["lat_index"]),
            int(row["cluster_index_start"]) : int(row["cluster_index_end"]) + 1,
        ]
        assert block.tolist() == [label] * 2
        # and the value sitting in those slots is that cluster's own timeseries
        placed = values[:, int(row["lat_index"]), int(row["cluster_index_start"])]
        assert np.allclose(placed, label * 100.0 + np.arange(3))


def test_the_placement_record_carries_the_true_coordinates(tmp_path):
    """The written longitudes are a packed block, not each cell's meridian. That is only
    admissible because the true coordinates are written down — so they are, and the recorded
    latitude displacement is exactly zero for every cluster.
    """
    out = tmp_path / "grid"
    labels_csv = str(tmp_path / "labels.csv")
    write_labels_csv(labels_csv, 3)
    rep_lat = [10.25, 10.25, 44.75]
    rep_lon = [0.25, 111.25, 2.25]
    ds = make_timeseries(rep_lat, rep_lon)

    build_reduced_grid(
        ds, str(out), source_spacing=SOURCE_SPACING, labels_csv=labels_csv, n_repeat=1
    )
    rec = pd.read_csv(str(out / "cell_placement_3.csv"))
    assert rec["source_lat"].tolist() == rep_lat
    assert rec["source_lon"].tolist() == rep_lon
    assert rec["grid_lat"].tolist() == rep_lat
    assert float(rec["lat_displacement_deg"].abs().max()) == 0.0

    # the reconstruction path's own record says the same thing, in its own column names
    adj = pd.read_csv(str(out / "latitude_adjustments_3.csv"))
    assert adj["original_lat"].tolist() == rep_lat
    assert float(adj["deviation"].abs().max()) == 0.0


@pytest.mark.roundtrip
def test_the_round_trip_recovers_every_original_cell(synthetic_data, tmp_path):
    """Build with the public build call, project back with the public project-back call.

    The 8×8 synthetic grid is a real half-degree lattice, so its cells' own latitudes are
    valid placements. Each cluster's representative is one of its members; the "model output"
    is written on the grid that was built — same axes, LPJmL's ``lat``/``lon`` dimension
    names — with a distinct value per cluster. Every original cell must come back carrying its
    own cluster's value, which is what makes the two calls one round trip.
    """
    _datasets, registry = synthetic_data
    orig_ids = np.asarray(registry.get_valid_original_ids())
    cell_lat, cell_lon = registry.get_valid_lat_lon()

    n_clusters = 4
    cell_labels = (np.arange(len(orig_ids)) % n_clusters) + 1
    labels_csv = str(tmp_path / "labels.csv")
    pd.DataFrame({"cell_id": orig_ids, "cluster_label": cell_labels}).to_csv(
        labels_csv, index=False
    )

    # The representative of each cluster is one of its members — a real cell, as the extractor
    # picks it. Chosen so that two clusters share each of two latitude rows.
    first = [
        int(np.flatnonzero(cell_labels == label)[label - 1]) for label in range(1, n_clusters + 1)
    ]
    ds = make_timeseries(
        [float(cell_lat[i]) for i in first], [float(cell_lon[i]) for i in first], n_time=1
    )

    out = tmp_path / "grid"
    files = build_reduced_grid(
        ds, str(out), source_spacing=SOURCE_SPACING, labels_csv=labels_csv, n_repeat=1
    )

    # "Model output" on the reduced grid: cluster label times 7, everywhere a cluster sits.
    with xr.open_dataset(files["temperature"]) as written:
        grid_labels = written["cluster_label"].values
        lat_axis = written["latitude"].values
        lon_axis = written["longitude"].values
    payload = np.where(grid_labels >= 0, grid_labels * 7.0, np.nan)[None, :, :]
    model_out = str(tmp_path / "vegc_reduced.nc")
    xr.Dataset(
        {"vegc": (("time", "lat", "lon"), payload.astype("float32"))},
        coords={"time": [0], "lat": lat_axis, "lon": lon_axis},
    ).to_netcdf(model_out)

    result = ccp.reconstruct_original_grid(
        model_out,
        registry=registry,
        id_mapping_csv=str(out / f"cluster_id_mapping_{n_clusters}.csv"),
        compact_map_csv=str(out / f"cluster_compact_map_{n_clusters}.csv"),
        output_dir=str(tmp_path / "back"),
        kind="output",
    )
    with xr.open_dataset(result.path) as full:
        recovered = full["vegc"].values[0][registry.get_valid_mask()]

    assert not np.any(np.isnan(recovered)), "every original cell must be filled"
    assert np.allclose(recovered, cell_labels * 7.0)


def test_no_variable_to_write_is_an_error_not_an_empty_directory(tmp_path):
    ds = xr.Dataset(
        {
            "cluster_label": ("cluster", np.array([1, 2])),
            "latitude": ("cluster", np.array([10.25, 44.75])),
            "longitude": ("cluster", np.array([0.25, 1.25])),
        }
    )
    labels_csv = str(tmp_path / "labels.csv")
    write_labels_csv(labels_csv, 2)
    with pytest.raises(ValueError, match="no variable to write"):
        build_reduced_grid(
            ds, str(tmp_path / "grid"), source_spacing=SOURCE_SPACING, labels_csv=labels_csv
        )


def test_the_old_construction_still_works_and_still_places_cells_at_the_centre(tmp_path):
    """The centre-latitude builder is not deleted — a caller whose latitudes are irregular
    needs it — so this asserts it is still reachable and still does its own thing.
    """
    ds = make_timeseries([10.25, 44.75], [0.25, 1.25])
    _, _, adjusted, _, spacing, _ = create_regular_grid_from_dataset(
        ds, 1, str(tmp_path), min_grid_spacing=0.1
    )
    assert spacing > 0
    # centres are the flipped hemisphere in this fixture, and that is where it puts them
    assert np.all(adjusted < 0)
    assert os.path.exists(str(tmp_path / "latitude_adjustments_2.csv"))


# ------------------------------------- the map the projection back reads --------------------


def _build_two_grids_sharing_one_id_mapping(tmp_path):
    """Two builds of the SAME clusters at DIFFERENT latitudes, reusing one ID mapping.

    That is a common deployment shape: one clustering, then a family of grids that
    differ only in where the cells are placed, each needing its own projection map. The ID
    mapping is a property of the *clustering* (which original cell belongs to which cluster),
    so reusing it is correct and deliberate. The compact map is a property of the *grid*
    (which row each cluster sits in), so inheriting one is not.
    """
    labels_csv = str(tmp_path / "labels.csv")
    write_labels_csv(labels_csv, 4)

    shared = tmp_path / "shared"
    first = build_reduced_grid(
        make_timeseries([10.25, 10.25, 44.75, 44.75], [0.25, 1.25, 2.25, 3.25]),
        str(tmp_path / "grid_first"),
        source_spacing=SOURCE_SPACING,
        labels_csv=labels_csv,
        artifacts_dir=str(shared),
    )
    id_mapping = str(shared / "cluster_id_mapping_4.csv")
    assert os.path.exists(id_mapping)
    assert os.path.exists(str(shared / "cluster_compact_map_4.csv"))

    own = tmp_path / "own"
    second = build_reduced_grid(
        # every cluster on its own row now, and shifted — a different grid entirely
        make_timeseries([-20.25, 0.75, 30.25, 60.75], [0.25, 1.25, 2.25, 3.25]),
        str(tmp_path / "grid_second"),
        source_spacing=SOURCE_SPACING,
        labels_csv=labels_csv,
        artifacts_dir=str(own),
        id_mapping_csv=id_mapping,
    )
    return first, second, shared, own


def test_a_reused_id_mapping_does_not_inherit_another_grids_compact_map(tmp_path):
    """Regression: a reused ID mapping must not pick up another grid's compact map.

    Reusing an ID mapping used to decide where the compact map went, so the second build
    looked in the shared directory, found the first build's map, kept it, and wrote none of
    its own — leaving the one table the projection back reads describing a grid that was never
    run. On four real displaced grids that map put 66 of 67 clusters in the wrong row.
    """
    _first, second, shared, own = _build_two_grids_sharing_one_id_mapping(tmp_path)

    mine = own / "cluster_compact_map_4.csv"
    assert mine.exists(), "the second build must write its own compact map"

    # it describes the grid the second build actually wrote, slot for slot
    with xr.open_dataset(second["temperature"]) as written:
        grid_labels = written["cluster_label"].values
    for _, row in pd.read_csv(mine).iterrows():
        block = grid_labels[
            int(row["lat_index"]),
            int(row["cluster_index_start"]) : int(row["cluster_index_end"]) + 1,
        ]
        assert block.tolist() == [int(row["cluster_label"])]

    # and the first build's map is neither reused nor overwritten: other runs project with it
    theirs = pd.read_csv(str(shared / "cluster_compact_map_4.csv"))
    assert not theirs.equals(pd.read_csv(mine)), "two different grids, two different maps"
    assert sorted(theirs["lat_index"].tolist()) == [0, 0, 69, 69]


@pytest.mark.roundtrip
def test_the_round_trip_survives_a_reused_id_mapping(synthetic_data, tmp_path):
    """Build a second grid on a shared ID mapping, then project its output back.

    The projection is only ever as good as the map it is handed, so the round trip is the
    test that matters: every original cell must come back carrying its own cluster's value,
    with the map the second build wrote for itself.
    """
    _datasets, registry = synthetic_data
    orig_ids = np.asarray(registry.get_valid_original_ids())
    cell_lat, cell_lon = registry.get_valid_lat_lon()

    n_clusters = 4
    cell_labels = (np.arange(len(orig_ids)) % n_clusters) + 1
    labels_csv = str(tmp_path / "labels.csv")
    pd.DataFrame({"cell_id": orig_ids, "cluster_label": cell_labels}).to_csv(
        labels_csv, index=False
    )
    members = [
        int(np.flatnonzero(cell_labels == label)[label - 1]) for label in range(1, n_clusters + 1)
    ]
    rep_lat = [float(cell_lat[i]) for i in members]
    rep_lon = [float(cell_lon[i]) for i in members]

    shared = tmp_path / "shared"
    build_reduced_grid(
        make_timeseries(rep_lat, rep_lon, n_time=1),
        str(tmp_path / "grid_first"),
        source_spacing=SOURCE_SPACING,
        labels_csv=labels_csv,
        artifacts_dir=str(shared),
    )

    # the same clusters, uniformly displaced
    own = tmp_path / "own"
    shifted = [lat + 2.0 for lat in rep_lat]
    files = build_reduced_grid(
        make_timeseries(shifted, rep_lon, n_time=1),
        str(tmp_path / "grid_second"),
        source_spacing=SOURCE_SPACING,
        labels_csv=labels_csv,
        artifacts_dir=str(own),
        id_mapping_csv=str(shared / f"cluster_id_mapping_{n_clusters}.csv"),
    )

    with xr.open_dataset(files["temperature"]) as written:
        grid_labels = written["cluster_label"].values
        lat_axis = written["latitude"].values
        lon_axis = written["longitude"].values
    payload = np.where(grid_labels >= 0, grid_labels * 7.0, np.nan)[None, :, :]
    model_out = str(tmp_path / "vegc_reduced.nc")
    xr.Dataset(
        {"vegc": (("time", "lat", "lon"), payload.astype("float32"))},
        coords={"time": [0], "lat": lat_axis, "lon": lon_axis},
    ).to_netcdf(model_out)

    result = ccp.reconstruct_original_grid(
        model_out,
        registry=registry,
        id_mapping_csv=str(shared / f"cluster_id_mapping_{n_clusters}.csv"),
        compact_map_csv=str(own / f"cluster_compact_map_{n_clusters}.csv"),
        output_dir=str(tmp_path / "back"),
        kind="output",
    )
    with xr.open_dataset(result.path) as full:
        recovered = full["vegc"].values[0][registry.get_valid_mask()]

    assert not np.any(np.isnan(recovered)), "every original cell must be filled"
    assert np.allclose(recovered, cell_labels * 7.0)


def test_a_missing_compact_map_fails_the_check_instead_of_skipping_it(tmp_path):
    """``verify_written_grid`` used to return quietly when the map was not there, so a build
    that wrote none passed the check that exists to catch exactly that.
    """
    out = tmp_path / "grid"
    labels_csv = str(tmp_path / "labels.csv")
    write_labels_csv(labels_csv, 2)
    files = build_reduced_grid(
        make_timeseries([10.25, 44.75], [0.25, 1.25]),
        str(out),
        source_spacing=SOURCE_SPACING,
        labels_csv=labels_csv,
    )
    # internal on purpose: `build_reduced_grid` is the public way to get this check run
    from climclusterpy.grid import verify_written_grid

    with pytest.raises(ValueError, match="does not exist"):
        verify_written_grid(
            files["temperature"],
            source_spacing=SOURCE_SPACING,
            n_clusters=2,
            compact_map_csv=str(tmp_path / "nowhere" / "cluster_compact_map_2.csv"),
        )
