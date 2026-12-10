"""Bringing any other model input onto a reduced grid: ``slot_sources`` and ``subset_inputs``.

Pinned here, on the synthetic grid:

* ``slot_sources`` says where every written slot sits and whose data it carries, and flags the
  slots that do not sit at their source -- the repeats of the distributed choice;
* a NetCDF input is written on the reduced grid's lattice with every slot holding its SOURCE
  cell's values, in the input's own type and attributes, so a reader that goes by coordinate
  gets the right data even at a repeated slot; non-spatial variables are copied unchanged;
* LPJmL ``.clm``, ``.clm.json`` and raw inputs are cut into the order of the reduced grid's own
  grid file, each record matched to its source cell by coordinate in the full grid file -- which
  here is deliberately in another order, so a positional join would fail;
* ``cell_index_in_grid`` finds cells by coordinate and refuses one that is not there.
"""

from __future__ import annotations

import json
import struct

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import create_clusters, load_clusters, subset_inputs
from climclusterpy.io import cell_index_in_grid, read_lpjml_grid
from climclusterpy.io.lpjml import read_lpjml_header


@pytest.fixture
def distributed(synthetic_paths, synthetic_dir, tmp_path):
    # Many small clusters and more draws than members: some slots must repeat a cell.
    return create_clusters(
        synthetic_dir,
        n_clusters=12,
        cell_selection="distributed",
        npatch=6,
        cells_per_cluster=6,
        seed=4,
        n_jobs=1,
        output_dir=str(tmp_path / "grid"),
    )


@pytest.fixture
def source_coords(synthetic_paths):
    with xr.open_dataset(synthetic_paths.soil_code) as ds:
        lat_name = "lat" if "lat" in ds.coords else "latitude"
        lon_name = "lon" if "lon" in ds.coords else "longitude"
        return ds[lat_name].values.astype(float), ds[lon_name].values.astype(float)


class TestSlotSources:
    def test_distributed(self, distributed):
        slots = distributed.slot_sources
        assert list(slots.columns) == [
            "slot",
            "cluster_label",
            "cell_id",
            "source_latitude",
            "source_longitude",
            "grid_latitude",
            "grid_longitude",
            "at_source",
        ]
        assert len(slots) == 12 * 6
        assert slots.duplicated("cell_id").any()
        # Every drawn cell sits at its own position exactly once; its other copies (the repeats
        # of a small region) sit elsewhere, and only those are flagged.
        per_cell = slots.groupby("cell_id")["at_source"].agg(["sum", "size"])
        assert (per_cell["sum"] == 1).all()
        assert int((~slots["at_source"]).sum()) == int((per_cell["size"] - 1).sum())
        # The source is the cell's own position in the label table.
        coords = distributed.labels.set_index("cell_id").loc[slots["cell_id"]]
        np.testing.assert_allclose(slots["source_latitude"], coords["latitude"])
        np.testing.assert_allclose(slots["source_longitude"], coords["longitude"])

    def test_survives_reloading(self, distributed):
        pd.testing.assert_frame_equal(
            load_clusters(distributed.output_dir).slot_sources, distributed.slot_sources
        )

    def test_native_medoid_grid(self, synthetic_paths, synthetic_dir, tmp_path):
        res = create_clusters(
            synthetic_dir, n_clusters=5, n_repeat=2, output_dir=str(tmp_path / "c"), n_jobs=1
        )
        slots = res.slot_sources
        assert len(slots) == 10
        np.testing.assert_allclose(slots["grid_latitude"], slots["source_latitude"])
        assert set(slots["cluster_label"]) == set(range(1, 6))


def _netcdf_input(path, lat, lon):
    """An input with a series variable, a static int variable with a fill, and a CO2 series."""
    n_t = 5
    cell = np.arange(lat.size * lon.size, dtype=np.float32).reshape(lat.size, lon.size)
    with netCDF4.Dataset(path, "w") as nc:
        nc.title = "test input"
        nc.createDimension("time", None)
        nc.createDimension("lat", lat.size)
        nc.createDimension("lon", lon.size)
        nc.createVariable("time", "f8", ("time",))[:] = np.arange(n_t)
        la = nc.createVariable("lat", "f8", ("lat",))
        la[:] = lat
        la.units = "degrees_north"
        nc.createVariable("lon", "f8", ("lon",))[:] = lon
        wind = nc.createVariable(
            "wind", "f4", ("time", "lat", "lon"), zlib=True, chunksizes=(2, 3, 3)
        )
        wind.units = "m s-1"
        wind[:] = cell[None] * 10 + np.arange(n_t)[:, None, None]
        ph = nc.createVariable("ph", "i2", ("lat", "lon"), fill_value=np.int16(-99))
        ph[:] = (cell % 700).astype(np.int16)
        nc.createVariable("co2", "f4", ("time",))[:] = 280 + np.arange(n_t)
    return path


def test_netcdf_input_holds_each_slots_source_values(distributed, source_coords, tmp_path):
    lat, lon = source_coords
    src = _netcdf_input(str(tmp_path / "extra.nc"), lat, lon)
    written = subset_inputs(distributed, {"extra": src}, str(tmp_path / "cut"), n_jobs=2)

    slots = distributed.slot_sources
    with (
        xr.open_dataset(src, mask_and_scale=False) as a,
        xr.open_dataset(written["extra"], mask_and_scale=False) as b,
    ):
        assert b["ph"].dtype == np.int16
        assert b["wind"].attrs["units"] == "m s-1"
        assert b.attrs["title"] == "test input"
        np.testing.assert_array_equal(a["co2"].values, b["co2"].values)
        for r in slots.itertuples():
            src_pt = {"lat": r.source_latitude, "lon": r.source_longitude}
            grid_pt = {"lat": r.grid_latitude, "lon": r.grid_longitude}
            np.testing.assert_array_equal(
                b["wind"].sel(grid_pt).values, a["wind"].sel(src_pt).values
            )
            assert int(b["ph"].sel(grid_pt)) == int(a["ph"].sel(src_pt))
        # Every other grid cell is fill.
        assert int((b["ph"].values != -99).sum()) == len(slots)
    record = json.load(open(tmp_path / "cut" / "subset_inputs.json"))
    assert record["n_slots"] == len(slots)


# ---------------------------------------------------------------------------- LPJmL binaries


def _header(ident: bytes, version: int, *, ncell, nyear=1, nbands=1, datatype=3, scalar=1.0):
    fields = struct.pack("<6i", 1, 1901, nyear, 0, ncell, nbands)
    if version >= 2:
        fields += struct.pack("<ff", 0.5, scalar)
    if version >= 3:
        fields += struct.pack("<fi", 0.5, datatype)
    if version == 4:
        fields += struct.pack("<ii", 1, 1)
    return ident + struct.pack("<i", version) + fields


def _write_grid(path, lon, lat):
    values = np.column_stack([lon, lat]) * 100
    with open(path, "wb") as fh:
        fh.write(_header(b"LPJGRID", 4, ncell=len(lon), nbands=2, datatype=1, scalar=0.01))
        np.round(values).astype("<i2").tofile(fh)


@pytest.fixture
def lpjml_files(distributed, tmp_path):
    labels = distributed.labels
    # The full grid in LONGITUDE-major order: a positional join with the package's order fails.
    full = labels.sort_values(["longitude", "latitude"]).reset_index(drop=True)
    _write_grid(tmp_path / "grid.clm", full["longitude"], full["latitude"])
    n = len(full)
    nyear, nbands = 3, 2
    record = (
        full["cell_id"].to_numpy()[None, :, None] * 100.0
        + np.arange(nyear)[:, None, None] * 10
        + np.arange(nbands)[None, None, :]
    ).astype("<f4")
    with open(tmp_path / "input.clm", "wb") as fh:
        fh.write(_header(b"LPJCLIM", 3, ncell=n, nyear=nyear, nbands=nbands))
        record.tofile(fh)
    record.tofile(tmp_path / "input_meta.bin")
    (tmp_path / "input.clm.json").write_text(
        json.dumps(
            {
                "filename": "input_meta.bin",
                "ncell": n,
                "nyear": nyear,
                "nbands": nbands,
                "datatype": "float",
                "order": "cellyear",
                "grid": {"filename": "grid.clm"},
            }
        )
    )
    (full["cell_id"].to_numpy() % 250).astype(np.uint8).tofile(tmp_path / "soil.bin")

    # The reduced grid's own grid file, in an order of its own.
    slots = distributed.slot_sources.sample(frac=1, random_state=0)
    _write_grid(tmp_path / "reduced_grid.clm", slots["grid_longitude"], slots["grid_latitude"])
    return tmp_path, full, slots


def test_lpjml_inputs_are_cut_in_the_reduced_grids_order(distributed, lpjml_files, tmp_path):
    folder, full, slots = lpjml_files
    out = tmp_path / "cut"
    written = subset_inputs(
        distributed,
        [str(folder / "input.clm"), str(folder / "input.clm.json"), str(folder / "soil.bin")],
        str(out),
        source_grid=str(folder / "grid.clm"),
        target_grid=str(folder / "reduced_grid.clm"),
    )
    n = len(slots)
    want_ids = slots["cell_id"].to_numpy()

    header, offset = read_lpjml_header(written["input"])
    assert header["ncell"] == n and header["firstcell"] == 0 and header["nyear"] == 3
    clm = np.fromfile(written["input"], dtype="<f4", offset=offset).reshape(3, n, 2)
    np.testing.assert_array_equal(clm[0, :, 0], want_ids * 100.0)
    np.testing.assert_array_equal(clm[2, :, 1], want_ids * 100.0 + 21)

    meta = json.loads(open(written["input.clm"]).read())
    assert meta["ncell"] == n and "grid" not in meta
    data = np.fromfile(out / meta["filename"], dtype="<f4").reshape(3, n, 2)
    np.testing.assert_array_equal(data, clm)

    soil = np.fromfile(written["soil"], dtype=np.uint8)
    np.testing.assert_array_equal(soil, want_ids % 250)


def test_lpjml_inputs_need_both_grids(distributed, lpjml_files, tmp_path):
    folder, _, _ = lpjml_files
    with pytest.raises(ValueError, match=r"source_grid=.*target_grid="):
        subset_inputs(distributed, [str(folder / "input.clm")], str(tmp_path / "x"))


def test_a_grid_file_of_another_reduced_grid_is_refused(distributed, lpjml_files, tmp_path):
    folder, _, _ = lpjml_files
    with pytest.raises(ValueError, match="not this reduced grid's grid file"):
        subset_inputs(
            distributed,
            [str(folder / "input.clm")],
            str(tmp_path / "x"),
            source_grid=str(folder / "grid.clm"),
            target_grid=str(folder / "grid.clm"),
        )


def test_cell_index_in_grid(lpjml_files):
    folder, full, _ = lpjml_files
    grid = read_lpjml_grid(folder / "grid.clm")
    np.testing.assert_allclose(grid["latitude"], full["latitude"])
    pick = [5, 0, 17]
    found = cell_index_in_grid(
        folder / "grid.clm", full["latitude"].iloc[pick], full["longitude"].iloc[pick]
    )
    np.testing.assert_array_equal(found, pick)
    with pytest.raises(ValueError, match="not in"):
        cell_index_in_grid(folder / "grid.clm", [89.75], [179.75])


# ------------------------------------------------- cluster mean in place of the source value


def _member_weights(clusters, weights):
    labels = clusters.labels
    w = np.cos(np.deg2rad(labels["latitude"])) if weights == "area" else 1.0
    return labels.assign(weight=w)


@pytest.mark.parametrize("weights", ["area", "equal"])
def test_netcdf_cluster_mean_gives_every_slot_its_clusters_mean(
    distributed, source_coords, tmp_path, weights
):
    lat, lon = source_coords
    src = _netcdf_input(str(tmp_path / "extra.nc"), lat, lon)
    with netCDF4.Dataset(src, "a") as nc:  # one member cell without a value
        nc["ph"][0, 0] = -99
    written = subset_inputs(
        distributed,
        {"extra": src},
        str(tmp_path / "cut"),
        cluster_mean=["extra"],
        mean_weights=weights,
    )
    members = _member_weights(distributed, weights)
    slots = distributed.slot_sources
    with (
        xr.open_dataset(src, mask_and_scale=False) as a,
        xr.open_dataset(written["extra"], mask_and_scale=False) as b,
    ):
        assert b["ph"].dtype == np.int16 and b["wind"].dtype == np.float32
        np.testing.assert_array_equal(a["co2"].values, b["co2"].values)
        wind_total = 0.0
        for label, cells in members.groupby("cluster_label"):
            pts = {"lat": xr.DataArray(cells["latitude"]), "lon": xr.DataArray(cells["longitude"])}
            w = cells["weight"].to_numpy()
            wind = (a["wind"].sel(pts).values * w).sum(axis=1) / w.sum()
            ph_values = a["ph"].sel(pts).values.astype(float)
            ok = ph_values != -99
            ph = np.rint((ph_values[ok] * w[ok]).sum() / w[ok].sum())
            for r in slots[slots["cluster_label"] == label].itertuples():
                grid_pt = {"lat": r.grid_latitude, "lon": r.grid_longitude}
                np.testing.assert_allclose(b["wind"].sel(grid_pt).values, wind, rtol=1e-6)
                assert int(b["ph"].sel(grid_pt)) == int(ph)
            wind_total += (wind * w.sum()).sum()
        # What the option is for: mean x total weight per cluster adds up to the full grid's sum.
        full = (
            a["wind"]
            .sel(lat=xr.DataArray(members["latitude"]), lon=xr.DataArray(members["longitude"]))
            .values
            * members["weight"].to_numpy()
        ).sum()
        # The values are float32, so the two sums (in another order) agree to float32 precision.
        np.testing.assert_allclose(wind_total, full, rtol=1e-6)
        assert int((b["ph"].values != -99).sum()) == len(slots)
    record = json.load(open(tmp_path / "cut" / "subset_inputs.json"))
    assert record["inputs"]["extra"]["value"] == "cluster mean"
    assert record["inputs"]["extra"]["mean_weights"] == weights


def _write_landuse(folder, full, nyear=2, nbands=4):
    """A land-use-like input: int16 thousandths, the bands of every cell adding up to 1000."""
    rng = np.random.default_rng(5)
    shares = rng.dirichlet(np.ones(nbands), size=(nyear, len(full)))
    values = np.floor(shares * 1000).astype("<i2")
    values[..., 0] += (1000 - values.sum(axis=-1)).astype("<i2")
    assert (values.sum(axis=-1) == 1000).all()
    with open(folder / "landuse.clm", "wb") as fh:
        fh.write(
            _header(
                b"LPJLUSE", 3, ncell=len(full), nyear=nyear, nbands=nbands, datatype=1, scalar=0.001
            )
        )
        values.tofile(fh)
    values.tofile(folder / "landuse_meta.bin")
    (folder / "landuse2.clm.json").write_text(
        json.dumps(
            {
                "filename": "landuse_meta.bin",
                "ncell": len(full),
                "nyear": nyear,
                "nbands": nbands,
                "datatype": "short",
                "order": "cellyear",
            }
        )
    )
    return values


def test_lpjml_cluster_mean_keeps_band_totals(distributed, lpjml_files, tmp_path):
    folder, full, slots = lpjml_files
    values = _write_landuse(folder, full)
    out = tmp_path / "cut"
    written = subset_inputs(
        distributed,
        {
            "landuse": str(folder / "landuse.clm"),
            "landuse_meta": str(folder / "landuse2.clm.json"),
            "input": str(folder / "input.clm"),
        },
        str(out),
        source_grid=str(folder / "grid.clm"),
        target_grid=str(folder / "reduced_grid.clm"),
        cluster_mean=("landuse", "landuse_meta"),
        mean_weights="equal",
    )
    n = len(slots)
    header, offset = read_lpjml_header(written["landuse"])
    assert header["ncell"] == n and header["nbands"] == 4 and header["datatype"] == 1
    got = np.fromfile(written["landuse"], dtype="<i2", offset=offset).reshape(2, n, 4)
    # Bands still add up to exactly one after rounding.
    assert (got.sum(axis=-1) == 1000).all()
    cluster_of = distributed.labels.set_index("cell_id")["cluster_label"]
    full_cluster = cluster_of.loc[full["cell_id"]].to_numpy()
    for k, label in enumerate(slots["cluster_label"].to_numpy()):
        exact = values[:, full_cluster == label, :].astype(float).mean(axis=1)
        assert np.abs(got[:, k, :] - exact).max() < 1.0
    meta = json.loads(open(written["landuse_meta"]).read())
    np.testing.assert_array_equal(
        np.fromfile(out / meta["filename"], dtype="<i2").reshape(2, n, 4), got
    )
    # An input not named in cluster_mean is still each slot's own source record.
    _, off = read_lpjml_header(written["input"])
    clm = np.fromfile(written["input"], dtype="<f4", offset=off).reshape(3, n, 2)
    np.testing.assert_array_equal(clm[0, :, 0], slots["cell_id"].to_numpy() * 100.0)


def test_cluster_mean_refuses_what_it_cannot_average(distributed, lpjml_files, tmp_path):
    folder, _, _ = lpjml_files
    grids = dict(source_grid=str(folder / "grid.clm"), target_grid=str(folder / "reduced_grid.clm"))
    with pytest.raises(ValueError, match="not among the inputs"):
        subset_inputs(
            distributed,
            [str(folder / "input.clm")],
            str(tmp_path / "a"),
            cluster_mean=["x"],
            **grids,
        )
    with pytest.raises(ValueError, match="header-less file"):
        subset_inputs(
            distributed,
            [str(folder / "soil.bin")],
            str(tmp_path / "b"),
            cluster_mean=["soil"],
            **grids,
        )
    with pytest.raises(ValueError, match="mean_weights"):
        subset_inputs(
            distributed,
            [str(folder / "input.clm")],
            str(tmp_path / "c"),
            cluster_mean=["input"],
            mean_weights="land",
            **grids,
        )


def test_inputs_holding_cell_indices_give_a_warning(distributed, lpjml_files, tmp_path, recwarn):
    folder, full, _ = lpjml_files
    with open(folder / "routing.clm", "wb") as fh:
        fh.write(_header(b"LPJDRAI", 3, ncell=len(full), nbands=2, datatype=2))
        np.zeros((len(full), 2), dtype="<i4").tofile(fh)
    np.zeros(len(full), dtype="<i4").tofile(folder / "neighb_irrig.bin")
    grids = dict(source_grid=str(folder / "grid.clm"), target_grid=str(folder / "reduced_grid.clm"))
    with pytest.warns(UserWarning, match="river routing") as caught:
        subset_inputs(
            distributed,
            [str(folder / "routing.clm"), str(folder / "neighb_irrig.bin")],
            str(tmp_path / "w"),
            **grids,
        )
    assert any("neighbour irrigation" in str(w.message) for w in caught)
    record = json.load(open(tmp_path / "w" / "subset_inputs.json"))
    assert "cell_index_input" in record["inputs"]["routing"]

    recwarn.clear()
    subset_inputs(distributed, [str(folder / "input.clm")], str(tmp_path / "quiet"), **grids)
    assert not [w for w in recwarn if "positions of other cells" in str(w.message)]
