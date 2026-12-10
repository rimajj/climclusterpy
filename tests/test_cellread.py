"""Reading a few cells' series straight from a chunked NetCDF file (``io/cellread.py``).

The direct read replaces, for the distributed cell choice, a path that decompressed each stored
block several times and the whole globe each time. It is only worth having if it is exact, so
these tests pin, against what the loader itself returns for the same file:

* identical values, NaN placement included -- float32 and float64 files, a ``_FillValue``, a
  ``missing_value``, longitudes stored 0..360, any axis order;
* each stored block that holds a requested cell is read exactly once, and no other block is;
* the same answer from one process and from several;
* ``None`` -- keep the general path -- wherever the file could disagree with the loaded variable;
* end to end, a distributed grid built with the direct read on and off is the same grid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy.data.loader import _canonicalize_variable, _open_dataset
from climclusterpy.io import cellread
from climclusterpy.io.cellread import _spatial_groups, direct_source, read_cell_series

N_TIME, N_LAT, N_LON = 40, 12, 20
CHUNKS = (7, 4, 5)


def _write(
    path,
    *,
    dtype="f4",
    fill=None,
    missing=None,
    lon0=0.25,
    dims=("time", "lat", "lon"),
    scale=None,
    chunks=CHUNKS,
):
    rng = np.random.default_rng(3)
    lat = 10.25 - 0.5 * np.arange(N_LAT)
    lon = lon0 + 0.5 * np.arange(N_LON)
    data = rng.random((N_TIME, N_LAT, N_LON)).astype(dtype)
    data[:, 0, 0] = np.nan
    coords = {"time": np.arange(N_TIME), "lat": lat, "lon": lon}
    da = xr.DataArray(data, dims=("time", "lat", "lon"), coords=coords, name="pr")
    encoding = {
        "zlib": True,
        "chunksizes": tuple(chunks[("time", "lat", "lon").index(d)] for d in dims),
    }
    if fill is not None:
        da.values[:, 1, 1] = np.nan
        encoding["_FillValue"] = fill
    if missing is not None:
        da.attrs["missing_value"] = missing
    if scale is not None:
        encoding.update(dtype="int16", scale_factor=scale, _FillValue=-32768)
    da.transpose(*dims).to_dataset().to_netcdf(path, encoding={"pr": encoding})
    return path


def _loaded(path):
    ds = _canonicalize_variable(_open_dataset(str(path)), target="precipitation", synonyms=("pr",))
    return ds["precipitation"].transpose("time", "latitude", "longitude")


def _cells(da, n=15, seed=0):
    rng = np.random.default_rng(seed)
    flat = rng.choice(N_LAT * N_LON, size=n, replace=False)
    li, lo = flat // N_LON, flat % N_LON
    li[0], lo[0] = 0, 0  # an all-NaN cell
    li[1], lo[1] = 1, 1  # the cell written as _FillValue, when there is one
    return li, lo


def _direct(da, li, lo, n_jobs=1):
    src = direct_source(da, da["latitude"].values[li], da["longitude"].values[lo])
    assert src is not None
    out, reads = read_cell_series({"precipitation": src}, n_jobs=n_jobs)
    return src, out["precipitation"], reads["precipitation"]


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"dtype": "f8"},
        {"fill": np.float32(-9999.0)},
        {"missing": np.float32(1e20)},
        {"lon0": 180.25},
        {"dims": ("lat", "lon", "time")},
    ],
    ids=["f4", "f8", "fillvalue", "missing_value", "lon_0_360", "time_last"],
)
def test_direct_read_equals_the_loaded_variable(tmp_path, kw):
    da = _loaded(_write(tmp_path / "pr.nc", **kw))
    li, lo = _cells(da)
    _, got, _ = _direct(da, li, lo)
    want = da.values[:, li, lo].astype(np.float32)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, want)
    assert np.isnan(got[:, 0]).all()


def test_each_needed_stored_block_is_read_once_and_no_other(tmp_path):
    da = _loaded(_write(tmp_path / "pr.nc"))
    li, lo = _cells(da)
    src, _, reads = _direct(da, li, lo)
    n_time_blocks = -(-N_TIME // CHUNKS[0])
    touched = {(a // CHUNKS[1], b // CHUNKS[2]) for a, b in zip(li, lo)}
    assert len(_spatial_groups(src)) == len(touched)
    assert reads == n_time_blocks * len(touched)
    assert len(touched) < (N_LAT // CHUNKS[1]) * (N_LON // CHUNKS[2])


def test_worker_processes_give_the_same_answer(tmp_path):
    da = _loaded(_write(tmp_path / "pr.nc", fill=np.float32(-9999.0)))
    li, lo = _cells(da)
    _, serial, reads_serial = _direct(da, li, lo, n_jobs=1)
    _, parallel, reads_parallel = _direct(da, li, lo, n_jobs=3)
    np.testing.assert_array_equal(serial, parallel)
    assert reads_serial == reads_parallel


class TestFallsBackWhereTheFileCouldDisagree:
    def test_packed_data(self, tmp_path):
        da = _loaded(_write(tmp_path / "pr.nc", scale=0.001))
        li, lo = _cells(da)
        assert direct_source(da, da.latitude.values[li], da.longitude.values[lo]) is None

    def test_a_time_subset(self, tmp_path):
        da = _loaded(_write(tmp_path / "pr.nc")).isel(time=slice(0, 10))
        li, lo = _cells(da)
        assert direct_source(da, da.latitude.values[li], da.longitude.values[lo]) is None

    def test_a_reversed_time_axis(self, tmp_path):
        """The file is read in its own order, so a reordered axis must not be read (3.25)."""
        da = _loaded(_write(tmp_path / "pr.nc"))
        li, lo = _cells(da)
        assert direct_source(da, da.latitude.values[li], da.longitude.values[lo]) is not None
        rev = da.isel(time=slice(None, None, -1))
        assert direct_source(rev, rev.latitude.values[li], rev.longitude.values[lo]) is None

    def test_a_cell_not_on_the_file_grid(self, tmp_path):
        da = _loaded(_write(tmp_path / "pr.nc"))
        assert direct_source(da, np.array([10.3]), np.array([0.25])) is None

    def test_an_in_memory_variable_has_no_source(self):
        da = xr.DataArray(
            np.zeros((3, 2, 2), "f4"),
            dims=("time", "latitude", "longitude"),
            coords={"latitude": [0.25, 0.75], "longitude": [0.25, 0.75]},
            name="x",
        )
        assert direct_source(da, np.array([0.25]), np.array([0.25])) is None


def test_distributed_grid_is_the_same_with_and_without_the_direct_read(
    synthetic_paths, synthetic_dir, tmp_path, monkeypatch, caplog
):
    import logging

    from climclusterpy import create_clusters

    def build(name):
        return create_clusters(
            synthetic_dir,
            n_clusters=4,
            cell_selection="distributed",
            npatch=4,
            cells_per_cluster=4,
            seed=5,
            output_dir=str(tmp_path / name),
            n_jobs=2,
            preload_climate=False,
        )

    monkeypatch.setenv("CLIMCLUSTERPY_DIRECT_READ", "0")
    general = build("general")
    monkeypatch.setenv("CLIMCLUSTERPY_DIRECT_READ", "1")
    with caplog.at_level(logging.DEBUG, logger="climclusterpy.timeseries.distributed"):
        direct = build("direct")
    # The comparison means nothing unless the second build really read the files directly.
    assert "straight from the input files" in caplog.text
    assert "not readable straight from its file" not in caplog.text

    pd.testing.assert_frame_equal(
        pd.read_csv(general.distributed_mapping_csv), pd.read_csv(direct.distributed_mapping_csv)
    )
    for name, path in general.netcdf_files.items():
        if name.startswith("__") or not str(path).endswith(".nc"):
            continue
        with xr.open_dataset(path) as a, xr.open_dataset(direct.netcdf_files[name]) as b:
            xr.testing.assert_identical(a.load(), b.load())


# --------------------------------------------------- how the work is split (finding 3.3)


def test_one_step_blocks_are_read_together_with_the_same_values(tmp_path, monkeypatch):
    # A file stored one time step per block (an unlimited time dimension) gave one read and
    # one worker task per step; consecutive short blocks are now read together.
    da = _loaded(_write(tmp_path / "pr.nc", chunks=(1, 4, 5), fill=np.float32(-9999.0)))
    li, lo = _cells(da)
    src = direct_source(da, da["latitude"].values[li], da["longitude"].values[lo])
    monkeypatch.setattr(cellread, "READ_BYTES", 8 * 4 * 5 * 4)  # 8 steps of one block per read
    ranges = cellread._read_ranges(src)
    assert [r[2] for r in ranges] == [8] * 5
    assert ranges[0][:2] == (0, 8) and ranges[-1][:2] == (32, 40)
    want = da.values[:, li, lo].astype(np.float32)
    touched = {(a // 4, b // 5) for a, b in zip(li, lo)}
    for n_jobs in (1, 3):
        got, reads = read_cell_series({"pr": src}, n_jobs=n_jobs)
        np.testing.assert_array_equal(got["pr"], want)
        # still counted per stored block: every needed block once, no other
        assert reads["pr"] == N_TIME * len(touched)


def test_payload_names_the_cells_instead_of_listing_them(tmp_path):
    da = _loaded(_write(tmp_path / "pr.nc"))
    li, lo = _cells(da, n=60)
    src = direct_source(da, da["latitude"].values[li], da["longitude"].values[lo])
    payload = cellread._task_payload("pr", src, "buf", "cells.npy", cellread._read_ranges(src))
    assert payload["cells"] == "cells.npy"
    assert "lat_index" not in payload and "lon_index" not in payload
    assert len(str(payload)) < 1000  # independent of the number of cells


def test_each_worker_gets_one_task_per_variable(tmp_path, monkeypatch):
    paths = {name: _write(tmp_path / f"{name}.nc", chunks=(1, 4, 5)) for name in ("pr", "tas")}
    sources = {}
    for name, path in paths.items():
        da = _loaded(path)
        li, lo = _cells(da)
        sources[name] = direct_source(da, da["latitude"].values[li], da["longitude"].values[lo])
    monkeypatch.setattr(cellread, "READ_BYTES", 4 * 4 * 5 * 4)  # 10 reads per variable
    seen = []
    real = cellread._task_payload

    def spy(name, source, buffer_path, cells_path, ranges):
        seen.append((name, buffer_path, list(ranges)))
        return real(name, source, buffer_path, cells_path, ranges)

    monkeypatch.setattr(cellread, "_task_payload", spy)
    got, _ = read_cell_series(sources, n_jobs=3)
    # 20 reads over 3 workers: contiguous runs, so at most one task per (worker, variable)
    # and 4 tasks in all (worker 2 reads the end of pr and all of tas, or similar).
    assert len(seen) <= 3 + 1
    covered = {name: sorted(r for n, _, rs in seen if n == name for r in rs) for name in sources}
    for name, src in sources.items():
        assert covered[name] == cellread._read_ranges(src)
        serial, _ = read_cell_series({name: src}, n_jobs=1)
        np.testing.assert_array_equal(got[name], serial[name])
