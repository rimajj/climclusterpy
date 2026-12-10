"""Read the full time series of a few grid cells straight from a chunked NetCDF file.

Why this exists. The distributed cell choice keeps tens of thousands of columns of a daily global
field, which is a small fraction of the grid. The general path -- xarray over dask, then a fancy
index into each time slab -- decompresses every stored block of the file several times and the
whole globe each time:

* the loader's dask chunks (``CLIMCLUSTERPY_CHUNK_TIME``, 500 days) cut across the file's own compressed blocks
  (2555 days on the global forcing), and a compressed block can only be unpacked whole, so each
  one was unpacked once per dask chunk that touched it;
* every slab was decompressed for every grid point, ocean included, to keep a few percent of them;
* the threads that were meant to parallelise it all queue on xarray's single HDF5 lock.

Measured on the global daily forcing (precipitation, one stored time block, the 14 533 cells drawn
at 674 regions): 75.0 s through that path, 9.5 s reading only the stored blocks that hold a drawn
cell, with bit-identical values. This module is that second path: it reads each needed stored block
exactly once, decompresses nothing else, and spreads the blocks over separate worker *processes*,
each with its own HDF5 library, so decompression actually runs in parallel.

It applies only where it can be exact: an uncompressed-on-read float variable (no ``scale_factor``
or ``add_offset``), on a ``(time, lat, lon)`` layout in any order, whose time axis has the length
the caller expects, and whose every requested cell is found at exactly its coordinates in the file.
:func:`direct_source` returns ``None`` otherwise and the caller keeps its general path.
"""

from __future__ import annotations

import itertools
import json
import logging
import mmap
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import numpy as np

from .. import _settings

logger = logging.getLogger(__name__)

__all__ = ["CellSource", "direct_source", "file_source", "read_cell_series"]


@dataclass(frozen=True)
class CellSource:
    """Where the requested cells of one variable are stored, in one NetCDF file.

    ``lat_index``/``lon_index`` are file indices, one per requested cell, in the caller's order.
    ``axes`` gives the file axis that holds the series (time, usually), latitude and longitude;
    ``chunks`` is the stored block size along those three, in that order.

    ``raw=True`` reads the stored values as they are -- the file's own number type, packed data
    left packed, fill values left in place -- for copying a file rather than computing with it.
    Otherwise the values come back as float32 with every fill value replaced by NaN, which is
    what xarray's decoding gives for an unpacked float variable.
    """

    path: str
    variable: str
    lat_index: np.ndarray
    lon_index: np.ndarray
    n_time: int
    axes: tuple[int, int, int]
    chunks: tuple[int, int, int]
    fill_values: tuple[float, ...]
    raw: bool = False
    dtype: str = "float32"

    @property
    def n_cells(self) -> int:
        return int(self.lat_index.size)


def _normalised(values, *, longitude: bool) -> np.ndarray:
    """File coordinates as the loader standardises them, so the two can be compared exactly."""
    from ..data.coords import COORD_DTYPE, COORD_PRECISION

    out = np.round(np.asarray(values, dtype=COORD_DTYPE), COORD_PRECISION)
    if longitude:
        out = np.where(out > 180, out - 360, out)
    return out


def _exact_positions(file_values: np.ndarray, wanted: np.ndarray) -> np.ndarray | None:
    """File index of each wanted value, or None unless every one occurs exactly once in the file."""
    order = np.argsort(file_values, kind="stable")
    sorted_vals = file_values[order]
    if np.any(sorted_vals[1:] == sorted_vals[:-1]):
        return None
    pos = np.searchsorted(sorted_vals, wanted)
    pos = np.clip(pos, 0, sorted_vals.size - 1)
    if not np.array_equal(sorted_vals[pos], wanted):
        return None
    return order[pos].astype(np.int64)


def direct_source(da, latitudes, longitudes) -> CellSource | None:
    """Locate the cells ``(latitudes[i], longitudes[i])`` of ``da`` in the file ``da`` was read from.

    ``da`` is a variable as the loader returns it: opened from one NetCDF file, coordinates
    standardised, possibly renamed. Returns ``None`` -- the caller then reads through ``da``
    itself -- whenever reading the file directly could give anything other than exactly what
    ``da`` holds: no recorded source file, packed (scaled) or non-float data, a layout other than
    time plus two spatial axes, a time axis of another length, or a cell that is not at exactly
    its coordinates in the file.
    """
    enc = getattr(da, "encoding", {}) or {}
    path = enc.get("source")
    variable = enc.get("ccp_source_variable", da.name)
    if not path or not variable or not os.path.isfile(path) or "time" not in da.dims:
        return None
    if da.ndim != 3:
        return None
    try:
        source = file_source(path, variable, latitudes, longitudes)
    except (OSError, ValueError, KeyError):
        return None
    if source.n_time != int(da.sizes["time"]):
        return None
    if not _increasing(da["time"].values):
        # The file is read in its own order. A time axis that runs backwards or was reordered
        # after loading would get the file's values under the wrong dates (finding 3.25).
        return None
    return source


def _increasing(values) -> bool:
    """True when the time values strictly increase (or cannot be compared: one step)."""
    values = np.asarray(values)
    if values.size < 2:
        return True
    try:
        return bool(all(b > a for a, b in itertools.pairwise(values)))
    except TypeError:
        return False


def file_source(path, variable, latitudes, longitudes, *, raw: bool = False) -> CellSource:
    """Locate the cells ``(latitudes[i], longitudes[i])`` of ``variable`` in the NetCDF ``path``.

    The variable must have two spatial axes (named as :data:`~climclusterpy.data.coords.LAT_NAMES`
    / ``LON_NAMES`` say) and one more -- the series, usually ``time``. Raises
    :class:`ValueError` when that does not hold, when a cell is not at exactly its coordinates
    in the file, or, unless ``raw``, when the variable is packed or not a float (the decoded
    values could then differ from what xarray returns).
    """
    import netCDF4

    from ..data.coords import LAT_NAMES, LON_NAMES

    with netCDF4.Dataset(path) as nc:
        if variable not in nc.variables:
            raise KeyError(f"{path} has no variable {variable!r}.")
        var = nc.variables[variable]
        attrs = set(var.ncattrs())
        if not raw and (attrs & {"scale_factor", "add_offset"} or var.dtype.kind != "f"):
            raise ValueError(f"{path}:{variable} is packed or not a float variable.")
        dims = list(var.dimensions)
        lat_dim = next((d for d in dims if d in LAT_NAMES), None)
        lon_dim = next((d for d in dims if d in LON_NAMES), None)
        if len(dims) != 3 or lat_dim is None or lon_dim is None:
            raise ValueError(
                f"{path}:{variable} has dimensions {dims}; expected one series axis plus a "
                "latitude and a longitude axis."
            )
        if lat_dim not in nc.variables or lon_dim not in nc.variables:
            raise ValueError(f"{path}: no coordinate values for {lat_dim}/{lon_dim}.")
        (series_dim,) = (d for d in dims if d not in (lat_dim, lon_dim))
        axes = (dims.index(series_dim), dims.index(lat_dim), dims.index(lon_dim))
        n_time = int(var.shape[axes[0]])
        file_lat = _normalised(nc.variables[lat_dim][:], longitude=False)
        file_lon = _normalised(nc.variables[lon_dim][:], longitude=True)
        chunking = var.chunking()
        if chunking == "contiguous" or chunking is None:
            stored = (min(n_time, 365), var.shape[axes[1]], var.shape[axes[2]])
        else:
            stored = tuple(int(chunking[a]) for a in axes)
        fills = tuple(
            float(np.asarray(var.getncattr(a)).ravel()[0])
            for a in ("_FillValue", "missing_value")
            if a in attrs
        )
        dtype = np.dtype(var.dtype).str

    lat_index = _exact_positions(file_lat, _normalised(latitudes, longitude=False))
    lon_index = _exact_positions(file_lon, _normalised(longitudes, longitude=True))
    if lat_index is None or lon_index is None:
        raise ValueError(
            f"{path}: not every requested cell is at exactly its coordinates on this file's grid."
        )
    return CellSource(
        path=str(path),
        variable=str(variable),
        lat_index=lat_index,
        lon_index=lon_index,
        n_time=n_time,
        axes=axes,
        chunks=stored,
        fill_values=tuple(f for f in fills if not np.isnan(f)),
        raw=raw,
        dtype=dtype if raw else "float32",
    )


def _spatial_groups(source: CellSource) -> list[tuple[int, int, int, int, np.ndarray]]:
    """The stored spatial blocks that hold a requested cell, each with the cells it holds."""
    _, clat, clon = source.chunks
    block = (source.lat_index // clat) * (1 << 32) + (source.lon_index // clon)
    groups = []
    for key in np.unique(block):
        cells = np.flatnonzero(block == key)
        la0 = int(source.lat_index[cells[0]] // clat) * clat
        lo0 = int(source.lon_index[cells[0]] // clon) * clon
        groups.append((la0, la0 + clat, lo0, lo0 + clon, cells))
    return groups


def _time_blocks(source: CellSource) -> list[tuple[int, int]]:
    step = source.chunks[0]
    return [(t0, min(t0 + step, source.n_time)) for t0 in range(0, source.n_time, step)]


#: Consecutive short stored time blocks are read together, up to about this many bytes of one
#: spatial block per read (finding 3.3: a file stored one time step per block gave one read,
#: and one worker task, per step). A single stored block is always read whole.
READ_BYTES = 64 * 2**20


def _read_ranges(source: CellSource) -> list[tuple[int, int, int]]:
    """``(t0, t1, n_blocks)``: the stored time blocks merged into reads of ~:data:`READ_BYTES`."""
    step, clat, clon = source.chunks
    block_bytes = max(1, step * clat * clon * np.dtype(source.dtype).itemsize)
    per_read = max(1, READ_BYTES // block_bytes)
    blocks = _time_blocks(source)
    return [
        (
            blocks[i][0],
            blocks[min(i + per_read, len(blocks)) - 1][1],
            min(per_read, len(blocks) - i),
        )
        for i in range(0, len(blocks), per_read)
    ]


def _read_block_range(source: CellSource, groups, ranges, out: np.ndarray) -> int:
    """Fill ``out[t0:t1]`` for each ``(t0, t1, n_blocks)`` read; return the stored blocks read.

    The file is opened once for all the reads. The count is of stored blocks (time blocks x
    spatial blocks), however they were grouped into reads.
    """
    import netCDF4

    t_ax, la_ax, lo_ax = source.axes
    n_reads = 0
    with netCDF4.Dataset(source.path) as nc:
        var = nc.variables[source.variable]
        var.set_auto_maskandscale(False)
        n_lat, n_lon = var.shape[la_ax], var.shape[lo_ax]
        for t0, t1, n_blocks in ranges:
            for la0, la1, lo0, lo1, cells in groups:
                index = [slice(None)] * 3
                index[t_ax] = slice(t0, t1)
                index[la_ax] = slice(la0, min(la1, n_lat))
                index[lo_ax] = slice(lo0, min(lo1, n_lon))
                block = np.transpose(np.asarray(var[tuple(index)]), source.axes)
                n_reads += n_blocks
                stored = block[:, source.lat_index[cells] - la0, source.lon_index[cells] - lo0]
                if source.raw:
                    out[t0:t1, cells] = stored
                    continue
                # Mask on the stored values, before the cast, as xarray's decoding does.
                missing = np.isin(stored, source.fill_values) if source.fill_values else None
                values = stored.astype(np.float32)
                if missing is not None:
                    values[missing] = np.nan
                out[t0:t1, cells] = values
    return n_reads


def _shared_dir() -> str:
    """A memory-backed directory for the worker output buffers where the OS has one."""
    return (
        "/dev/shm"
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)
        else (tempfile.gettempdir())
    )


def _task_payload(name: str, source: CellSource, buffer_path: str, cells_path: str, ranges) -> dict:
    """One worker's share of one variable: where the cells are, and the reads to make.

    The cell indices are written once per variable (``cells_path``, a ``.npy`` file) and only
    named here, so a payload stays small however many cells are read (finding 3.3).
    """
    return {
        "name": name,
        "path": source.path,
        "variable": source.variable,
        "cells": cells_path,
        "n_time": source.n_time,
        "axes": list(source.axes),
        "chunks": list(source.chunks),
        "fill_values": list(source.fill_values),
        "raw": source.raw,
        "dtype": source.dtype,
        "buffer": buffer_path,
        "ranges": [list(r) for r in ranges],
    }


def _run_payload(task: dict) -> int:
    """Worker side: make the reads of one task into the shared output buffer it names."""
    lat_index, lon_index = np.load(task["cells"])
    source = CellSource(
        path=task["path"],
        variable=task["variable"],
        lat_index=lat_index.astype(np.int64),
        lon_index=lon_index.astype(np.int64),
        n_time=int(task["n_time"]),
        axes=tuple(task["axes"]),
        chunks=tuple(task["chunks"]),
        fill_values=tuple(task["fill_values"]),
        raw=bool(task["raw"]),
        dtype=task["dtype"],
    )
    out = np.memmap(
        task["buffer"], dtype=source.dtype, mode="r+", shape=(source.n_time, source.n_cells)
    )
    n = _read_block_range(source, _spatial_groups(source), [tuple(r) for r in task["ranges"]], out)
    out.flush()
    del out
    return n


def read_cell_series(
    sources: dict[str, CellSource], n_jobs: int = -1
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """The ``(n_time, n_cells)`` series of every source, and the stored-block reads made.

    float32 with NaN for missing values, or the stored values unchanged for a ``raw`` source.

    Each stored block holding a requested cell is read and decompressed exactly once; short
    consecutive time blocks are read together (:data:`READ_BYTES`). With ``n_jobs`` other than
    1 the reads are spread over that many worker processes -- fresh interpreters started with
    ``python -m``, so nothing about the calling script is re-run and no open HDF5 state is
    shared -- which write into one memory-backed buffer per variable. Each worker gets a
    contiguous run of reads, one task per variable it reads, opens each file once and finds
    the cell indices in a file written once per variable. ``n_jobs=1`` reads everything in
    this process.

    Memory: the result holds ``n_time x n_cells`` values per variable, all variables at once
    (4 bytes each for float32); with worker processes these live in memory-backed files
    (``/dev/shm`` where it exists) that the returned arrays map.
    """
    if not sources:
        return {}, {}
    n_workers = _settings.resolve_n_jobs(n_jobs)
    reads_by_var = {name: _read_ranges(src) for name, src in sources.items()}
    tasks = [(name, r) for name, ranges in reads_by_var.items() for r in ranges]
    n_workers = max(1, min(n_workers, len(tasks)))

    if n_workers == 1:
        out, reads = {}, {}
        for name, src in sources.items():
            out[name] = np.empty((src.n_time, src.n_cells), dtype=src.dtype)
            reads[name] = _read_block_range(
                src, _spatial_groups(src), reads_by_var[name], out[name]
            )
        return out, reads

    tmp = tempfile.mkdtemp(prefix="climclusterpy_cells_", dir=_shared_dir())
    buffers: dict[str, str] = {}
    cell_files: dict[str, str] = {}
    try:
        for name, src in sources.items():
            buffers[name] = os.path.join(tmp, f"{len(buffers)}.f32")
            with open(buffers[name], "wb") as fh:
                fh.truncate(src.n_time * src.n_cells * np.dtype(src.dtype).itemsize)
            cell_files[name] = os.path.join(tmp, f"{len(cell_files)}.cells.npy")
            np.save(cell_files[name], np.stack([src.lat_index, src.lon_index]).astype(np.int64))

        # A contiguous run of reads per worker (balanced by the number of time steps), then one
        # task per variable within it: each worker opens a file once, however many reads.
        steps = np.cumsum([t1 - t0 for _, (t0, t1, _n) in tasks])
        share = np.minimum(
            (steps - 1) * n_workers // int(steps[-1]), n_workers - 1
        )  # worker of each read
        per_worker: list[list[dict]] = [[] for _ in range(n_workers)]
        for w in range(n_workers):
            mine = [tasks[i] for i in np.flatnonzero(share == w)]
            for name in dict.fromkeys(n for n, _ in mine):
                ranges = [r for n, r in mine if n == name]
                per_worker[w].append(
                    _task_payload(name, sources[name], buffers[name], cell_files[name], ranges)
                )
        per_worker = [payload for payload in per_worker if payload]

        procs = []
        for w, payload in enumerate(per_worker):
            spec = os.path.join(tmp, f"worker{w}.json")
            with open(spec, "w") as fh:
                json.dump(payload, fh)
            procs.append(
                (
                    payload,
                    subprocess.Popen(
                        [sys.executable, "-m", "climclusterpy.io.cellread", spec],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    ),
                )
            )
        reads = dict.fromkeys(sources, 0)
        failures = []
        for payload, proc in procs:
            stdout, stderr = proc.communicate()
            if proc.returncode != 0:
                failures.append(stderr.strip().splitlines()[-5:])
                continue
            for task, count in zip(payload, json.loads(stdout), strict=True):
                reads[task["name"]] += int(count)
        if failures:
            raise RuntimeError(
                "Reading the drawn cells' series from the input files failed in "
                f"{len(failures)} worker process(es). Last lines of the first: "
                + " | ".join(failures[0])
            )

        out = {}
        for name, src in sources.items():
            if sys.platform == "win32":
                # Windows cannot delete a file that is still mapped, so every run left its
                # buffers in %TEMP% (finding 3.31): read it into memory instead.
                values = np.fromfile(buffers[name], dtype=src.dtype)
            else:
                with open(buffers[name], "rb") as fh:
                    values = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_COPY)
                # The file can go now: the mapping keeps its pages while the array lives.
            out[name] = np.frombuffer(values, dtype=src.dtype).reshape(src.n_time, src.n_cells)
        return out, reads
    finally:
        for path in [*buffers.values(), *(os.path.join(tmp, f) for f in os.listdir(tmp))]:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning("Could not remove the temporary buffer %s: %s", path, e)
        try:
            os.rmdir(tmp)
        except OSError:
            pass


def _main(argv: list[str]) -> int:  # pragma: no cover - exercised through subprocesses
    with open(argv[0]) as fh:
        payload = json.load(fh)
    counts = [_run_payload(task) for task in payload]
    sys.stdout.write(json.dumps(counts))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main(sys.argv[1:]))
