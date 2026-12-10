r"""Regression benchmark: the distributed cell choice's read of one daily input field.

Times the same cells of the same file read two ways and checks they agree bit for bit:

* ``general`` -- the path every lazily opened field took before the direct read: the loader's
  dask chunks, a fancy index into each time slab (``CLIMCLUSTERPY_DISTRIBUTED_TIME_CHUNK``, default 2000);
* ``direct`` -- :mod:`climclusterpy.io.cellread`, which reads each stored block holding a drawn cell
  once and nothing else.

Both are timed on the first ``--blocks`` stored time blocks (default 1, the unit the 2026-10-07
measurement used), and the direct read additionally on the whole field with ``--jobs`` worker
processes. Run it on a compute node with enough cores, e.g.::

    python benchmarks/bench_distributed_read.py \\
        --field precipitation.nc --labels cluster_labels.csv \\
        --column cluster_k674 --cells-per-cluster 25 --jobs 16

Reference, global daily forcing at 674 regions x 25 cells (14 533 unique cells), one stored block
of precipitation: 75.0 s through the general path, 9.5 s reading only the needed blocks.
A ``general / direct`` ratio well below that means the speed has regressed.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--field", required=True, help="one daily input NetCDF (time, lat, lon)")
    ap.add_argument(
        "--labels", required=True, help="CSV with cell_id, latitude, longitude, <column>"
    )
    ap.add_argument("--column", default="cluster_label", help="the region column in --labels")
    ap.add_argument("--cells-per-cluster", type=int, default=25)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blocks", type=int, default=1, help="stored time blocks to time both ways")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--skip-full", action="store_true", help="do not time the whole field")
    args = ap.parse_args()

    from climclusterpy import _settings
    from climclusterpy.data.loader import _open_dataset
    from climclusterpy.io.cellread import direct_source, read_cell_series
    from climclusterpy.timeseries.distributed import draw_distributed_cells

    ds = _open_dataset(args.field)
    name = next(v for v in ds.data_vars if "time" in ds[v].dims)
    da = ds[name].transpose("time", "latitude", "longitude")

    labels = pd.read_csv(args.labels, usecols=["cell_id", "latitude", "longitude", args.column])
    labels = labels.rename(columns={args.column: "cluster_label"})
    drawn = draw_distributed_cells(
        sorted(labels.cluster_label.unique()), labels, args.cells_per_cluster, args.seed
    )
    lat = da["latitude"].values
    lon = da["longitude"].values
    li = np.array([np.argmin(np.abs(lat - v)) for v in drawn.latitude])
    lo = np.array([np.argmin(np.abs(lon - v)) for v in drawn.longitude])
    packed = np.unique(li.astype(np.int64) * lon.size + lo)
    ui, uo = packed // lon.size, packed % lon.size

    source = direct_source(da, lat[ui], lon[uo])
    if source is None:
        raise SystemExit(f"{args.field}: the direct read does not apply to this file")
    n_t = min(source.n_time, args.blocks * source.chunks[0])
    report = {
        "field": args.field,
        "variable": name,
        "slots": len(drawn),
        "unique_cells": int(packed.size),
        "stored_chunks_time_lat_lon": list(source.chunks),
        "days_timed": n_t,
    }
    print(json.dumps(report), flush=True)

    t = time.perf_counter()
    slab = _settings.distributed_time_chunk()
    general = np.concatenate(
        [
            da.isel(time=slice(t0, min(t0 + slab, n_t))).values[:, ui, uo].astype(np.float32)
            for t0 in range(0, n_t, slab)
        ]
    )
    report["general_s"] = round(time.perf_counter() - t, 2)
    print(f"general: {report['general_s']} s", flush=True)

    part = dataclasses.replace(source, n_time=n_t)
    t = time.perf_counter()
    got, reads = read_cell_series({name: part}, n_jobs=1)
    report["direct_s"] = round(time.perf_counter() - t, 2)
    report["direct_block_reads"] = reads[name]
    report["identical"] = bool(np.array_equal(general, got[name], equal_nan=True))
    report["speedup"] = round(report["general_s"] / max(report["direct_s"], 1e-9), 1)
    print(f"direct:  {report['direct_s']} s ({reads[name]} stored blocks)", flush=True)

    if not args.skip_full:
        t = time.perf_counter()
        full, reads = read_cell_series({name: source}, n_jobs=args.jobs)
        report["direct_full_field_s"] = round(time.perf_counter() - t, 2)
        report["direct_full_field_jobs"] = args.jobs
        report["full_field_first_block_identical"] = bool(
            np.array_equal(full[name][:n_t], got[name], equal_nan=True)
        )
    print(json.dumps(report, indent=1), flush=True)
    if not report["identical"]:
        raise SystemExit("the direct read DISAGREES with the general path")


if __name__ == "__main__":
    main()
