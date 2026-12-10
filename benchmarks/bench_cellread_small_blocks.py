r"""Time and memory of the direct file read on a file stored one time step per block (finding 3.3).

Files written with an unlimited time dimension are often stored one time step per compressed
block. The direct read made one worker task per stored block, each carrying the index lists of
all requested cells. This writes such a file once (global half-degree grid by default) and
times :func:`climclusterpy.io.cellread.read_cell_series` on a random set of cells, so two
versions of the package can be compared on the same machine::

    PYTHONPATH=<version>/src python benchmarks/bench_cellread_small_blocks.py \
        --file /tmp/one_step.nc --cells 15000 --jobs 16

Prints the wall time, the peak resident memory of this process and of the worker processes,
and a checksum of the values read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time


def write_file(path: str, n_time: int, n_lat: int, n_lon: int) -> None:
    import netCDF4
    import numpy as np

    lat = 89.75 - 0.5 * np.arange(n_lat)
    lon = -179.75 + 0.5 * np.arange(n_lon)
    base = (
        15 + 20 * np.cos(np.deg2rad(lat))[:, None] + 2 * np.sin(np.deg2rad(lon))[None, :]
    ).astype("float32")
    rng = np.random.default_rng(0)
    with netCDF4.Dataset(path + ".part", "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("lat", n_lat)
        nc.createDimension("lon", n_lon)
        nc.createVariable("time", "f8", ("time",))[:] = np.arange(n_time)
        nc.variables["time"].units = "days since 2000-01-01"
        nc.createVariable("lat", "f8", ("lat",))[:] = lat
        nc.createVariable("lon", "f8", ("lon",))[:] = lon
        var = nc.createVariable(
            "tas",
            "f4",
            ("time", "lat", "lon"),
            zlib=True,
            complevel=1,
            chunksizes=(1, n_lat, n_lon),
        )
        for t in range(n_time):
            season = 8 * np.sin(2 * np.pi * t / 365.0)
            noise = np.round(rng.normal(0, 1, (n_lat, n_lon)), 1).astype("float32")
            var[t] = base + season + noise
    os.replace(path + ".part", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", required=True)
    ap.add_argument("--n-time", type=int, default=3650)
    ap.add_argument("--n-lat", type=int, default=360)
    ap.add_argument("--n-lon", type=int, default=720)
    ap.add_argument("--cells", type=int, default=15000)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    import numpy as np

    import climclusterpy
    from climclusterpy.io.cellread import file_source, read_cell_series

    if not os.path.exists(args.file):
        start = time.time()
        write_file(args.file, args.n_time, args.n_lat, args.n_lon)
        print(f"wrote {args.file} in {time.time() - start:.0f} s")
    rng = np.random.default_rng(1)
    flat = rng.choice(args.n_lat * args.n_lon, size=args.cells, replace=False)
    lat = 89.75 - 0.5 * (flat // args.n_lon)
    lon = -179.75 + 0.5 * (flat % args.n_lon)
    source = file_source(args.file, "tas", lat, lon)

    start = time.time()
    out, reads = read_cell_series({"tas": source}, n_jobs=args.jobs)
    wall = time.time() - start
    values = np.ascontiguousarray(out["tas"])
    report = {
        "module": climclusterpy.__file__,
        "n_time": source.n_time,
        "stored_block": list(source.chunks),
        "cells": args.cells,
        "jobs": args.jobs,
        "stored_blocks_read": int(reads["tas"]),
        "values_sha256": hashlib.sha256(values.tobytes()).hexdigest()[:16],
        "wall_seconds": round(wall, 1),
        "peak_rss_gb_self": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
        "peak_rss_gb_children": round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2, 2
        ),
    }
    print("CELLREAD_REPORT " + json.dumps(report))


if __name__ == "__main__":
    main()
