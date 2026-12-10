"""Measure peak memory and run time of ``create_clusters`` on a real input.

Usage::

    python benchmarks/peak_memory_create_clusters.py OUTPUT_DIR N_CLUSTERS N_JOBS \
        --static soil=/path/soil.nc:categorical \
        temperature=/path/tas.nc precipitation=/path/pr.nc

The climate fields are given as ``name=path``; the first static field is also the land mask.
Prints the cluster labels' checksum (to compare two versions of the package), the sizes
of the clusters, the wall time and the peak resident memory of this process and of its worker processes. Run it as
a batch job on a compute node.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output_dir")
    parser.add_argument("n_clusters", type=int)
    parser.add_argument("n_jobs", type=int)
    parser.add_argument("climate", nargs="+", help="name=path")
    parser.add_argument("--static", action="append", default=[], help="name=path:kind")
    parser.add_argument("--cell-selection", default=None)
    parser.add_argument("--linkage", default="complete")
    args = parser.parse_args()

    import numpy as np

    import climclusterpy
    from climclusterpy import create_clusters

    climate = dict(item.split("=", 1) for item in args.climate)
    static = {}
    for item in args.static:
        name, rest = item.split("=", 1)
        path, kind = rest.rsplit(":", 1)
        static[name] = (path, kind)
    land_mask = next(iter(static.values()))[0] if static else None

    start = time.time()
    result = create_clusters(
        climate=climate,
        static=static or None,
        land_mask=land_mask,
        n_clusters=args.n_clusters,
        output_dir=args.output_dir,
        n_jobs=args.n_jobs,
        cell_selection=args.cell_selection,
        linkage_method=args.linkage,
    )
    wall = time.time() - start

    labels = result.labels.sort_values("cell_id")["cluster_label"].to_numpy()
    sizes = np.unique(labels, return_counts=True)[1]
    files = {}
    for name, path in sorted(result.netcdf_files.items()):
        if name.startswith("__") or not str(path).endswith(".nc"):
            continue
        import xarray as xr

        with xr.open_dataset(path, decode_times=False) as ds:
            digest = hashlib.sha256()
            for var in sorted(ds.variables):
                digest.update(np.ascontiguousarray(ds[var].values).tobytes())
            files[name] = digest.hexdigest()[:16]
    report = {
        "version": climclusterpy.__version__,
        "module": climclusterpy.__file__,
        "n_cells": int(labels.size),
        "n_clusters": int(result.n_clusters),
        "linkage": args.linkage,
        "cluster_sizes": {
            "single_cell": int((sizes == 1).sum()),
            "at_most_3_cells": int((sizes <= 3).sum()),
            "median": float(np.median(sizes)),
            "largest": int(sizes.max()),
        },
        "labels_sha256": hashlib.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest()[:16],
        "file_sha256": files,
        "wall_seconds": round(wall, 1),
        "peak_rss_gb_self": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
        "peak_rss_gb_children": round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2, 2
        ),
    }
    print("PEAK_MEMORY_REPORT " + json.dumps(report))


if __name__ == "__main__":
    main()
