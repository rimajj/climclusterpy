"""Peak memory and time of clustering under a learned per-cell metric (finding 3.1).

Builds an untrained low-rank metric network (the distance computation does not depend on
training), computes the per-cell distance matrix of ``N`` random cells, clusters it and picks
the medoids, the way ``create_clusters(locally_weighted=True)`` does. Prints the peak resident
memory, the wall time and checksums of the labels and medoids, so two versions of the package
can be compared on the same machine::

    PYTHONPATH=<version>/src python benchmarks/peak_memory_learned_distances.py 20000

Run it as a batch job on a compute node.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("n_cells", type=int)
    ap.add_argument("--features", type=int, default=25)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--clusters", type=int, default=500)
    args = ap.parse_args()

    import numpy as np
    import torch

    import climclusterpy
    from climclusterpy.api import _metric
    from climclusterpy.clustering.lmnn.local import LocalMahalanobisMLP
    from climclusterpy.clustering.lmnn.saved import from_model
    from climclusterpy.clustering.medoid import select_medoids

    torch.manual_seed(0)
    model = LocalMahalanobisMLP(args.features, r=args.rank)
    metric = from_model(model)
    X = np.random.default_rng(0).normal(size=(args.n_cells, args.features)).astype(np.float32)

    start = time.time()
    # Versions up to 0.7.0 return the square matrix for any true value of keep_distances;
    # later ones the condensed form for "condensed". Both are what create_clusters kept.
    labels, _Z, D = _metric._cluster_with_learned_metric(
        X, args.clusters, metric, linkage_method="complete", keep_distances="condensed"
    )
    form = type(D).__name__
    medoids = select_medoids(D, labels)
    wall = time.time() - start
    report = {
        "module": climclusterpy.__file__,
        "n_cells": args.n_cells,
        "kept_form": form,
        "labels_sha256": hashlib.sha256(np.asarray(labels).tobytes()).hexdigest()[:16],
        "medoids_sha256": hashlib.sha256(json.dumps(sorted(medoids.items())).encode()).hexdigest()[
            :16
        ],
        "wall_seconds": round(wall, 1),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
    }
    print("LEARNED_DISTANCE_REPORT " + json.dumps(report))


if __name__ == "__main__":
    main()
