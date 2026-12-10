"""Grouping grid cells into clusters.

Two ways to measure how alike two cells are:

* :mod:`climclusterpy.clustering.hierarchical` — agglomerative clustering under
  plain Euclidean distance on the standardized feature matrix. No training, no
  optional dependencies.
* :mod:`climclusterpy.clustering.lmnn` — the same agglomerative cut, but on a
  distance *learned* from supervision labels (see
  :mod:`climclusterpy.supervision`), so ecologically meaningful directions in
  feature space count for more. Needs the ``[lmnn]`` extra.
"""

from .hierarchical import (
    compute_dendrogram,
    perform_hierarchical_clustering,
    process_cluster_labels,
    stack_feature_arrays,
)

__all__ = [
    "compute_dendrogram",
    "perform_hierarchical_clustering",
    "process_cluster_labels",
    "stack_feature_arrays",
]
