"""Giving each cluster the timeseries the vegetation model will actually run on.

Once cells are grouped, every cluster needs one input timeseries. Three strategies,
trading statistical smoothness against physical realism:

* :mod:`~climclusterpy.timeseries.mean` — average all member cells. Smooths noise,
  but produces a series no real cell exhibits.
* :mod:`~climclusterpy.timeseries.representative` — pick one real member (nearest to
  the centroid, the LMNN medoid, or by full timeseries distance). Keeps the input
  physically consistent, which matters for non-linear model responses.
* :mod:`~climclusterpy.timeseries.distributed` — keep *several* cells per cluster,
  preserving within-cluster spread at the cost of a larger reduced grid.

:mod:`~climclusterpy.timeseries.sampling` provides the reproducible per-cluster
subsampling the first two use on very large clusters.
"""

from .distributed import extract_distributed_cells
from .mean import build_cluster_mean_timeseries, compute_mean_timeseries, find_center_cell
from .representative import (
    extract_representative_cells,
    get_most_common_soil,
    load_and_clean_cluster_labels,
    select_representative_by_features,
)
from .sampling import sample_cluster_indices

__all__ = [
    "build_cluster_mean_timeseries",
    "compute_mean_timeseries",
    "extract_distributed_cells",
    "extract_representative_cells",
    "find_center_cell",
    "get_most_common_soil",
    "load_and_clean_cluster_labels",
    "sample_cluster_indices",
    "select_representative_by_features",
]
