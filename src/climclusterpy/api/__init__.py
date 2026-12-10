"""The public API — the whole package in two function calls.

**Tier 1 — the headline functions.** Between them they cover the reason this
package exists: shrink a grid, run your vegetation model on the small one, get the
full grid back.

* :func:`create_clusters` — climate (and optionally soil + model-output) input in,
  model-ready cluster NetCDF plus the mapping CSVs out. One call does feature
  construction, supervision, metric learning, clustering, selected-cell
  selection, and NetCDF writing.
* :func:`reconstruct_original_grid` — model output from the reduced grid in, a
  full-resolution field out, every original cell carrying its cluster's value.

**Tier 2 — building blocks**, for when you want to drive the steps yourself:

* :func:`cluster_matrix` — cluster a feature matrix you built yourself, Euclidean
  or LMNN.
* :func:`compute_supervision` — just the LMNN label signal (Köppen–Geiger,
  ecoregions, or model-output traits).

Everything here is importable from ``climclusterpy`` itself; import it from there.

Up to 0.7.0 this was one module, ``api.py``. It is now a package with one module per step
(``_create``, ``_regions``, ``_reconstruct``, ``_supervision``, ``_metric``, ``_inputs``,
``_reduced_grid``, ``_run_record``, ``_results``, ``_validate``, ``_common``); those modules
are internal. Every name that ``climclusterpy.api`` offered before, private helpers
included, still imports from ``climclusterpy.api``.

Heavy/optional dependencies (``torch`` for LMNN, ``geopandas``
for ecoregions, ``pyet`` for SPEI) are imported **inside** the functions that use
them, so ``import climclusterpy`` stays lightweight and the extras are only
required when actually used.

Examples
--------
Reduce a grid to 2000 clusters using a metric learned from model-output traits,
then project a simulation result back onto the full grid::

    from climclusterpy import create_clusters, reconstruct_original_grid

    clusters = create_clusters(
        "/data/climate_input",
        n_clusters=2000,
        locally_weighted=True,
        supervision_data="/data/model_output/trait_grids",
        supervision=["vegc", "height"],
        output_dir="./clusters_2000",
    )
    # ... run the vegetation model on clusters.netcdf_files ...
    full = reconstruct_original_grid("vegc_2000_clusters.nc", clusters=clusters)

Or, with no supervision data and no training, plain Euclidean clustering:

>>> import numpy as np
>>> from climclusterpy import cluster_matrix
>>> X = np.random.default_rng(0).normal(size=(120, 8))
>>> cluster_matrix(X, n_clusters=5).labels.shape
(120,)
"""

from ..clustering.lmnn.saved import LearnedMetric, load_metric
from ..grid import build_reduced_grid
from ..io.subset import subset_inputs
from ._create import create_clusters
from ._inputs import check_inputs
from ._metric import cluster_matrix
from ._reconstruct import draw_cells, reconstruct_original_grid
from ._regions import create_regions
from ._results import ClusterResult, CreateClustersResult, ReconstructResult, SupervisionResult
from ._run_record import load_clusters
from ._supervision import compute_supervision

__all__ = [
    "ClusterResult",
    "CreateClustersResult",
    "LearnedMetric",
    "ReconstructResult",
    "SupervisionResult",
    "build_reduced_grid",
    "check_inputs",
    "cluster_matrix",
    "compute_supervision",
    "create_clusters",
    "create_regions",
    "draw_cells",
    "load_clusters",
    "load_metric",
    "reconstruct_original_grid",
    "subset_inputs",
]


#: The modules the former single ``api.py`` was split into (0.8.0).
_SUBMODULES = (
    "_common",
    "_results",
    "_validate",
    "_supervision",
    "_metric",
    "_inputs",
    "_reduced_grid",
    "_run_record",
    "_create",
    "_regions",
    "_reconstruct",
)


def __getattr__(name: str):
    """The private helpers of the former ``api.py`` stay importable from here.

    ``from climclusterpy.api import <name>`` worked for every name of the single module; code
    outside the package (research scripts, older tests) may rely on that for a private helper.
    """
    import importlib

    for sub in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{sub}")
        if name in vars(module):
            return vars(module)[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
