"""climclusterpy — run a vegetation model on a reduced grid, then get the full one back.

Cluster a gridded input -- climate fields plus any static fields such as soil -- into ``K``
ecologically coherent groups, run your land surface / vegetation model (or any per-cell
model) on the resulting *K*-cell grid instead of the full one, and reconstruct the original
resolution from the per-cluster output.

Two calls cover it::

    from climclusterpy import create_clusters, reconstruct_original_grid

    clusters = create_clusters(
        climate={"temperature": "/data/tas.nc", "precipitation": "/data/pr.nc"},
        static={"soil": ("/data/soil.nc", "categorical")},
        n_clusters=2000,
    )
    # ... run the model on clusters.netcdf_files ...
    full = reconstruct_original_grid("vegc_output.nc", clusters=clusters)

Pass ``locally_weighted=True`` to learn an LMNN distance metric from supervision
(Köppen–Geiger by default, or your model's own output traits) instead of clustering
under plain Euclidean distance.

The building blocks underneath live in concept packages, each listing its public
names in ``__all__``: ``climclusterpy.data``, ``.features``, ``.supervision``,
``.clustering``, ``.clustering.lmnn``, ``.grid``, ``.timeseries``, ``.io``,
``.preprocessing`` and ``.viz``.

Importing this package pulls in only lightweight dependencies; heavy/optional ones
are imported inside the functions that need them, so ``import climclusterpy`` works
on a minimal install.
"""

# Single source of truth for the version. pyproject.toml reads this literal via
# [tool.setuptools.dynamic] version = {attr = "climclusterpy.__version__"}.
__version__ = "0.8.0"

__all__ = [
    "ArtificialGrid",
    # a model-agnostic input: any named climate/static fields, any land mask
    "ClimateField",
    "ClusterResult",
    "CreateClustersResult",
    "DataRegistry",
    "GenericInputs",
    "LearnedMetric",
    "OriginalGrid",
    "ReconstructResult",
    "StaticField",
    "SupervisionResult",
    "__version__",
    # the guard that makes handing a grid to cdf2clm/cdf2soil safe: they read each axis's
    # step from its endpoints only, so an uneven axis is silently wrong
    "assert_uniform_axes",
    # the reduced grid with every cell where its own climate came from
    "build_reduced_grid",
    # the pre-flight check of an input, before a long run
    "check_inputs",
    # building blocks: a feature matrix you built, and the supervision labels alone
    "cluster_matrix",
    "compute_supervision",
    # the input half of the reduced-grid round trip: the NetCDFs build_reduced_grid writes,
    # turned into the .clm binaries a model run actually reads
    "convert_netcdf_to_clm",
    # the two headline functions
    "create_clusters",
    # an EXISTING categorical map used directly as the partition -- no distance learned and
    # no clustering performed
    "create_regions",
    # the draw of the random/distributed cell choices alone, with no grid built
    "draw_cells",
    # reload a create_clusters result in a later session (the model run takes days)
    "load_clusters",
    # a learned distance trained earlier, loaded to be applied again without training
    "load_metric",
    "reconstruct_original_grid",
    # a stand-in for the model run between the two headline functions, for the tutorials
    "run_toy_model",
    # how much the package reports while it works ("info", "warning", "quiet", ...)
    "set_verbosity",
    # any other model input cut to the reduced grid's cells, in its own format and type
    "subset_inputs",
    # a small invented climate and soil input, so the tutorials run after installation
    "write_example_inputs",
    # invented output of an earlier full-grid model run, for the supervision tutorials
    "write_example_model_output",
]

# Progress messages go through one logger, shown by default; set_verbosity() quietens it.
from ._log import set_verbosity

# The light, eagerly imported part of the surface: grid descriptions, input specs, CLM output.
from .data import ArtificialGrid, DataRegistry, OriginalGrid
from .data.generic_input import ClimateField, GenericInputs, StaticField
from .examples import run_toy_model, write_example_inputs, write_example_model_output
from .io import assert_uniform_axes, convert_netcdf_to_clm

# The functions and result types of climclusterpy.api, forwarded lazily (PEP 562). Importing
# api is itself light (its heavy dependencies are imported inside the functions), so this only
# defers that one module import until first use.
_LAZY_API_ATTRS = {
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
    "ClusterResult",
    "CreateClustersResult",
    "LearnedMetric",
    "ReconstructResult",
    "SupervisionResult",
}


def __getattr__(name):
    if name in _LAZY_API_ATTRS:
        import importlib

        api = importlib.import_module(f"{__name__}.api")
        attr = getattr(api, name)
        globals()[name] = attr
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _LAZY_API_ATTRS)
