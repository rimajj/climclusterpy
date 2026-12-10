"""The public surface is ``climclusterpy`` plus its concept packages.

Anything a concept package lists in ``__all__`` is public and importable from that package;
the modules inside it are internal. These tests hold every listed name to that promise, pin
the lists themselves (a name added or dropped is a change to the promise, so it has to be
made here on purpose) and keep the torch-backed metric-learning blocks off the light-core
import path.
"""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

#: The concept packages whose ``__all__`` is public.
CONCEPT_PACKAGES = (
    "climclusterpy.data",
    "climclusterpy.features",
    "climclusterpy.supervision",
    "climclusterpy.clustering",
    "climclusterpy.clustering.lmnn",
    "climclusterpy.grid",
    "climclusterpy.timeseries",
    "climclusterpy.io",
    "climclusterpy.preprocessing",
    "climclusterpy.viz",
)

#: The exact public lists of the top level and of the packages whose list is pinned.
EXPECTED = {
    "climclusterpy": {
        "create_clusters",
        "reconstruct_original_grid",
        "create_regions",
        "load_clusters",
        "check_inputs",
        "compute_supervision",
        "cluster_matrix",
        "draw_cells",
        "subset_inputs",
        "load_metric",
        "build_reduced_grid",
        "convert_netcdf_to_clm",
        "assert_uniform_axes",
        "set_verbosity",
        "run_toy_model",
        "write_example_inputs",
        "write_example_model_output",
        "CreateClustersResult",
        "ClusterResult",
        "SupervisionResult",
        "ReconstructResult",
        "LearnedMetric",
        "GenericInputs",
        "ClimateField",
        "StaticField",
        "DataRegistry",
        "OriginalGrid",
        "ArtificialGrid",
        "__version__",
    },
    "climclusterpy.clustering.lmnn": {
        "train_lmnn",
        "run_lmnn_clustering",
        "LmnnClusteringResult",
        "LDAMetricLearner",
        "compute_feature_importance",
        "transform_features",
        "compute_mahalanobis_distances",
        "compute_distance_matrix_local",
        "compute_local_mahalanobis_distance_matrix",
        "train_local_mahalanobis_lmnn",
    },
    "climclusterpy.grid": {
        "build_reduced_grid",
        "create_native_grid_from_dataset",
        "create_regular_grid_from_dataset",
        "calculate_grid_parameters",
        "NativePlacement",
        "write_distributed_grid",
        "verify_written_grid",
        "validate_reconstruction_grid",
        "reconstruct_output_netcdf",
        "reconstruct_from_distributed",
    },
    "climclusterpy.timeseries": {
        "build_cluster_mean_timeseries",
        "compute_mean_timeseries",
        "find_center_cell",
        "extract_distributed_cells",
        "extract_representative_cells",
        "get_most_common_soil",
        "load_and_clean_cluster_labels",
        "select_representative_by_features",
        "sample_cluster_indices",
    },
    "climclusterpy.io": {
        "assert_uniform_axes",
        "cell_index_in_grid",
        "convert_netcdf_to_clm",
        "enforce_precision",
        "inspect_structure",
        "read_lpjml_grid",
        "read_nc",
        "write_nc",
    },
}

_TORCH_ONLY = {
    "compute_distance_matrix_local",
    "compute_local_mahalanobis_distance_matrix",
    "train_local_mahalanobis_lmnn",
}


@pytest.mark.parametrize("package", CONCEPT_PACKAGES)
def test_every_listed_name_resolves(package):
    module = importlib.import_module(package)
    names = list(getattr(module, "__all__", ()))
    assert names, f"{package} lists no public names"
    if package == "climclusterpy.clustering.lmnn":
        pytest.importorskip("torch")
    missing = [n for n in names if not hasattr(module, n)]
    assert not missing, f"{package}.__all__ names {missing}, which do not resolve"


@pytest.mark.parametrize("package", sorted(EXPECTED))
def test_public_lists_are_exactly_the_promised_ones(package):
    module = importlib.import_module(package)
    listed = list(module.__all__)
    assert len(listed) == len(set(listed)), f"{package}.__all__ repeats a name"
    assert set(listed) == EXPECTED[package]


def test_every_top_level_name_resolves():
    import climclusterpy

    missing = [n for n in climclusterpy.__all__ if not hasattr(climclusterpy, n)]
    assert not missing
    assert set(climclusterpy.__all__) <= set(dir(climclusterpy))


def test_viz_layout_constants_stay_importable_but_unlisted():
    import climclusterpy.viz as viz
    from climclusterpy.viz.style import DPI_PUBLICATION, FONT_SIZE, MARGIN_LEFT

    assert DPI_PUBLICATION and FONT_SIZE and MARGIN_LEFT
    # The colour palettes are the only constants on the public list.
    assert {n for n in viz.__all__ if n.isupper()} == {"OKABE_ITO", "TOL_BRIGHT", "TOL_VIBRANT"}


def test_lmnn_building_blocks_are_the_implementations():
    pytest.importorskip("torch")
    import climclusterpy.clustering.lmnn as lmnn
    from climclusterpy.clustering.lmnn import local, lowrank

    for name in _TORCH_ONLY:
        source = next(m for m in (local, lowrank) if hasattr(m, name))
        assert getattr(lmnn, name) is getattr(source, name), name


def test_importing_lmnn_does_not_import_torch():
    code = (
        "import sys; import climclusterpy.clustering.lmnn as m; "
        "assert 'torch' not in sys.modules, 'torch imported'; "
        f"assert set({sorted(_TORCH_ONLY)!r}) <= set(m.__all__)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
