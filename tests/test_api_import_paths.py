"""``climclusterpy.api`` was one module up to 0.7.0 and is a package of smaller modules since.

Every name that could be imported from it before must still import from the same path, and
the public names must be the same objects as at the package top level.
"""

from __future__ import annotations

import importlib

import pytest

import climclusterpy
import climclusterpy.api as api

#: Every top-level name of ``climclusterpy/api.py`` in 0.7.0 (public and private), except the
#: standard-library helpers it imported (``dataclass``, ``field``).
NAMES_0_7 = [
    "ClusterResult",
    "CreateClustersResult",
    "LearnedMetric",
    "ORIGINAL_GRID_FILE",
    "RUN_RECORD",
    "ReconstructResult",
    "SupervisionResult",
    "_ARGUMENTS_ONLY",
    "_ArgumentsChecked",
    "_CELLS_PER_SUPERVISION_CLASS",
    "_CUT_COLUMN",
    "_DEFAULT_CLIMATE_VARIABLES",
    "_DEFAULT_MIN_GRID_SPACING",
    "_DEFAULT_SUPERVISION_TRAITS",
    "_DROP",
    "_KNOWN_CLIMATE_VARIABLES",
    "_LINKAGE_METHODS",
    "_MAX_SUPERVISION_CLASSES",
    "_METADATA_COLUMNS",
    "_MIN_SUPERVISION_CLASSES",
    "_PLACEMENTS",
    "_REGION_SUPERVISION",
    "_SAMPLED_CELL_CHOICES",
    "_SOIL_FIELDS",
    "_aligned_supervision_labels",
    "_apply_leap_days",
    "_candidate_members",
    "_carry_quantity_attrs",
    "_centroid_cells",
    "_check_arguments_only",
    "_check_before_run",
    "_check_create_clusters_arguments",
    "_check_lmnn_kwargs",
    "_check_lmnn_mode",
    "_check_metric_feature_options",
    "_check_static_placement",
    "_choose_partition_column",
    "_cluster_matrix_learned",
    "_cluster_with_learned_metric",
    "_clusters_for_fraction",
    "_default_supervision_granularity",
    "_extra_static_fields",
    "_extract_cluster_timeseries",
    "_extract_feature_matrix",
    "_feature_space_medoids",
    "_feature_table_for_result",
    "_finalize_reduced_grid",
    "_generic_feature_defaults",
    "_given_supervision",
    "_grid_anchor_field",
    "_input_spec",
    "_is_given_labels",
    "_json_safe",
    "_limits_threads",
    "_load_extraction_inputs",
    "_load_input",
    "_log_input_summary",
    "_metric_summary",
    "_only_fields",
    "_produced_clusters",
    "_read_labels_csv",
    "_reconstruct_file",
    "_refuse_without_effect",
    "_region_labels",
    "_require_complete_series",
    "_require_convertible_calendar",
    "_require_feature_options",
    "_require_fraction",
    "_require_installed",
    "_require_koppen_rules",
    "_require_linkage",
    "_require_n_clusters",
    "_require_n_jobs",
    "_require_seed",
    "_require_spei_inputs",
    "_resolve_candidate_cells",
    "_resolve_cell_budget",
    "_resolve_cell_selection",
    "_resolve_climate_variables",
    "_resolve_placement",
    "_resolve_supervision",
    "_resolve_write_fields",
    "_same_value",
    "_save_run_record",
    "_save_trained_metric",
    "_selected_cells_table",
    "_short_repr",
    "_slot_sources",
    "_source_spacing",
    "_stamp_cell_selection",
    "_static_names",
    "_supervision_for_lmnn",
    "_supervision_labels",
    "_whole_number_labels",
    "_with_anchor_field",
    "_write_cluster_labels_csv",
    "_write_static_fields",
    "build_reduced_grid",
    "check_inputs",
    "cluster_matrix",
    "compute_supervision",
    "create_clusters",
    "create_regions",
    "draw_cells",
    "load_clusters",
    "load_metric",
    "logger",
    "reconstruct_original_grid",
    "subset_inputs",
]

#: ``__all__`` of ``climclusterpy.api`` in 0.7.0.
ALL_0_7 = [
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


def test_all_is_unchanged():
    assert sorted(api.__all__) == sorted(ALL_0_7)


@pytest.mark.parametrize("name", ALL_0_7)
def test_public_name_imports_from_the_old_path(name):
    namespace = {}
    exec(f"from climclusterpy.api import {name}", namespace)
    assert namespace[name] is getattr(climclusterpy, name)


@pytest.mark.parametrize("name", NAMES_0_7)
def test_every_name_of_the_old_module_still_imports(name):
    namespace = {}
    exec(f"from climclusterpy.api import {name}", namespace)
    assert namespace[name] is getattr(api, name)


def test_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError, match="no attribute"):
        api.not_a_name  # noqa: B018
    with pytest.raises(ImportError):
        exec("from climclusterpy.api import not_a_name", {})


@pytest.mark.parametrize(
    "module",
    [
        "climclusterpy",
        "climclusterpy.api",
        "climclusterpy.clustering",
        "climclusterpy.data",
        "climclusterpy.features",
        "climclusterpy.grid",
        "climclusterpy.io",
        "climclusterpy.preprocessing",
        "climclusterpy.supervision",
        "climclusterpy.timeseries",
    ],
)
def test_every_name_in_all_imports(module):
    mod = importlib.import_module(module)
    for name in mod.__all__:
        namespace = {}
        exec(f"from {module} import {name}", namespace)
        assert namespace[name] is getattr(mod, name)
