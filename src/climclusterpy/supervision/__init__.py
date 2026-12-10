"""Class labels that teach the metric which cells belong together.

Locally-weighted (LMNN) clustering learns a distance metric from *supervision*:
a per-cell class label saying "these cells are ecologically alike". This
subpackage holds the three sources of such labels, all producing the same
``cell_id, latitude, longitude, cluster_label`` table so they are
interchangeable:

* :mod:`~climclusterpy.supervision.koppen_geiger` — Köppen–Geiger climate zones
  derived from the climate input itself (no extra data needed).
* :mod:`~climclusterpy.supervision.ecoregions` — Ecoregions2017 (or any polygon
  shapefile) joined onto the grid. Needs the ``[ecoregions]`` extra.
* :mod:`~climclusterpy.supervision.traits` — clusters of vegetation-model output
  traits (SLA, wood density, height, biomass, dominant type), i.e. supervision
  from the very quantity the reduced grid must reproduce.

All three modules are import-light: the geo stack behind ``[ecoregions]`` is loaded
inside the functions that need it, so importing this subpackage never requires an
optional extra.
"""

from .ecoregions import (
    DEFAULT_MERGE_MAX_KM,
    assign_cells_to_ecoregions,
    compute_ecoregion_centers,
    load_ecoregions_shapefile,
    merge_small_ecoregions,
    perform_ecoregion_assignment,
)
from .koppen_geiger import (
    KG_LABELS,
    LABEL_TO_CODE,
    assign_cells_to_koppen_geiger,
    classify_koppen_from_features,
    get_koppen_geiger_label,
    perform_koppen_geiger_assignment,
)
from .traits import (
    build_trait_feature_matrix,
    build_trait_feature_table,
    perform_trait_assignment,
)

__all__ = [
    "DEFAULT_MERGE_MAX_KM",
    "KG_LABELS",
    "LABEL_TO_CODE",
    "assign_cells_to_ecoregions",
    "assign_cells_to_koppen_geiger",
    "build_trait_feature_matrix",
    "build_trait_feature_table",
    "classify_koppen_from_features",
    "compute_ecoregion_centers",
    "get_koppen_geiger_label",
    "load_ecoregions_shapefile",
    "merge_small_ecoregions",
    "perform_ecoregion_assignment",
    "perform_koppen_geiger_assignment",
    "perform_trait_assignment",
]
