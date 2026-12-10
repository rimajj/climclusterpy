"""Turning raw grids into the per-cell feature matrix that gets clustered.

Clustering a climate grid on its raw time series would be both intractable and
ecologically meaningless. This subpackage reduces each cell to a compact set of
interpretable features, then trims that set to what carries independent signal:

* :mod:`~climclusterpy.features.climate` — temperature, precipitation and radiation
  summaries, plus the daily→monthly climatology reduction.
* :mod:`~climclusterpy.features.hydro` — PET and SPEI drought indices (needs the
  ``[spei]`` extra).
* :mod:`~climclusterpy.features.soil` — one-hot soil class and soil depth.
* :mod:`~climclusterpy.features.diagnostics` — Köppen and ecophysiological
  diagnostic features, protected from filtering.
* :mod:`~climclusterpy.features.assemble` — join the tables on cell identity.
* :mod:`~climclusterpy.features.filtering` — standardize, de-correlate, PCA-filter.
* :mod:`~climclusterpy.features.trait_ingest` — read vegetation-model trait output
  for supervision.
"""

from __future__ import annotations

from .assemble import combine_features
from .climate import (
    DAYS_PER_MONTH,
    monthly_climatology_from_daily,
    summarize_climate_features,
    to_celsius,
)
from .diagnostics import (
    ECOLOGY_DIAGNOSTIC_FEATURES,
    compute_all_ecology_diagnostic_features,
    compute_kg_diagnostic_features,
)
from .filtering import (
    apply_block_pca,
    apply_block_pca_compression,
    diagnostic_pca_filter,
    fit_block_pca,
    remove_correlated_features,
    standardize_features,
)
from .soil import (
    apply_categorical_encoder,
    encode_soil_code,
    fit_categorical_encoder,
    summarize_soil_features,
)
from .trait_ingest import build_trait_features_df

__all__ = [
    "DAYS_PER_MONTH",
    "ECOLOGY_DIAGNOSTIC_FEATURES",
    "apply_block_pca",
    "apply_block_pca_compression",
    "apply_categorical_encoder",
    "build_trait_features_df",
    "combine_features",
    "compute_all_ecology_diagnostic_features",
    "compute_kg_diagnostic_features",
    "diagnostic_pca_filter",
    "encode_soil_code",
    "fit_block_pca",
    "fit_categorical_encoder",
    "monthly_climatology_from_daily",
    "remove_correlated_features",
    "standardize_features",
    "summarize_climate_features",
    "summarize_soil_features",
    "to_celsius",
]
