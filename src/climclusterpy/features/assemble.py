"""Join the per-variable feature tables into the matrix that gets clustered.

Climate and soil features are computed separately, then merged **on cell identity**
(``cell_id`` plus coordinates) rather than by row position — the two tables are built
from the same registry, but joining on identity means a mismatch surfaces as missing
rows instead of silently pairing the wrong cells.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "FEATURE_OPTIONS_0_7",
    "METADATA_COLUMNS",
    "ONEHOT_SCALINGS",
    "build_feature_table",
    "combine_features",
]

#: Accepted values of ``onehot_scaling`` (see :func:`build_feature_table`).
ONEHOT_SCALINGS = ("zscore", "none", "block")

#: Columns that identify a cell rather than describe it — never clustering features.
METADATA_COLUMNS = frozenset(
    {"cell_id", "latitude", "longitude", "lat", "lon", "ecoregion_id", "cluster_label"}
)


def combine_features(climate_df: pd.DataFrame, soil_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge climate and soil features on cell_id.

    Args:
        climate_df: DataFrame from summarize_climate_features()
        soil_df: DataFrame from summarize_soil_features()

    Returns
    -------
        Merged DataFrame with all features
    """
    logger.debug("[FeatureSummary] Combining climate and soil features")

    # Merge on cell_id
    merged = climate_df.merge(soil_df, on=["cell_id", "latitude", "longitude"], how="inner")

    logger.debug(
        f"[FeatureSummary] Combined features: {len(merged)} cells, {len(merged.columns)} columns"
    )

    return merged


def _rescale_onehot_blocks(
    standardized: pd.DataFrame, raw: pd.DataFrame, blocks: dict[str, list[str]], how: str
) -> pd.DataFrame:
    """Replace the z-scored one-hot columns by unscaled (``"none"``) or block-scaled ones."""
    out = standardized.copy()
    for cols in blocks.values():
        cols = [c for c in cols if c in raw.columns]
        if not cols:
            continue
        values = raw[cols].to_numpy(dtype=float)
        if how == "none":
            out[cols] = values
            continue
        centred = values - values.mean(axis=0)
        total = float(values.var(axis=0).sum())
        out[cols] = centred / np.sqrt(total) if total > 0 else centred
    return out


#: Key under which a feature table (``DataFrame.attrs``), a saved metric (its provenance) and
#: a run record keep the feature options the features were built with.
FEATURE_OPTIONS_KEY = "feature_options"

#: The options that change the numbers in a feature table, with the values that reproduce
#: climclusterpy 0.7.0 and earlier (their defaults then). The defaults changed in 0.8.0
#: for ``aridity_index`` (now ``"peel2007"``) and ``correlation_ignores_constant`` (now
#: ``True``).
FEATURE_OPTIONS_0_7 = {
    "onehot_scaling": "zscore",
    "aridity_index": "climclusterpy-0.6",
    "correlation_ignores_constant": False,
}


def feature_options(
    onehot_scaling: str = "zscore",
    aridity_index: str = "peel2007",
    correlation_ignores_constant: bool = True,
) -> dict:
    """The feature options as they are recorded (plain JSON values)."""
    return {
        "onehot_scaling": str(onehot_scaling),
        "aridity_index": str(aridity_index),
        "correlation_ignores_constant": bool(correlation_ignores_constant),
    }


def feature_options_differ(recorded: dict, used: dict) -> list[str]:
    """The options whose recorded value differs from the one used, as ``name=value`` text."""
    return [
        f"{name}={recorded[name]!r}"
        for name in FEATURE_OPTIONS_0_7
        if name in recorded and name in used and recorded[name] != used[name]
    ]


def build_feature_table(
    datasets,
    registry,
    *,
    climate_variables,
    correlation_threshold: float,
    pca_variance_threshold: float,
    pca_contrib_threshold: float,
    variable_aggregations: dict[str, str] | None = None,
    static_variables: list[str] | None = None,
    categorical_vars: frozenset[str] | set[str] = frozenset({"soil_code"}),
    onehot_scaling: str = "zscore",
    aridity_index: str = "peel2007",
    correlation_ignores_constant: bool = True,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Build the standardized, de-correlated, PCA-filtered per-cell feature table.

    Returns ``(features_df, feature_columns, climate_summary_df)``. The unfiltered
    climate summary comes back too, because Köppen–Geiger supervision needs the raw
    monthly climatology columns that filtering may drop.

    ``variable_aggregations``, ``static_variables`` and ``categorical_vars`` only matter
    for an input outside the known LPJmL set -- see
    :func:`~climclusterpy.features.climate.summarize_climate_features` and
    :func:`~climclusterpy.features.soil.summarize_soil_features`.

    ``onehot_scaling`` decides how the 0/1 columns of a categorical field are scaled:

    * ``"zscore"`` (default, as in 0.6 and the published runs): standardized like every other
      column. A class with share ``p`` of the cells gets ``sqrt((1 - p) / p)`` for its members,
      82 for a class of 10 cells among 67,420, so rare classes dominate Euclidean distances.
    * ``"none"``: kept as 0 and 1. Two cells of different classes differ by ``sqrt(2)``.
    * ``"block"``: centred, and each field's block divided by one constant so that the
      block's variances add up to 1: the field weighs as much as one standardized feature,
      whatever the number and the sizes of its classes.

    ``aridity_index`` is passed to
    :func:`~climclusterpy.features.compute_kg_diagnostic_features`, and
    ``correlation_ignores_constant`` to
    :func:`~climclusterpy.features.remove_correlated_features` (as ``ignore_constant``).
    The defaults of 0.7.0 and earlier, ``aridity_index="climclusterpy-0.6"`` and
    ``correlation_ignores_constant=False``, reproduce the feature tables of those versions.

    The returned table records the three options in ``features_df.attrs["feature_options"]``,
    so that applying a saved metric to it can check that both were built the same way.
    """
    if onehot_scaling not in ONEHOT_SCALINGS:
        raise ValueError(
            f"onehot_scaling={onehot_scaling!r}; use one of {ONEHOT_SCALINGS} (default 'zscore')."
        )
    from climclusterpy.features.climate import summarize_climate_features
    from climclusterpy.features.filtering import (
        diagnostic_pca_filter,
        remove_correlated_features,
        standardize_features,
    )
    from climclusterpy.features.soil import summarize_soil_features

    climate_df = summarize_climate_features(
        datasets,
        registry,
        variables=list(climate_variables),
        variable_aggregations=variable_aggregations,
        aridity_index=aridity_index,
    )
    soil_df = summarize_soil_features(
        datasets, registry, soil_vars=static_variables, categorical_vars=categorical_vars
    )
    onehot_blocks = dict(soil_df.attrs.get("onehot_blocks", {}))
    raw = combine_features(climate_df, soil_df)

    feature_cols = [c for c in raw.columns if c not in METADATA_COLUMNS]
    if not feature_cols:
        raise ValueError(
            "Feature construction produced no feature columns. Check that the climate and "
            "soil inputs contain the expected variables."
        )

    # A missing value anywhere in a land cell's series makes its summaries NaN, which the
    # statistics below cannot take -- say which input and which cells, instead of letting it
    # surface as a scikit-learn error about PCA.
    from climclusterpy.data.checks import missing_value_problems

    problems = missing_value_problems(raw, feature_cols)
    if problems:
        raise ValueError(
            "The input has missing values on land cells:\n"
            + "\n".join(f"  - {p}" for p in problems)
        )

    standardized, _scaler = standardize_features(raw, feature_cols)
    if onehot_scaling != "zscore":
        standardized = _rescale_onehot_blocks(standardized, raw, onehot_blocks, onehot_scaling)
    # NOTE: the second return value is the list of features that were *removed*,
    # so the surviving columns have to be derived by difference.
    decorrelated, removed_cols, _corr = remove_correlated_features(
        standardized,
        feature_cols,
        threshold=correlation_threshold,
        ignore_constant=correlation_ignores_constant,
    )
    surviving_cols = [c for c in feature_cols if c not in set(removed_cols)]
    filtered, _pca_info = diagnostic_pca_filter(
        decorrelated,
        surviving_cols,
        variance_threshold=pca_variance_threshold,
        contrib_threshold=pca_contrib_threshold,
    )

    final_cols = [c for c in filtered.columns if c not in METADATA_COLUMNS]
    if not final_cols:
        raise ValueError(
            "Feature filtering removed every feature. Loosen correlation_threshold "
            f"(currently {correlation_threshold}) or pca_contrib_threshold "
            f"(currently {pca_contrib_threshold})."
        )
    logger.info(
        f"Features: {len(filtered)} cells, {len(final_cols)} features kept of {len(feature_cols)} "
        f"computed ({len(feature_cols) - len(final_cols)} removed as redundant or uninformative)"
    )
    filtered.attrs[FEATURE_OPTIONS_KEY] = feature_options(
        onehot_scaling, aridity_index, correlation_ignores_constant
    )
    return filtered, final_cols, climate_df
