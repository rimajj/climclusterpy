"""Soil features: one-hot soil class and continuous soil depth.

Soil type is categorical, so it is one-hot encoded rather than treated as an
ordinal number — soil class 5 is not "more" than class 2. The fitted encoder can be
cached so that separate runs over the same grid produce the *same* columns in the
same order, which matters when a learned metric is reused across runs.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.preprocessing import OneHotEncoder

from climclusterpy.data.registry import DataRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "apply_categorical_encoder",
    "encode_categorical",
    "encode_soil_code",
    "fit_categorical_encoder",
    "summarize_soil_features",
]


def encode_categorical(
    values: np.ndarray,
    var_name: str = "soil_code",
    encoder_cache_path: str | None = None,
) -> tuple[pd.DataFrame, OneHotEncoder]:
    """
    One-hot encode an array of integer category codes.

    The encoder is fit on the provided values and optionally persisted to
    *encoder_cache_path* so that downstream pipelines can reload it
    consistently without refitting.  The resulting column names follow the
    pattern ``<var_name>_<value>``.

    Args:
        values: 1-D array of integer category values (may contain NaN).
        var_name: Name of the field, used as the output column prefix
            (default ``"soil_code"``, for backward compatibility).
        encoder_cache_path: Optional filesystem path (str or Path) at which to
            save/load the fitted ``OneHotEncoder`` as a pickle file.  When the
            file already exists the cached encoder is loaded and used to
            transform ``values`` (classes it has not seen become rows of zeros);
            otherwise the encoder is fit and saved. To make fitting and applying
            explicit, and to have unseen classes and another field's encoder refused,
            use :func:`fit_categorical_encoder` and :func:`apply_categorical_encoder`.

    Returns
    -------
        ohe_df: DataFrame whose columns are named ``<var_name>_<value>``
            (dtype float32, one column per unique non-NaN code).
        encoder: The fitted ``OneHotEncoder`` instance.
    """
    # Replace NaN with a sentinel integer so the encoder can process the array
    NAN_SENTINEL = -9999
    codes_filled = np.where(np.isnan(values.astype(float)), NAN_SENTINEL, values)
    codes_int = codes_filled.astype(np.int32).reshape(-1, 1)

    # Load or fit encoder
    if encoder_cache_path is not None and Path(encoder_cache_path).exists():
        with open(encoder_cache_path, "rb") as fh:
            encoder = pickle.load(fh)
        logger.debug(f"[SoilOHE] Loaded cached {var_name} encoder from {encoder_cache_path}")
    else:
        encoder = OneHotEncoder(
            sparse_output=False,
            handle_unknown="ignore",
            dtype=np.float32,
        )
        encoder.fit(codes_int)
        encoder.climclusterpy_var_name_ = var_name
        if encoder_cache_path is not None:
            Path(encoder_cache_path).parent.mkdir(parents=True, exist_ok=True)
            with open(encoder_cache_path, "wb") as fh:
                pickle.dump(encoder, fh)
            logger.debug(f"[SoilOHE] Saved {var_name} encoder to {encoder_cache_path}")

    # Transform
    ohe_array = encoder.transform(codes_int)  # (n_cells, n_codes)

    # Build column names: use the actual category values stored in the encoder
    # Filter out the NaN sentinel from column names
    categories = encoder.categories_[0]
    nan_col = f"{var_name}_nan"
    col_names = [f"{var_name}_{int(c)}" if c != NAN_SENTINEL else nan_col for c in categories]

    ohe_df = pd.DataFrame(ohe_array, columns=col_names)

    # Zero-out the sentinel column (cells that had NaN) and drop it
    if nan_col in ohe_df.columns:
        ohe_df.drop(columns=[nan_col], inplace=True)

    n_codes = len(ohe_df.columns)
    logger.debug(
        f"[SoilOHE] One-hot encoded {var_name} into {n_codes} binary columns "
        f"({n_codes} unique categories found)"
    )
    return ohe_df, encoder


def encode_soil_code(
    soil_code_values: np.ndarray,
    encoder_cache_path: str | None = None,
) -> tuple[pd.DataFrame, OneHotEncoder]:
    """One-hot encode an array of integer soil codes (see :func:`encode_categorical`)."""
    return encode_categorical(soil_code_values, "soil_code", encoder_cache_path)


def summarize_soil_features(
    datasets: dict[str, xr.Dataset],
    registry: DataRegistry,
    soil_vars: list[str] | None = None,
    encoder_cache_path: str | None = None,
    categorical_vars: frozenset[str] | set[str] = frozenset({"soil_code"}),
) -> pd.DataFrame:
    """
    Extract static (soil, or any other non-climate) features.

    Each field in ``soil_vars`` is either continuous (kept as a numeric feature) or
    categorical (one-hot encoded into binary columns named ``<var_name>_<value>``, so that
    metric-learning algorithms are not misled by the arbitrary ordinal structure of a raw
    integer code). By default only ``soil_code`` is treated as categorical -- everything
    else, including any field outside the original soil_code/soil_depth pair, is continuous
    unless named in ``categorical_vars``.

    Args:
        datasets: Dict mapping variable names to xarray Datasets.
                  Expected keys: ``'soil_depth'``, ``'soil_code'`` (or any other static
                  field name, for a non-LPJmL input).
        registry: DataRegistry containing valid cell mask.
        soil_vars: List of static variables to process
            (default: ``['soil_depth', 'soil_code']``).
        encoder_cache_path: Optional path at which to save/reload the fitted
            ``OneHotEncoder`` for each categorical field. Pass a stable path
            (e.g. inside the feature cache directory) so the encoder is
            reloaded consistently on subsequent runs. When more than one
            categorical field is given, each gets its own cache file (the
            field name is inserted before the file extension).
        categorical_vars: Which of ``soil_vars`` are categorical (one-hot encoded)
            rather than continuous. Default: ``{"soil_code"}``, matching the
            original LPJmL-specific behavior.

    Returns
    -------
        DataFrame with columns:
        - ``cell_id``, ``latitude``, ``longitude``
        - one continuous column per continuous field
        - ``<var_name>_<value>`` (binary, one column per unique category) per categorical field
    """
    if soil_vars is None:
        soil_vars = ["soil_depth", "soil_code"]

    logger.debug(f"[FeatureSummary] Summarizing soil features for {len(soil_vars)} variables")

    # Get valid cell coordinates
    valid_lats, valid_lons = registry.get_valid_lat_lon()
    n_cells = len(valid_lats)

    # Initialize output metadata
    base = {
        "cell_id": list(range(n_cells)),
        "latitude": valid_lats,
        "longitude": valid_lons,
    }

    # Collect continuous features and the raw categorical arrays separately
    continuous_features: dict[str, np.ndarray] = {}
    categorical_vals: dict[str, np.ndarray] = {}

    for var_name in soil_vars:
        if var_name not in datasets:
            # Named explicitly but absent: a partial table would be clustered without it
            # (finding 3.8). The default pair is the LPJmL layout's and is always present there.
            raise ValueError(
                f"Static field {var_name!r} is not in the input, which provides {sorted(datasets)}."
            )

        ds = datasets[var_name]

        # Extract data variable
        if var_name in ds.data_vars:
            da = ds[var_name]
        else:
            data_vars = [v for v in ds.data_vars if v not in ["lat", "lon", "time"]]
            if not data_vars:
                logger.warning(
                    f"[FeatureSummary] WARNING: No data variables found for '{var_name}', skipping"
                )
                continue
            da = ds[data_vars[0]]

        # Flatten to valid cells
        if "time" in da.dims:
            da_vals = registry.flatten_on_valid(da.isel(time=0))
        else:
            da_vals = registry.flatten_on_valid(da)

        da_vals = np.asarray(da_vals).ravel()

        if var_name in categorical_vars:
            missing = np.isnan(da_vals.astype(float))
            if missing.any():
                # The encoder would give such a cell a row of zeros, a class of its own that
                # nobody asked for (finding 1.9).
                where = [
                    f"({valid_lats[i]:.4g}, {valid_lons[i]:.4g})"
                    for i in np.flatnonzero(missing)[:5]
                ]
                raise ValueError(
                    f"The categorical field {var_name!r} has no value in {int(missing.sum())} "
                    f"of {n_cells} cells to cluster, e.g. at (latitude, longitude) "
                    f"{', '.join(where)}. Fill them, or leave these cells out of the land mask."
                )
            # Defer one-hot encoding until after all vars are loaded
            categorical_vals[var_name] = da_vals
            unique_codes = np.unique(da_vals[~np.isnan(da_vals.astype(float))])
            logger.debug(
                f"[FeatureSummary] {var_name}: {len(unique_codes)} unique values "
                f"from {unique_codes.min():.0f} to {unique_codes.max():.0f} "
                f"— will one-hot encode"
            )
        else:
            # soil_depth and any other continuous static variable
            continuous_features[var_name] = da_vals

    # Build base DataFrame with continuous features
    df = pd.DataFrame({**base, **continuous_features})

    # One-hot encode each categorical field and concatenate
    onehot_blocks: dict[str, list[str]] = {}
    for var_name, vals in categorical_vals.items():
        cache_path = encoder_cache_path
        if cache_path is not None and len(categorical_vals) > 1:
            stem, ext = os.path.splitext(cache_path)
            cache_path = f"{stem}_{var_name}{ext}"
        ohe_df, _encoder = encode_categorical(vals, var_name, encoder_cache_path=cache_path)
        ohe_df.index = df.index
        df = pd.concat([df, ohe_df], axis=1)
        onehot_blocks[var_name] = list(ohe_df.columns)
    # Which columns belong to which categorical field; build_feature_table reads this to
    # scale one-hot blocks (``onehot_scaling``).
    df.attrs["onehot_blocks"] = onehot_blocks

    logger.debug(f"[FeatureSummary] Created {len(df.columns)} soil features for {n_cells} cells")
    return df


def fit_categorical_encoder(
    values: np.ndarray,
    var_name: str = "soil_code",
    save_path: str | None = None,
    overwrite: bool = False,
) -> OneHotEncoder:
    """Fit the one-hot encoder of a categorical field: the "fit" half of
    :func:`encode_categorical`.

    The encoder records ``var_name``, so :func:`apply_categorical_encoder` can refuse it for
    another field. ``save_path`` writes it as a pickle (``overwrite=False`` raises if the
    file exists).
    """
    codes = np.asarray(values, dtype=float).ravel()
    codes = codes[~np.isnan(codes)].astype(np.int32).reshape(-1, 1)
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float32)
    encoder.fit(codes)
    encoder.climclusterpy_var_name_ = var_name
    if save_path is not None:
        path = Path(save_path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; pass overwrite=True to replace it.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(encoder, fh)
    return encoder


def apply_categorical_encoder(
    values: np.ndarray,
    encoder: OneHotEncoder | str,
    var_name: str = "soil_code",
    allow_unseen: bool = False,
) -> pd.DataFrame:
    """One-hot encode ``values`` with an encoder fitted earlier (the "apply" half).

    Args:
        values: 1-D array of category codes (NaN allowed; such a cell gets all zeros).
        encoder: A fitted encoder or the path of one saved by :func:`fit_categorical_encoder`
            or :func:`encode_categorical`.
        var_name: The field; the columns are named ``<var_name>_<code>``. An encoder that
            recorded another field name is refused.
        allow_unseen: A code the encoder has not seen would become a row of zeros, which
            looks like "no class". ``False`` (default) raises and lists such codes.

    Returns
    -------
        DataFrame with one column per class of the fit, in the fit's order.
    """
    if not isinstance(encoder, OneHotEncoder):
        with open(encoder, "rb") as fh:
            encoder = pickle.load(fh)
    fitted_name = getattr(encoder, "climclusterpy_var_name_", None)
    if fitted_name is not None and fitted_name != var_name:
        raise ValueError(
            f"This encoder was fitted on {fitted_name!r}, not on {var_name!r}; its columns "
            "would be named after another field's classes."
        )
    codes = np.asarray(values, dtype=float).ravel()
    known = {int(c) for c in encoder.categories_[0] if c != -9999}
    unseen = sorted({int(c) for c in codes[~np.isnan(codes)]} - known)
    if unseen and not allow_unseen:
        raise ValueError(
            f"{var_name}: code(s) {unseen[:10]} were not in the data the encoder was fitted on, "
            "so they would be encoded as all zeros. Fit a new encoder, or pass "
            "allow_unseen=True."
        )
    filled = np.where(np.isnan(codes), -9999, codes).astype(np.int32).reshape(-1, 1)
    array = encoder.transform(filled)
    names = [f"{var_name}_{int(c)}" for c in encoder.categories_[0]]
    df = pd.DataFrame(array, columns=names)
    return df.drop(columns=[f"{var_name}_-9999"], errors="ignore")
