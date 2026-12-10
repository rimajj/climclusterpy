"""Supervision labels: :func:`compute_supervision` and the helpers that feed metric learning."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd

from .._compat import renamed_arguments
from ._common import (
    _CELLS_PER_SUPERVISION_CLASS,
    _DEFAULT_SUPERVISION_TRAITS,
    _MAX_SUPERVISION_CLASSES,
    _MIN_SUPERVISION_CLASSES,
    _REGION_SUPERVISION,
)
from ._results import SupervisionResult
from ._validate import (
    _refuse_without_effect,
    _require_installed,
    _require_koppen_rules,
    _require_linkage,
    _require_n_clusters,
)


def _supervision_labels(supervision, n_cells: int) -> np.ndarray:
    """Extract a 1D label array from a SupervisionResult or array-like, checking length."""
    if isinstance(supervision, SupervisionResult):
        y = supervision.y
    else:
        y = np.asarray(supervision)
    y = np.asarray(y).reshape(-1)
    if y.shape[0] != n_cells:
        raise ValueError(
            f"supervision length ({y.shape[0]}) must match the number of cells "
            f"({n_cells}). Supervision labels must be aligned row-for-row with features."
        )
    return y


def _default_supervision_granularity(n_cells: int) -> int:
    """Number of supervision classes to use when the caller does not say.

    Roughly one class per :data:`_CELLS_PER_SUPERVISION_CLASS` cells, clamped to
    ``[30, 674]``: enough classes to describe real ecological variation, few enough
    that each still holds the neighbours LMNN needs to learn from.
    """
    target = round(n_cells / _CELLS_PER_SUPERVISION_CLASS)
    return int(max(_MIN_SUPERVISION_CLASSES, min(_MAX_SUPERVISION_CLASSES, target)))


def _supervision_for_lmnn(
    *,
    source: str,
    traits,
    supervision_data,
    ecoregions_shapefile: str | None,
    ecoregion_id_column: str,
    ecoregion_min_cells: int,
    include_dominant_type: bool,
    supervision_granularity: int | None,
    features_df: pd.DataFrame,
    climate_df: pd.DataFrame,
    registry,
    linkage_method: str,
    output_dir: str,
    koppen_rules: str = "peel2007",
) -> SupervisionResult:
    """Produce the LMNN label signal: from model-output traits, climate zones or ecoregions.

    Trait labels come from clustering the model's own output traits — the strongest signal,
    because it groups cells by the very quantity the reduced grid must reproduce.
    Köppen–Geiger classes are derived from the climate input itself, and ecoregions from a
    polygon file, so neither needs model output.
    """
    n_cells = len(features_df)
    if supervision_granularity is None:
        k_sup = _default_supervision_granularity(n_cells)
    else:
        k_sup = _require_n_clusters(supervision_granularity, n_cells, "supervision_granularity")

    if source == "given":
        return _given_supervision(traits)
    if source == "koppen_geiger":
        return compute_supervision(
            "koppen_geiger",
            features=climate_df,
            koppen_rules=koppen_rules,
            output_dir=os.path.join(output_dir, "supervision"),
        )
    if source == "ecoregions":
        return compute_supervision(
            "ecoregions",
            registry=registry,
            ecoregions_shapefile=ecoregions_shapefile,
            ecoregion_id_column=ecoregion_id_column,
            ecoregion_min_cells=ecoregion_min_cells,
            output_dir=os.path.join(output_dir, "supervision"),
        )

    from ..data.registry import require_valid_cell_alignment
    from ..features.trait_ingest import DOMINANT_TYPE_COLUMN, build_trait_features_df

    traits_df = build_trait_features_df(
        supervision_data,
        registry,
        traits=traits,
        include_dominant_type=include_dominant_type,
    )
    traits_df = require_valid_cell_alignment(traits_df, registry, "The trait supervision table")

    categorical = DOMINANT_TYPE_COLUMN if DOMINANT_TYPE_COLUMN in traits_df.columns else None
    return compute_supervision(
        "output",
        features=traits_df,
        cell_ids=traits_df["cell_id"].to_numpy(),
        latitudes=traits_df["latitude"].to_numpy(),
        longitudes=traits_df["longitude"].to_numpy(),
        continuous_cols=list(traits),
        categorical_col=categorical,
        supervision_granularity=k_sup,
        supervision_linkage=linkage_method,
        output_dir=os.path.join(output_dir, "supervision"),
    )


def _aligned_supervision_labels(
    supervision: SupervisionResult, features_df: pd.DataFrame
) -> np.ndarray:
    """Return supervision labels in the exact row order of ``features_df``.

    Length-only checks are not enough here: a label vector of the right size but the
    wrong order trains the metric on mislabelled neighbours and produces clusters
    that look plausible and are wrong. Matching is therefore by ``cell_id``.
    """
    labels = supervision.labels
    if "cell_id" not in labels.columns:
        y = supervision.y
        if len(y) != len(features_df):
            raise ValueError(
                f"Supervision has {len(y)} labels for {len(features_df)} cells and no 'cell_id' "
                "column to align on."
            )
        return y

    if labels["cell_id"].duplicated().any():
        raise ValueError(
            "The supervision labels name some cell ids more than once (e.g. "
            f"{labels['cell_id'][labels['cell_id'].duplicated()].iloc[0]}); each cell needs "
            "one label."
        )
    merged = features_df[["cell_id"]].merge(
        labels[["cell_id", "cluster_label"]], on="cell_id", how="left", validate="one_to_one"
    )
    if merged["cluster_label"].isna().any():
        n_missing = int(merged["cluster_label"].isna().sum())
        raise ValueError(
            f"Supervision covers only {len(merged) - n_missing} of {len(merged)} clustered cells "
            f"({n_missing} without a label). Supervision and climate input must describe the "
            "same grid."
        )
    return merged["cluster_label"].to_numpy()


def _is_given_labels(supervision) -> bool:
    """Labels handed in ready-made: a SupervisionResult, a table, an array or a ``.csv`` path."""
    if isinstance(supervision, (SupervisionResult, pd.DataFrame, np.ndarray)):
        return True
    return isinstance(supervision, (str, os.PathLike)) and str(supervision).endswith(".csv")


def _given_supervision(supervision) -> SupervisionResult:
    """Wrap labels handed to ``create_clusters(supervision=)`` as a SupervisionResult."""
    if isinstance(supervision, SupervisionResult):
        return supervision
    labels_csv = None
    if isinstance(supervision, (str, os.PathLike)):
        labels_csv = str(supervision)
        if not os.path.exists(labels_csv):
            raise FileNotFoundError(f"supervision labels CSV not found: {labels_csv}")
        supervision = pd.read_csv(labels_csv)
    if isinstance(supervision, pd.DataFrame):
        if "cluster_label" not in supervision.columns:
            raise ValueError(
                "A supervision table needs a 'cluster_label' column (and a 'cell_id' column to "
                f"be matched to the grid by id); got columns {list(supervision.columns)}."
            )
        table = supervision
    else:
        table = pd.DataFrame({"cluster_label": np.asarray(supervision).reshape(-1)})
    return SupervisionResult(
        labels=table,
        kind="given",
        n_classes=int(table["cluster_label"].nunique()),
        labels_csv=labels_csv,
    )


def _resolve_supervision(supervision, supervision_data, ecoregions_shapefile):
    """Turn ``create_clusters(supervision=...)`` into ``(source, traits)``.

    ``source`` is ``"koppen_geiger"``, ``"ecoregions"``, ``"traits"`` or ``"given"``; the second
    value is the tuple of trait names for ``"traits"``, the labels themselves for ``"given"``,
    and ``None`` otherwise.
    """
    if _is_given_labels(supervision):
        if supervision_data is not None or ecoregions_shapefile is not None:
            raise ValueError(
                "supervision= already holds the labels, so supervision_data and "
                "ecoregions_shapefile would be ignored. Drop them."
            )
        return "given", supervision
    if supervision is None:
        if supervision_data is not None:
            source, traits = "traits", _DEFAULT_SUPERVISION_TRAITS
        else:
            source, traits = "koppen_geiger", None
    elif isinstance(supervision, str):
        if supervision in _REGION_SUPERVISION:
            source, traits = supervision, None
        else:
            source, traits = "traits", (supervision,)
    else:
        traits = tuple(supervision)
        if not traits or not all(isinstance(t, str) for t in traits):
            raise ValueError(
                "supervision must be 'koppen_geiger', 'ecoregions', a trait name or a sequence "
                f"of trait names; got {supervision!r}."
            )
        clash = [t for t in traits if t in _REGION_SUPERVISION]
        if clash:
            raise ValueError(
                f"supervision={supervision!r} mixes {clash[0]!r} with model-output traits. "
                f"Pass supervision={clash[0]!r} on its own, or only trait names."
            )
        source = "traits"

    if source == "traits" and supervision_data is None:
        raise ValueError(
            f"supervision={supervision!r} names model-output trait(s), which are read from "
            "supervision_data=: pass the model output (a directory of per-trait NetCDFs or a "
            "per-cell CSV). supervision='koppen_geiger' or 'ecoregions' need no model output."
        )
    if source != "traits" and supervision_data is not None:
        raise ValueError(
            f"supervision_data is only read for trait supervision; supervision={source!r} would "
            "ignore it. Drop it, or name the trait(s) to learn from in supervision=."
        )
    if source == "ecoregions" and ecoregions_shapefile is None:
        raise ValueError(
            "supervision='ecoregions' needs ecoregions_shapefile=<path to the polygon .shp>."
        )
    if source != "ecoregions" and ecoregions_shapefile is not None:
        raise ValueError("ecoregions_shapefile is only used with supervision='ecoregions'.")
    return source, traits


def _read_labels_csv(csv_path: str) -> pd.DataFrame:
    """Read a supervision labels CSV and validate the canonical schema."""
    df = pd.read_csv(csv_path)
    if "cluster_label" not in df.columns:
        raise ValueError(
            f"Supervision labels CSV {csv_path!r} is missing a 'cluster_label' column; "
            f"found columns {list(df.columns)}."
        )
    return df


@renamed_arguments(
    kind="source",
    features_df="features",
    force_recompute="overwrite",
    n_clusters="supervision_granularity",
    linkage_method="supervision_linkage",
)
def compute_supervision(
    source: str,
    *,
    features: pd.DataFrame | None = None,
    registry=None,
    ecoregions_shapefile: str | None = None,
    ecoregion_id_column: str = "ECO_ID",
    ecoregion_min_cells: int = 10,
    cell_ids=None,
    latitudes=None,
    longitudes=None,
    continuous_cols: list[str] | None = None,
    categorical_col: str | None = None,
    cold_threshold: float = 0.0,
    koppen_rules: str = "peel2007",
    output_dir: str | None = None,
    overwrite: bool = False,
    supervision_granularity: int | None = None,
    supervision_linkage: str = "complete",
) -> SupervisionResult:
    """Build the LMNN supervision label signal.

    Three sources are supported via ``source``:

    * ``"koppen_geiger"`` — climate classes derived from monthly climatology
      features. Requires ``features`` carrying ``cell_id``, ``latitude``,
      ``longitude`` and the monthly columns ``tas_month_01..12`` (°C) and
      ``pr_month_01..12`` (mm/month). Import-light (no optional extras).
    * ``"ecoregions"`` — WWF Ecoregions2017 polygons. Requires a
      :class:`~climclusterpy.data.registry.DataRegistry` and a shapefile path.
      **Needs the ``[ecoregions]`` extra** (``geopandas``); imported lazily.
    * ``"output"`` — model-output trait clustering. Requires ``features`` with
      the trait columns named in ``continuous_cols`` (plus an optional
      ``categorical_col``), the parallel ``cell_ids``/``latitudes``/``longitudes``
      arrays, and ``supervision_granularity``. Import-light.

    Parameters
    ----------
    source : str
        ``"koppen_geiger"``, ``"ecoregions"`` or ``"output"``. Former name ``kind``
        (deprecated).
    features : pandas.DataFrame, optional
        One row per grid cell. Required for ``"koppen_geiger"``: columns ``cell_id``,
        ``latitude``, ``longitude`` (degrees), ``tas_month_01`` … ``tas_month_12`` (monthly
        mean temperature, °C) and ``pr_month_01`` … ``pr_month_12`` (monthly precipitation,
        mm per month); cells that cannot be classified (missing values) are left out of the
        labels. Required for ``"output"``: the columns named in ``continuous_cols`` and, if
        given, ``categorical_col``. Not used for ``"ecoregions"``. Former name
        ``features_df`` (deprecated), now the name :func:`cluster_matrix` uses.
    registry : DataRegistry, optional
        ``"ecoregions"`` only, and required there: the grid whose land cells are assigned to
        ecoregions (e.g. ``clusters.registry``, or one built with
        :meth:`~climclusterpy.data.registry.DataRegistry.from_soil_code`).
    ecoregions_shapefile : str, optional
        ``"ecoregions"`` only, and required there: path to the polygon shapefile. A cell gets
        the polygon its centre falls in or on, and a cell in no polygon gets the nearest
        one. Polygons in another coordinate system are converted to longitude/latitude; a
        file without one is assumed to be in longitude/latitude already.
    ecoregion_id_column : str, optional
        ``"ecoregions"`` only: the attribute column holding the region id (default
        ``"ECO_ID"``). Its values become the class labels, so they must convert to integers.
    ecoregion_min_cells : int, optional
        ``"ecoregions"`` only: an ecoregion with fewer cells than this on the grid is merged
        into the nearest larger one, preferring the same biome and realm within 1,500 km (see
        :func:`climclusterpy.supervision.merge_small_ecoregions`), because metric learning
        needs several same-class neighbours for every cell. Default 10; ``0`` keeps one class
        per ecoregion. The merges are listed in ``ecoregion_merges_min<n>.csv`` beside the
        labels.
    cell_ids, latitudes, longitudes : array-like, optional
        ``"output"`` only, and all three required there: the cell id and coordinates
        (degrees) of each row of ``features``, in the same order. They are copied into
        the labels table as given; a length other than that of ``features`` raises.
    continuous_cols : list of str, optional
        ``"output"`` only, and required there: the continuous trait columns of
        ``features`` to cluster on. Each is standardized on its own (zero mean, unit
        variance); a missing value is replaced by its column's mean first.
    categorical_col : str, optional
        ``"output"`` only: a column of integer category codes (e.g. a dominant vegetation
        type) added to the continuous traits as unscaled one-hot indicator columns. Default
        ``None``: no categorical trait.
    supervision_granularity : int, optional
        ``"output"`` only, and required there: how many classes to cut the trait dendrogram
        into; the name :func:`create_clusters` uses. It is an upper bound; the dendrogram can
        yield fewer, and the result's ``n_classes`` is the number actually obtained. Former
        name ``n_clusters`` (deprecated).
    supervision_linkage : str, optional
        ``"output"`` only: the SciPy linkage method of the trait dendrogram, built under the
        Euclidean distance (default ``"complete"``, as in the published results; it was
        ``"average"`` before 0.4.0); the name :func:`create_clusters` uses. Former name
        ``linkage_method`` (deprecated).
    cold_threshold : float, optional
        ``"koppen_geiger"`` only: the coldest-month mean temperature, in °C, that separates
        temperate (C) from continental (D) climates (default 0.0; -3.0 is the other common
        convention). A cell is temperate when its coldest month is warmer than this.
    koppen_rules : str, optional
        ``"koppen_geiger"`` only: the rule set. ``"peel2007"`` (default since 0.7.0) is the
        definition of Peel et al. (2007), used unchanged by Beck et al. (2018, 2023) for the
        current standard maps; ``"climclusterpy-0.6"`` reproduces the labels of climclusterpy
        0.6 and earlier, which differ from Peel et al. in six points. See
        :func:`climclusterpy.supervision.classify_koppen_from_features`.
    output_dir : str, optional
        Directory the underlying generator writes the labels CSV to. If ``None`` a
        temporary directory is created. Earlier results in it are reused **only for the
        same inputs**: for ``"ecoregions"`` the cell assignment is read back when the grid,
        the shapefile (path, size and modification time) and ``ecoregion_id_column`` all
        match the call that wrote it; for ``"output"`` the trait dendrogram is re-cut when
        the trait matrix and ``supervision_linkage`` match. Anything else is computed afresh.
        (Before 0.3.0 both were reused on the file name alone, so a second call with other
        inputs in the same folder silently got the first call's labels.)
    overwrite : bool, optional
        ``"ecoregions"`` and ``"output"``: compute afresh even when a matching saved result
        exists (default ``False``). Former name ``force_recompute`` (deprecated).

    Returns
    -------
    SupervisionResult
        The per-cell ``labels`` table (at least ``cell_id``, ``latitude``, ``longitude``
        and ``cluster_label``), the ``source``, the number of classes ``n_classes`` and the path
        of the written ``labels_csv``.

    Raises
    ------
    ValueError
        On an unknown ``source`` or missing required inputs.
    ImportError
        For ``source="ecoregions"`` without the ``[ecoregions]`` extra installed.
    """
    n_clusters, linkage_method = supervision_granularity, supervision_linkage
    kinds = ("koppen_geiger", "ecoregions", "output")
    if source not in kinds:
        raise ValueError(
            f"Unknown supervision source: {source!r}. Use 'koppen_geiger', 'ecoregions', or 'output'."
        )
    belongs = {
        "features": ((features, None), ("koppen_geiger", "output")),
        "registry": ((registry, None), ("ecoregions",)),
        "ecoregions_shapefile": ((ecoregions_shapefile, None), ("ecoregions",)),
        "ecoregion_id_column": ((ecoregion_id_column, "ECO_ID"), ("ecoregions",)),
        "ecoregion_min_cells": ((ecoregion_min_cells, 10), ("ecoregions",)),
        "cell_ids": ((cell_ids, None), ("output",)),
        "latitudes": ((latitudes, None), ("output",)),
        "longitudes": ((longitudes, None), ("output",)),
        "continuous_cols": ((continuous_cols, None), ("output",)),
        "categorical_col": ((categorical_col, None), ("output",)),
        "supervision_granularity": ((n_clusters, None), ("output",)),
        "supervision_linkage": ((linkage_method, "complete"), ("output",)),
        "cold_threshold": ((cold_threshold, 0.0), ("koppen_geiger",)),
        "koppen_rules": ((koppen_rules, "peel2007"), ("koppen_geiger",)),
        "overwrite": ((overwrite, False), ("ecoregions", "output")),
    }
    _refuse_without_effect(
        "compute_supervision",
        f"for source={source!r}",
        {name: pair for name, (pair, kinds_of) in belongs.items() if source not in kinds_of},
    )
    if source == "koppen_geiger":
        _require_koppen_rules(koppen_rules)
    if source == "output":
        if isinstance(continuous_cols, str):
            continuous_cols = [continuous_cols]
        _require_linkage("supervision_linkage", linkage_method)
        if features is not None and continuous_cols is not None:
            missing = [
                c
                for c in [*continuous_cols, *([categorical_col] if categorical_col else [])]
                if c not in features.columns
            ]
            if missing:
                raise ValueError(
                    f"source='output': features has no column(s) {missing}; it has "
                    f"{list(features.columns)[:20]}."
                )
            for name, arr in (
                ("cell_ids", cell_ids),
                ("latitudes", latitudes),
                ("longitudes", longitudes),
            ):
                if arr is not None and len(arr) != len(features):
                    raise ValueError(
                        f"source='output': {name} has {len(arr)} entries for {len(features)} "
                        "rows of features; they must describe the same rows, in order."
                    )
    if source == "ecoregions":
        _require_installed("geopandas", "source='ecoregions'", "ecoregions")

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="climclu_supervision_")
    os.makedirs(output_dir, exist_ok=True)

    if source == "koppen_geiger":
        if features is None:
            raise ValueError("source='koppen_geiger' requires features.")
        from ..supervision.koppen_geiger import perform_koppen_geiger_assignment

        result = perform_koppen_geiger_assignment(
            features_df=features,
            output_dir=output_dir,
            cold_threshold=cold_threshold,
            rules=koppen_rules,
        )
        labels_csv = result["labels_csv"]
        labels = _read_labels_csv(labels_csv)
        return SupervisionResult(
            labels=labels,
            kind="koppen_geiger",
            n_classes=int(result["n_clusters"]),
            labels_csv=labels_csv,
        )

    if source == "ecoregions":
        if registry is None or ecoregions_shapefile is None:
            raise ValueError(
                "source='ecoregions' requires both `registry` and `ecoregions_shapefile`."
            )
        from ..supervision.ecoregions import perform_ecoregion_assignment

        result = perform_ecoregion_assignment(
            registry=registry,
            ecoregions_shapefile=ecoregions_shapefile,
            output_dir=output_dir,
            ecoregion_id_column=ecoregion_id_column,
            force_recompute=overwrite,
            min_cells=ecoregion_min_cells,
        )
        labels_csv = result["labels_csv"]
        labels = _read_labels_csv(labels_csv)
        return SupervisionResult(
            labels=labels,
            kind="ecoregions",
            n_classes=int(result["n_clusters"]),
            labels_csv=labels_csv,
        )

    if source == "output":
        if features is None or continuous_cols is None:
            raise ValueError("source='output' requires features and continuous_cols.")
        if cell_ids is None or latitudes is None or longitudes is None:
            raise ValueError("source='output' requires cell_ids, latitudes and longitudes arrays.")
        if n_clusters is None:
            raise ValueError("source='output' requires supervision_granularity.")
        n_clusters = _require_n_clusters(n_clusters, len(features))
        from ..supervision.traits import perform_trait_assignment

        labels_csv = perform_trait_assignment(
            features_df=features,
            cell_ids=np.asarray(cell_ids),
            latitudes=np.asarray(latitudes),
            longitudes=np.asarray(longitudes),
            n_clusters=n_clusters,
            output_dir=output_dir,
            continuous_cols=continuous_cols,
            categorical_col=categorical_col,
            linkage_method=linkage_method,
            force_recompute=overwrite,
        )
        labels = _read_labels_csv(labels_csv)
        return SupervisionResult(
            labels=labels,
            kind="output",
            n_classes=int(labels["cluster_label"].nunique()),
            labels_csv=labels_csv,
        )

    raise ValueError(
        f"Unknown supervision source: {source!r}. Use 'koppen_geiger', 'ecoregions', or 'output'."
    )
