"""Clustering a feature matrix (:func:`cluster_matrix`) and applying or saving a learned metric."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from ..clustering.lmnn.saved import LearnedMetric, load_metric
from ._common import _METADATA_COLUMNS
from ._results import ClusterResult, SupervisionResult
from ._supervision import _aligned_supervision_labels, _supervision_labels
from ._validate import (
    _check_lmnn_kwargs,
    _check_lmnn_mode,
    _produced_clusters,
    _refuse_without_effect,
    _require_linkage,
    _require_n_clusters,
    _require_seed,
)


def _extract_feature_matrix(
    features, feature_columns: list[str] | None
) -> tuple[np.ndarray, pd.DataFrame | None]:
    """Coerce ``features`` to a 2D float matrix, returning ``(X, metadata_df)``.

    Accepts a NumPy array (returned as-is, no metadata) or a pandas DataFrame
    (metadata columns are split off and non-metadata numeric columns become ``X``).
    """
    if isinstance(features, pd.DataFrame):
        if feature_columns is not None:
            missing = [c for c in feature_columns if c not in features.columns]
            if missing:
                raise ValueError(f"feature_columns not found in DataFrame: {missing}")
            feat_cols = list(feature_columns)
        else:
            feat_cols = [
                c
                for c in features.columns
                if c not in _METADATA_COLUMNS and pd.api.types.is_numeric_dtype(features[c])
            ]
            if not feat_cols:
                raise ValueError(
                    "No feature columns found in DataFrame after dropping metadata "
                    f"columns {sorted(_METADATA_COLUMNS)}. Pass feature_columns explicitly."
                )
        meta_cols = [c for c in features.columns if c in _METADATA_COLUMNS]
        metadata = features[meta_cols].copy() if meta_cols else None
        X = features[feat_cols].to_numpy(dtype=float)
        return X, metadata

    X = np.asarray(features, dtype=float)
    if X.ndim != 2:
        raise TypeError(
            "features must be a 2D array (n_cells, n_features) or a pandas DataFrame; "
            f"got array with ndim={X.ndim}. For gridded climate files use create_clusters, "
            "which builds the per-cell feature table itself."
        )
    return X, None


def _cluster_with_learned_metric(
    X, n_clusters, metric, *, linkage_method, feature_names=None, keep_distances=False
):
    """``(labels, linkage, distances_or_None)`` for ``X`` under an already trained metric.

    The same bridge from metric to dendrogram that training uses
    (:func:`~climclusterpy.clustering.lmnn.pipeline.run_lmnn_clustering`), so a metric applied
    here to the features it was trained on gives the labels it was deployed with.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    metric.check_features(feature_columns=feature_names, n_features=X.shape[1])
    D = None
    if metric.kind == "global":
        Z = linkage(metric.transformed(X), method=linkage_method, metric="euclidean")
    else:
        from ..clustering._condensed import CondensedDistances, warn_if_too_large
        from ..clustering.lmnn.pipeline import require_distance_linkage

        require_distance_linkage(linkage_method)
        warn_if_too_large(
            X.shape[0],
            keep_square=keep_distances is True,
            what="Clustering under the learned per-cell metric",
        )
        # As in training: the float64 condensed vector written once, the square matrix
        # dropped before the linkage unless it is wanted (finding 3.1). Same numbers.
        D = metric.distance_matrix(X)
        kept = CondensedDistances.from_square(D)
        if keep_distances is not True:
            D = kept if keep_distances == "condensed" else None
        Z = linkage(kept.condensed, method=linkage_method)
        del kept
    labels = np.asarray(fcluster(Z, n_clusters, criterion="maxclust"))
    return labels, Z, D


def _metric_summary(metric: LearnedMetric) -> dict:
    return {
        "kind": metric.kind,
        "n_features": metric.n_features,
        "rank": metric.rank,
        "source": metric.source,
        "feature_names_recorded": metric.feature_names is not None,
        "trained_here": False,
    }


def _check_metric_feature_options(metric: LearnedMetric, used: dict | None, feature_names) -> None:
    """Refuse (or, when the metric records nothing, warn about) features built another way.

    A learned metric weights feature *values*. Two feature options change values without
    changing the column names, which the name check cannot see: ``aridity_index`` and
    ``onehot_scaling``. ``correlation_ignores_constant`` can change which columns survive,
    which the name check does see, but is compared here too so the message names it.
    ``used`` is ``None`` when the options of the features are not known (a bare matrix).
    """
    from ..features.assemble import FEATURE_OPTIONS_0_7, FEATURE_OPTIONS_KEY, feature_options_differ

    if used is None:
        return
    # A metric read back by load_metric keeps what was written when it was saved under
    # "when_saved"; one made in this session has it at the top level.
    saved = metric.provenance or {}
    if isinstance(saved.get("when_saved"), dict):
        saved = saved["when_saved"]
    recorded = saved.get(FEATURE_OPTIONS_KEY)
    if isinstance(recorded, dict):
        differ = feature_options_differ(recorded, used)
        if differ:
            now = ", ".join(f"{name}={used[name]!r}" for name in recorded if name in used)
            raise ValueError(
                "The learned metric was trained on features built with "
                f"{', '.join(differ)}; these features were built with {now}. Build the "
                f"features with {', '.join(differ)} to apply this metric."
            )
        return
    # Saved by 0.7.0 or earlier (or a bare model file): the options are not recorded. Only
    # the aridity index changes values under an unchanged name, so warn when it is a feature.
    names = list(metric.feature_names or []) + list(feature_names or [])
    if "kg_diag_aridity_index" not in names:
        return
    legacy = {k: v for k, v in FEATURE_OPTIONS_0_7.items() if used.get(k) != v}
    if not legacy:
        return
    version = saved.get("climclusterpy_version")
    origin = f"climclusterpy {version}" if version else "an unknown version of climclusterpy"
    hint = ", ".join(f"{k}={v!r}" for k, v in legacy.items())
    warnings.warn(
        f"The learned metric was saved by {origin} and does not record how its features were "
        "built. Up to 0.7.0 the default was aridity_index='climclusterpy-0.6' and "
        "correlation_ignores_constant=False; these features use "
        f"aridity_index={used.get('aridity_index')!r}, which gives other values for "
        "kg_diag_aridity_index. If the metric was trained with the old defaults, build the "
        f"features with {hint}.",
        UserWarning,
        stacklevel=3,
    )


def _save_trained_metric(lmnn_result, feature_columns, output_dir, provenance) -> str:
    """Save the metric a run just trained to ``<output_dir>/learned_metric``; return the folder."""
    from .. import __version__
    from ..clustering.lmnn.saved import from_model, from_transform

    provenance = {"climclusterpy_version": __version__, **provenance}
    if lmnn_result.model is not None:
        metric = from_model(lmnn_result.model, feature_names=feature_columns, provenance=provenance)
    else:
        metric = from_transform(
            lmnn_result.transform, feature_names=feature_columns, provenance=provenance
        )
    return metric.save(os.path.join(output_dir, "learned_metric"))


def cluster_matrix(
    features,
    n_clusters: int,
    *,
    locally_weighted: bool | None = None,
    supervision=None,
    linkage_method: str = "complete",
    metric: str = "euclidean",
    standardize: bool = False,
    feature_columns: list[str] | None = None,
    lmnn_mode: str = "lowrank",
    rank: int | None = None,
    seed: int | None = 0,
    return_distance_matrix: bool = False,
    return_model: bool = False,
    lmnn_kwargs: dict | None = None,
    learned_metric=None,
) -> ClusterResult:
    """Cluster grid cells from a feature matrix, under the Euclidean or a learned distance.

    Parameters
    ----------
    features : numpy.ndarray or pandas.DataFrame
        Feature matrix ``(n_cells, n_features)``. If a DataFrame, metadata columns
        (``cell_id``/``latitude``/``longitude``/…) are split off automatically and
        carried into :attr:`ClusterResult.metadata`; pass ``feature_columns`` to
        select features explicitly.
    n_clusters : int
        Number of clusters.
    locally_weighted : bool, optional
        ``False`` (default) for plain agglomerative clustering under ``metric``;
        ``True`` to learn an LMNN distance from ``supervision`` first (needs the
        ``[lmnn]`` extra). The same switch as in :func:`create_clusters`.
    supervision : SupervisionResult or array-like, optional
        Required for ``locally_weighted=True``: the per-cell supervision labels (from
        :func:`compute_supervision` or your own array), aligned row-for-row with
        ``features``. Ignored for Euclidean mode.
    linkage_method : str, optional
        SciPy linkage method (default ``"complete"``).
    metric : str, optional
        Distance metric for the Euclidean-mode linkage (default ``"euclidean"``).
    standardize : bool, optional
        Z-score each feature (zero mean, unit variance) before clustering. The
        production pipeline standardizes; pass already-standardized features and
        leave this ``False`` (the default) to avoid double-scaling.
    feature_columns : list of str, optional
        Explicit feature columns when ``features`` is a DataFrame.
    lmnn_mode : str, optional
        Which distance is learned when ``locally_weighted=True``, as in
        :func:`create_clusters`: ``"lowrank"`` (default; a low-rank Mahalanobis metric
        for every cell, the form the published results use), ``"global"`` (one
        linear metric for all cells), or ``"diagonal"`` (a diagonal metric for every
        cell: feature rescaling only, no interactions).
    rank : int or None, optional
        ``lmnn_mode="lowrank"`` and ``"global"``: the rank of the learned metric.
        Default ``None``: with ``"lowrank"`` 16, or the number of features if that is
        smaller; with ``"global"`` the full rank, one direction per feature. Raises with
        ``"diagonal"``, which has no rank.
    seed : int or None, optional
        Seed for every random number generator metric learning draws from -- weight
        initialisation, batch order, dropout masks and the train/validation split.
        Default ``0``, so two calls on identical inputs give identical clusters. The
        training itself is **stochastic**: with ``seed=None`` the per-cell modes differ
        from call to call (measured at up to 0.086 reconstruction skill apart).
        Euclidean clustering is deterministic and ignores the seed.
    return_distance_matrix : bool, optional
        Populate :attr:`ClusterResult.distance_matrix` with the dense learned
        ``(n_cells, n_cells)`` matrix (per-cell LMNN modes only; default False).
        Needed to select **medoid** cells, which is the paper's
        selection rule whenever a learned metric exists. Memory-heavy:
        ``n_cells²`` float64, so ~36 GB at 67k cells.
    return_model : bool, optional
        Populate :attr:`ClusterResult.model` with the trained metric network
        (per-cell LMNN modes only; default False). Ask for it when you need to
        compare two trainings, re-use one metric on new cells, or persist the
        weights alongside a run record: a learned distance matrix shows *that*
        two trainings differ, only the weights say *why*. Cheap -- the model is
        already in memory and this hands back a reference, not a copy.
    lmnn_kwargs : dict, optional
        Extra keyword arguments forwarded to the LMNN trainer. An unknown key
        raises :class:`TypeError` instead of being silently dropped.
    learned_metric : LearnedMetric or str, optional
        Cluster under a metric trained earlier instead of training one: a :class:`LearnedMetric`
        from :func:`load_metric`, or a path it accepts. ``features`` must be exactly the feature
        matrix the metric was trained on -- the same columns, in the same order; when
        ``features`` is a DataFrame and the metric records its column names, they are checked.
        Nothing is trained, so ``supervision``, a ``lmnn_mode`` other than the default,
        ``rank`` and ``lmnn_kwargs`` are refused, and ``seed`` is ignored. Applied to the features it was trained on,
        with the same ``linkage_method``, it reproduces the deployed labels at every
        ``n_clusters`` -- when the distances are computed on the same kind of device (GPU or
        CPU) as the deployed ones; see :meth:`LearnedMetric.distance_matrix`.

    Returns
    -------
    ClusterResult

    Raises
    ------
    ValueError
        If ``locally_weighted=True`` without ``supervision``, or ``rank`` is given to a
        mode that has no rank.
    TypeError
        If ``lmnn_kwargs`` holds a key the selected trainer does not accept.
    """
    mode = "lmnn" if locally_weighted else "euclidean"

    _check_lmnn_mode(lmnn_mode, rank)
    _require_linkage("linkage_method", linkage_method)
    _require_seed(seed)
    if learned_metric is None and not locally_weighted:
        _refuse_without_effect(
            "cluster_matrix",
            "without locally_weighted=True (Euclidean clustering trains no metric)",
            {
                "supervision": (supervision, None),
                "rank": (rank, None),
                "lmnn_mode": (lmnn_mode, "lowrank"),
                "lmnn_kwargs": (lmnn_kwargs or None, None),
            },
        )
    if learned_metric is not None or locally_weighted:
        _refuse_without_effect(
            "cluster_matrix",
            "with a learned distance (metric= sets the distance of Euclidean clustering)",
            {"metric": (metric, "euclidean")},
        )
    if locally_weighted and learned_metric is None:
        from ..clustering.lmnn.train import check_lmnn_options

        _check_lmnn_kwargs(
            lmnn_kwargs,
            dict.fromkeys(
                ("mode", "linkage_method", "rank", "seed", "return_distance_matrix", "return_model")
            ),
        )
        check_lmnn_options(lmnn_mode, rank=rank, **dict(lmnn_kwargs or {}))
    X, metadata = _extract_feature_matrix(features, feature_columns)
    if learned_metric is not None:
        return _cluster_matrix_learned(
            features,
            X,
            metadata,
            n_clusters,
            learned_metric,
            locally_weighted=locally_weighted,
            linkage_method=linkage_method,
            feature_columns=feature_columns,
            return_distance_matrix=return_distance_matrix,
            return_model=return_model,
            standardize=standardize,
            trainer_args={
                "supervision": supervision,
                "lmnn_mode": None if lmnn_mode == "lowrank" else lmnn_mode,
                "rank": rank,
                "lmnn_kwargs": lmnn_kwargs,
            },
        )

    if standardize:
        from sklearn.preprocessing import StandardScaler

        X = StandardScaler().fit_transform(X)

    if X.ndim != 2:
        raise ValueError(
            f"features must be a 2-D (cells x features) table; got shape {X.shape}. A single "
            "feature for every cell is X.reshape(-1, 1)."
        )
    if not np.all(np.isfinite(X)):
        rows = np.flatnonzero(~np.isfinite(X).all(axis=1))
        raise ValueError(
            f"features contains NaN or infinite values in {rows.size} of {X.shape[0]} cells "
            f"(rows {rows[:10].tolist()}{' ...' if rows.size > 10 else ''}). Impute or drop "
            "those cells before clustering."
        )
    if X.shape[0] < 2:
        raise ValueError(f"cluster_matrix needs at least two cells; got {X.shape[0]}.")
    n_clusters = _require_n_clusters(n_clusters, X.shape[0])

    if mode == "euclidean":
        if return_distance_matrix:
            raise ValueError(
                "return_distance_matrix=True applies to locally_weighted=True only: it returns "
                "the *learned* distance matrix. Euclidean distances need no model, so "
                "compute them directly (e.g. scipy.spatial.distance.pdist)."
            )
        if return_model:
            raise ValueError(
                "return_model=True applies to locally_weighted=True only. Euclidean clustering "
                "trains nothing, so there is no model to hand back; the metric is "
                f"fully described by metric={metric!r}."
            )
        from scipy.cluster.hierarchy import fcluster

        from ..clustering.hierarchical import compute_dendrogram

        Z = compute_dendrogram(X, method=linkage_method, metric=metric)
        labels = fcluster(Z, n_clusters, criterion="maxclust")
        return ClusterResult(
            labels=np.asarray(labels),
            n_clusters=_produced_clusters(np.asarray(labels), n_clusters),
            mode="euclidean",
            linkage=Z,
            metadata=metadata,
        )

    if mode == "lmnn":
        if supervision is None:
            raise ValueError(
                "locally_weighted=True requires supervision labels. Provide a SupervisionResult "
                "from compute_supervision(...) or an aligned label array via the "
                "`supervision` argument."
            )
        y = _supervision_labels(supervision, X.shape[0])
        if (
            isinstance(supervision, SupervisionResult)
            and "cell_id" in supervision.labels.columns
            and metadata is not None
            and "cell_id" in metadata.columns
        ):
            # Both sides name their cells: match by cell, not by row. The same labels in
            # another row order would otherwise train the metric on mislabelled neighbours.
            ids = metadata["cell_id"].to_numpy()
            if set(ids.tolist()) == set(supervision.labels["cell_id"].tolist()):
                y = _aligned_supervision_labels(supervision, metadata)
            elif not np.array_equal(ids, supervision.labels["cell_id"].to_numpy()):
                warnings.warn(
                    "The cell ids of the supervision and of the feature table differ, so the "
                    "labels are matched to the features by row position.",
                    UserWarning,
                    stacklevel=2,
                )
        from ..clustering.lmnn.pipeline import run_lmnn_clustering

        extra = _check_lmnn_kwargs(
            lmnn_kwargs,
            {
                "mode": lmnn_mode,
                "linkage_method": linkage_method,
                "rank": rank,
                "seed": seed,
                "return_distance_matrix": return_distance_matrix,
                "return_model": return_model,
            },
        )
        res = run_lmnn_clustering(
            X,
            y,
            n_clusters,
            mode=lmnn_mode,
            linkage_method=linkage_method,
            rank=rank,
            seed=seed,
            return_distance_matrix=return_distance_matrix,
            return_model=return_model,
            **extra,
        )
        return ClusterResult(
            labels=np.asarray(res.labels),
            n_clusters=_produced_clusters(np.asarray(res.labels), n_clusters),
            mode="lmnn",
            linkage=res.linkage,
            metadata=metadata,
            diagnostics=res.diagnostics,
            distance_matrix=res.distance_matrix,
            model=res.model,
        )

    raise AssertionError(f"unreachable: mode={mode!r}")


def _cluster_matrix_learned(
    features,
    X,
    metadata,
    n_clusters,
    learned_metric,
    *,
    locally_weighted,
    linkage_method,
    feature_columns,
    return_distance_matrix,
    return_model,
    standardize,
    trainer_args,
) -> ClusterResult:
    """:func:`cluster_matrix` with ``learned_metric=``: apply it, train nothing."""
    given = [name for name, value in trainer_args.items() if value is not None]
    if given:
        raise ValueError(
            f"{', '.join(given)} configure training a metric; learned_metric= uses one that is "
            "already trained, so they would have no effect. Drop them."
        )
    if locally_weighted is False:
        raise ValueError(
            "locally_weighted=False asks for plain Euclidean clustering, which contradicts "
            "learned_metric=. Leave locally_weighted unset."
        )
    if standardize:
        raise ValueError(
            "standardize=True rescales the features against this matrix's own statistics, "
            "which are not the ones the learned metric was trained on. Pass the features "
            "exactly as the metric was trained on them."
        )
    if not isinstance(learned_metric, LearnedMetric):
        learned_metric = load_metric(learned_metric)
    if not np.all(np.isfinite(X)):
        raise ValueError("features contains NaN or infinite values; impute or drop those cells.")
    n_clusters = _require_n_clusters(n_clusters, X.shape[0])
    if isinstance(features, pd.DataFrame):
        from ..features.assemble import FEATURE_OPTIONS_KEY

        # A table from build_feature_table records its options; a CSV read back does not.
        recorded = features.attrs.get(FEATURE_OPTIONS_KEY)
        if isinstance(recorded, dict):
            _check_metric_feature_options(learned_metric, recorded, list(features.columns))
    names = None
    if isinstance(features, pd.DataFrame):
        names = (
            list(feature_columns)
            if feature_columns is not None
            else [
                c
                for c in features.columns
                if c not in _METADATA_COLUMNS and pd.api.types.is_numeric_dtype(features[c])
            ]
        )
    labels, Z, D = _cluster_with_learned_metric(
        X,
        n_clusters,
        learned_metric,
        linkage_method=linkage_method,
        feature_names=names,
        keep_distances=return_distance_matrix,
    )
    if return_distance_matrix and D is None:
        raise ValueError(
            "return_distance_matrix=True needs a per-cell metric; a 'global' metric clusters "
            "the transformed features directly. Use learned_metric.transformed(X)."
        )
    return ClusterResult(
        labels=labels,
        n_clusters=_produced_clusters(labels, n_clusters),
        mode="lmnn",
        linkage=Z,
        metadata=metadata,
        diagnostics={"learned_metric": _metric_summary(learned_metric)},
        distance_matrix=D,
        model=learned_metric.model if return_model else None,
    )
