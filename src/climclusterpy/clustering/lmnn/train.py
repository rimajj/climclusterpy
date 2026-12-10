"""
LMNN (Large Margin Nearest Neighbor) metric learning for ecological clustering.

Trains a Mahalanobis distance metric that pulls same-ecoregion cells together
and pushes different-ecoregion cells apart.

Modes:

- ``"global"``: one linear map ``L`` (Mahalanobis matrix ``M = LᵀL``) for all cells,
  trained in PyTorch (:mod:`~climclusterpy.clustering.lmnn.linear`).
- ``"lowrank"``: a network predicts a per-cell low-rank Mahalanobis metric (the default of
  the public API).
- ``"diagonal"``: a network predicts per-cell feature weights (a diagonal metric); the same
  trainer and loss as ``"lowrank"``, with a diagonal instead of a low-rank metric.

Every mode needs PyTorch, i.e. the ``[lmnn]`` extra; it is imported only when a mode is trained.
"""

from __future__ import annotations

import logging
import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

logger = logging.getLogger(__name__)


class LDAMetricLearner:
    """
    LDA-based metric learner for ecological clustering.

    Fits scikit-learn's ``LinearDiscriminantAnalysis`` with ``solver='eigen'``
    and ``shrinkage='auto'`` (Ledoit-Wolf shrinkage) on a feature matrix *X*
    supervised by either Köppen-Geiger zone labels or ecoregion labels.

    The fitted discriminant axes define a lower-dimensional space (at most
    ``n_classes − 1`` dimensions) in which same-class cells cluster tightly
    and different-class cells are well separated, analogous to what LMNN
    achieves via a Mahalanobis matrix.

    Parameters
    ----------
    supervision : {'kg', 'ecoregion'}
        Which label set was used for supervision.  Stored as metadata and
        reflected in the default cache filename.
    cache_dir : str or Path, optional
        Directory in which to persist the fitted model as
        ``lda_<supervision>_<fingerprint>.pkl``, the fingerprint being that of the
        ``X`` and ``y`` it was fitted on. When that file already exists and
        ``force_recompute=False``, the stored model is loaded instead of
        refitting; a model fitted on other data is never loaded.
    force_recompute : bool
        When *True*, ignore any existing cache and always refit.

    Attributes
    ----------
    lda_ : LinearDiscriminantAnalysis
        The fitted sklearn LDA estimator (set after calling :meth:`fit`).
    scalings_ : np.ndarray, shape (n_features, n_components)
        Discriminant axis loadings (columns = LDA components).
    feature_importance_ : np.ndarray, shape (n_features,)
        Absolute mean loading per original feature across all discriminant
        axes, normalised to sum to 1.  Analogous to the diagonal of the
        Mahalanobis matrix *M* used by global LMNN.
    n_components_ : int
        Number of discriminant components retained (≤ n_classes − 1).
    """

    def __init__(
        self,
        supervision: str = "kg",
        cache_dir: str | None = None,
        force_recompute: bool = False,
    ) -> None:
        if supervision not in ("kg", "ecoregion"):
            raise ValueError(f"supervision must be 'kg' or 'ecoregion', got '{supervision}'")
        self.supervision = supervision
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.force_recompute = force_recompute

        self.lda_: LinearDiscriminantAnalysis | None = None
        self.scalings_: np.ndarray | None = None
        self._feature_importance_: np.ndarray | None = None
        self.n_components_: int | None = None
        self._input_key: str | None = None

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------
    def _cache_path(self) -> Path | None:
        if self.cache_dir is None or self._input_key is None:
            return None
        return self.cache_dir / f"lda_{self.supervision}_{self._input_key}.pkl"

    def _try_load(self) -> bool:
        """Try to load a cached model.  Returns True on success."""
        p = self._cache_path()
        if p is None or not p.exists() or self.force_recompute:
            return False
        with open(p, "rb") as fh:
            state = pickle.load(fh)
        self.lda_ = state["lda"]
        self.scalings_ = state["scalings"]
        self._feature_importance_ = state["feature_importance"]
        self.n_components_ = state["n_components"]
        logger.debug(
            f"[LDAMetric] Loaded cached LDA ({self.supervision}) from {p} "
            f"— {self.n_components_} components"
        )
        return True

    def _save(self) -> None:
        p = self._cache_path()
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "lda": self.lda_,
            "scalings": self.scalings_,
            "feature_importance": self._feature_importance_,
            "n_components": self.n_components_,
        }
        with open(p, "wb") as fh:
            pickle.dump(state, fh)
        logger.debug(f"[LDAMetric] Saved LDA ({self.supervision}) model to {p}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> LDAMetricLearner:
        """
        Fit the LDA metric learner.

        If a model fitted on this same *X* and *y* is cached (and
        ``force_recompute=False``), it is loaded instead of refitting.

        Parameters
        ----------
        X : np.ndarray, shape (n_cells, n_features)
            Standardised feature matrix.
        y : np.ndarray, shape (n_cells,)
            Integer or string class labels.

        Returns
        -------
        self
        """
        from climclusterpy._cache import fingerprint

        self._input_key = fingerprint(np.asarray(X, dtype=float), np.asarray(y).astype(str))
        if self._try_load():
            return self

        n_classes = len(np.unique(y))
        n_components = min(n_classes - 1, X.shape[1])
        logger.debug(
            f"[LDAMetric] Fitting LDA ({self.supervision}) — "
            f"{X.shape[0]} samples, {X.shape[1]} features, "
            f"{n_classes} classes -> {n_components} discriminant axes"
        )

        lda = LinearDiscriminantAnalysis(
            solver="eigen",
            shrinkage="auto",
            n_components=n_components,
        )
        lda.fit(X, y)

        self.lda_ = lda
        # scalings_ shape: (n_features, n_components)
        self.scalings_ = lda.scalings_[:, :n_components]
        self.n_components_ = n_components

        # Feature importance: absolute mean loading across all axes, normalised
        abs_loadings = np.abs(self.scalings_)  # (n_features, n_components)
        mean_abs = abs_loadings.mean(axis=1)  # (n_features,)
        total = mean_abs.sum()
        self._feature_importance_ = mean_abs / total if total > 0 else mean_abs

        self._save()
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Project *X* into the LDA discriminant space.

        Parameters
        ----------
        X : np.ndarray, shape (n_cells, n_features)

        Returns
        -------
        X_lda : np.ndarray, shape (n_cells, n_components)
        """
        if self.lda_ is None:
            raise RuntimeError("Call fit() before transform().")
        return self.lda_.transform(X)

    @property
    def feature_importance_(self) -> np.ndarray:
        """
        Absolute mean loading per original feature across all discriminant
        axes, normalised to sum to 1.
        """
        if self._feature_importance_ is None:
            raise RuntimeError("Call fit() before accessing feature_importance_.")
        return self._feature_importance_

    def feature_importance_df(self, feature_names: list[str]) -> pd.DataFrame:
        """
        Return a DataFrame with columns ``['feature', 'importance']`` sorted
        by importance descending.  Mirrors the output of
        :func:`compute_feature_importance` for easy comparison.
        """
        imp = self.feature_importance_
        df = pd.DataFrame({"feature": feature_names, "importance": imp})
        df.sort_values("importance", ascending=False, inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df


def _require_torch(mode: str) -> None:
    """Fail with the install command, not a bare ModuleNotFoundError, when torch is absent."""
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        raise ImportError(
            f"lmnn_mode={mode!r} is trained with PyTorch, which is not installed. Install the "
            "full package (pip install climclusterpy) or the extra: pip install 'climclusterpy-base[lmnn]'."
        )


#: Modes that were removed in 0.6.0, and why there is no alias.
REMOVED_MODES = ("local", "enhanced")


def removed_mode_message(mode: str) -> str:
    """The error for a removed ``lmnn_mode``."""
    return (
        f"lmnn_mode={mode!r} was removed in climclusterpy 0.6.0. It trained a diagonal metric "
        "with a different objective (squared hinge, a fixed margin baseline, class prototypes) "
        "from the published low-rank form. Use lmnn_mode='diagonal', the diagonal form of the "
        "same trainer and loss as 'lowrank'; it is a different model, so results will differ "
        "from the removed mode's."
    )


def _reject_unconsumed_kwargs(kwargs: dict, target: Callable, mode: str) -> None:
    """Raise if any extra keyword is not a parameter of the trainer that will run.

    Extra keywords used to be forwarded blindly, so a name the target trainer did
    not accept was either a confusing ``TypeError`` from deep inside the call
    stack or -- worse, for keywords that happened to bind to a *different*
    function's parameter -- silently dropped: a caller asking for a reduced-rank
    metric in a mode that cannot give one used to get a full-rank one and no
    warning. Fail fast instead.
    """
    import inspect

    accepted = {
        name
        for name, p in inspect.signature(target).parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    unknown = sorted(set(kwargs) - accepted)
    if unknown:
        raise TypeError(
            f"train_lmnn(mode={mode!r}) got unexpected keyword argument(s): "
            f"{', '.join(unknown)}. The {mode} trainer ({target.__name__}) does not "
            f"accept them, and silently ignoring them would produce a model that "
            f"does not match what you asked for. Accepted extras: "
            f"{', '.join(sorted(accepted - {'X', 'y', 'labels'}))}."
        )


def check_lmnn_options(
    mode: str,
    *,
    k: int | None = None,
    rank: int | None = None,
    hidden_dims=None,
    max_iter: int | None = None,
    margin: float | None = None,
    batch_size: int | None = None,
    max_epochs: int | None = None,
    dropout: float | None = None,
    weight_decay: float | None = None,
    patience: int | None = None,
    learning_rate: float | None = None,
    seed: int | None = None,
    verbose: bool = False,
    **kwargs,
) -> None:
    """Check the options of :func:`train_lmnn` for ``mode`` without training anything.

    Raises what :func:`train_lmnn` would raise for these options (unknown or removed mode,
    an option of the other kind of mode, a name the trainer does not accept, PyTorch not
    installed), so that a long run can check them before its expensive steps.
    """
    if mode in REMOVED_MODES:
        raise ValueError(removed_mode_message(mode))
    if mode not in ("global", "lowrank", "diagonal"):
        raise ValueError(
            f"Unknown mode: '{mode}'. Use 'global', 'lowrank' or 'diagonal'.\n"
            "  - 'global': Classic LMNN with one linear map for all cells\n"
            "  - 'lowrank': Per-cell LOW-RANK Mahalanobis metric (captures feature\n"
            "    interactions; the published metric form, rank=16)\n"
            "  - 'diagonal': Per-cell DIAGONAL metric, one weight per feature (same trainer)"
        )
    # A diagonal metric has one weight per feature; there is no rank to choose, and accepting
    # one and dropping it would hand back a different metric from the one asked for.
    if mode == "diagonal" and rank is not None:
        raise ValueError(
            "rank applies to mode='global' and mode='lowrank' only; mode='diagonal' learns one "
            "weight per feature, which has no rank."
        )
    # `k` is a fixed target-neighbour count; the per-cell modes pick k per anchor from the
    # adaptive schedule instead, so accepting k there and dropping it would be the same
    # silent-wrong-answer failure.
    if mode in ("lowrank", "diagonal") and k is not None:
        raise ValueError(
            f"mode={mode!r} chooses target neighbours per anchor from an adaptive "
            "schedule, so a fixed k does not apply. Tune it with k_min, k_max and "
            "beta (defaults 3, 15, 0.005)."
        )
    if hidden_dims is not None:
        raise ValueError(
            "hidden_dims is not supported: the per-cell networks are sized by "
            "hidden_width_factor (default 2.0), and global mode has no network."
        )
    network_only = {
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "patience": patience,
    }
    global_only = {"max_iter": max_iter, "margin": margin}
    wrong = [
        name
        for name, value in (network_only if mode == "global" else global_only).items()
        if value is not None
    ]
    if wrong:
        other = (
            "the per-cell modes ('lowrank', 'diagonal')" if mode == "global" else "mode='global'"
        )
        raise ValueError(
            f"{', '.join(wrong)} apply to {other} only, so with mode={mode!r} they would have "
            "no effect. Drop them."
        )
    _require_torch(mode)
    if mode == "global":
        from .linear import train_global_lmnn

        _reject_unconsumed_kwargs(kwargs, train_global_lmnn, mode)
    else:
        from .lowrank import train_local_mahalanobis_lmnn

        _reject_unconsumed_kwargs(kwargs, train_local_mahalanobis_lmnn, mode)


def train_lmnn(
    X: np.ndarray,
    labels: np.ndarray,
    mode: str = "global",
    k: int | None = None,
    max_iter: int | None = None,
    # Options of the per-cell network modes ("lowrank", "diagonal")
    hidden_dims: list[int] | None = None,
    margin: float | None = None,
    learning_rate: float | None = None,
    batch_size: int | None = None,
    max_epochs: int | None = None,
    dropout: float | None = None,
    weight_decay: float | None = None,
    patience: int | None = None,
    rank: int | None = None,
    seed: int | None = None,
    verbose: bool = False,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, dict] | tuple[object, Callable, dict]:
    """Train an LMNN metric-learning model in one of three modes.

    Parameters
    ----------
    X : numpy.ndarray
        Feature matrix ``(n_samples, n_features)``; should be standardized.
    labels : numpy.ndarray
        Class labels (e.g. ecoregion IDs), shape ``(n_samples,)``.
    mode : str, optional
        ``"global"`` learns one linear map ``L`` for all cells (classic LMNN);
        ``"lowrank"`` learns a per-cell **low-rank Mahalanobis** metric that captures
        cross-feature interaction (the published metric form, ``rank=16`` on 25
        features); ``"diagonal"`` learns one weight per feature per cell with the same
        trainer. Default ``"global"``. ``"local"`` and ``"enhanced"`` were removed in
        0.6.0 and raise.
    k : int or None, optional
        Number of target neighbours (default 5). Not accepted by
        ``mode="lowrank"`` and ``"diagonal"``, which derive ``k`` per anchor from
        ``k_min``, ``k_max`` and ``beta``.
    max_iter : int, optional
        Global mode only: maximum number of training iterations (default 1000).
    hidden_dims : list of int, optional
        Not supported: the network size of the per-cell modes is set by
        ``hidden_width_factor``. A value raises (until 0.6 it was accepted and ignored).
    margin : float, optional
        Global mode only: impostor separation margin (default 1.0). The per-cell modes
        set the margin with ``delta_scale``.
    learning_rate : float or None, optional
        Optimiser step size. ``None`` (default) uses the mode's own default:
        1e-2 for global mode (Adam on the entries of ``L``), 1e-3 for the
        network modes.
    batch_size : int, optional
        Network modes only: training batch size (default 128).
    max_epochs : int, optional
        Network modes only: maximum training epochs (default 100).
    dropout : float, optional
        Network modes only: dropout probability (default 0.1).
    weight_decay : float, optional
        Per-cell modes only: AdamW weight decay (default 1e-4).
    patience : int, optional
        Network modes only: early-stopping patience (default 10).

        The options marked "global mode only" or "network modes only" raise when given for
        the other kind of mode (0.7.0; before, they were accepted and had no effect).
    rank : int or None, optional
        Rank of the learned metric. ``mode="global"``: number of rows of ``L``
        (``None`` = full rank, ``n_features``). ``mode="lowrank"``: rank of each
        cell's metric factor (``None`` = 16, the published setting on 25
        features). A rank above ``n_features`` is lowered to ``n_features``.
        ``mode="diagonal"`` has no rank, so passing it there raises.
    seed : int or None, optional
        Seed for every RNG the trainer draws from. ``None`` (default) leaves the
        global RNGs untouched, so the network modes are **not reproducible**;
        pass a seed for any run whose numbers you intend to cite. Global mode
        has no random component and is reproducible either way.
    verbose : bool, optional
        Log training progress (default ``False``).
    **kwargs
        Further options of the trainer the mode runs:
        :func:`~climclusterpy.clustering.lmnn.linear.train_global_lmnn`
        (e.g. ``push_weight``, ``n_candidates``, ``refresh_every``),
        or :func:`~climclusterpy.clustering.lmnn.lowrank.train_local_mahalanobis_lmnn`
        (``lambda_reg`` for ``"lowrank"``, ``delta_scale``, ``k_min``, ``k_max``, ``beta``,
        ``alpha``, ...).
        A name that trainer does not accept raises ``TypeError``.

    Returns
    -------
    tuple
        For ``mode="global"``: ``(L, M, diagnostics)`` -- the linear map ``L`` of
        shape ``(rank, n_features)``, the Mahalanobis matrix ``M = L.T @ L`` of
        shape ``(n_features, n_features)``, and a diagnostics dict (loss history,
        convergence info, the rank used).
        For the other modes: ``(model, distance_fn, diagnostics)`` -- the trained
        network, a callable computing the pairwise distance matrix
        (``distance_fn(X) -> D``), and a diagnostics dict.

    Raises
    ------
    ImportError
        If PyTorch (the ``[lmnn]`` extra) is not installed.
    ValueError
        For an unknown mode (``"local"`` and ``"enhanced"`` were removed), or ``rank``/``k``
        given to a mode that cannot honour it.
    TypeError
        For a keyword argument the selected trainer does not accept.

    Notes
    -----
    Global mode assumes one universal feature weighting across all cells, while
    the per-cell modes let the metric vary with local environmental context
    (e.g. temperature matters more in the tropics).

    Examples
    --------
    Global LMNN::

        L, M, diag = train_lmnn(X, labels, mode="global", rank=10, seed=0)
        X_transformed = transform_features(X, L)

    Per-cell diagonal metric::

        model, distance_fn, diag = train_lmnn(X, labels, mode="diagonal", seed=0)
        D = distance_fn(X)  # pairwise distances
    """
    # `output_dim` was the global mode's name for what every mode now calls `rank`.
    # An explicit value is refused with the new name, so an old call does not silently
    # train a full-rank metric; `None` asks for nothing and is dropped.
    old_rank = kwargs.pop("output_dim", None)
    if old_rank is not None:
        raise TypeError(
            "output_dim was renamed to rank in climclusterpy 0.4.0 (one name for the metric's "
            f"rank in every mode). Pass rank={old_rank!r} instead."
        )
    check_lmnn_options(
        mode,
        k=k,
        rank=rank,
        hidden_dims=hidden_dims,
        max_iter=max_iter,
        margin=margin,
        batch_size=batch_size,
        max_epochs=max_epochs,
        dropout=dropout,
        weight_decay=weight_decay,
        patience=patience,
        **kwargs,
    )
    if k is None:
        k = 5
    max_iter = 1000 if max_iter is None else max_iter
    margin = 1.0 if margin is None else margin
    batch_size = 128 if batch_size is None else batch_size
    max_epochs = 100 if max_epochs is None else max_epochs
    dropout = 0.1 if dropout is None else dropout
    weight_decay = 1e-4 if weight_decay is None else weight_decay
    patience = 10 if patience is None else patience
    # The network modes keep the step size they have always been run with.
    net_learning_rate = 1e-3 if learning_rate is None else learning_rate

    if mode == "global":
        from .linear import train_global_lmnn

        if learning_rate is not None:
            kwargs["learning_rate"] = learning_rate
        return train_global_lmnn(
            X,
            labels,
            k=k,
            rank=rank,
            margin=margin,
            max_iter=max_iter,
            seed=seed,
            verbose=verbose,
            **kwargs,
        )
    else:  # "lowrank" or "diagonal": one trainer, one loss
        from .lowrank import make_distance_fn, train_local_mahalanobis_lmnn

        model, diagnostics = train_local_mahalanobis_lmnn(
            X,
            labels,
            metric_type=mode,
            rank=rank,
            dropout_rate=dropout,
            learning_rate=net_learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            seed=seed,
            verbose=verbose,
            **kwargs,
        )
        return model, make_distance_fn(model), diagnostics


def compute_feature_importance(
    M: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """
    Compute feature importance from Mahalanobis matrix.

    Importance = diagonal of M (weight on each feature's squared distance).
    Higher values indicate features that contribute more to the learned metric.

    Args:
        M: Mahalanobis matrix (n_features, n_features)
        feature_names: List of feature names

    Returns
    -------
        DataFrame with columns ['feature', 'importance'] sorted by importance
    """
    logger = logging.getLogger(__name__)
    logger.debug("[LMNN] Computing feature importance from Mahalanobis matrix")

    # Extract diagonal (self-weights)
    importance = np.diag(M)

    # Create DataFrame
    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance,
        }
    ).sort_values("importance", ascending=False)

    # Normalize to sum to 1 for interpretability
    importance_df["importance_normalized"] = (
        importance_df["importance"] / importance_df["importance"].sum()
    )

    logger.debug("[LMNN] Top 5 most important features:")
    for _idx, row in importance_df.head(5).iterrows():
        logger.debug(
            f"  {row['feature']}: {row['importance']:.4f} ({row['importance_normalized']:.2%})"
        )

    return importance_df


def transform_features(X: np.ndarray, L: np.ndarray) -> np.ndarray:
    """
    Apply LMNN transformation to features.

    Args:
        X: Feature matrix (n_samples, n_features)
        L: Transformation matrix (rank, n_features)

    Returns
    -------
        X_transformed: Transformed features (n_samples, rank)
    """
    logging.getLogger(__name__).debug(
        f"[LMNN] Transforming {X.shape[0]} samples with learned metric"
    )

    X_transformed = X @ L.T

    logging.getLogger(__name__).debug(f"[LMNN] Output shape: {X_transformed.shape}")

    return X_transformed


def compute_mahalanobis_distances(
    X: np.ndarray,
    M: np.ndarray,
) -> np.ndarray:
    """
    Compute pairwise Mahalanobis distances.

    D[i, j] = sqrt((x_i - x_j).T @ M @ (x_i - x_j))

    Args:
        X: Feature matrix (n_samples, n_features)
        M: Mahalanobis matrix (n_features, n_features)

    Returns
    -------
        Distance matrix (n_samples, n_samples)
    """
    n_samples = X.shape[0]
    D = np.zeros((n_samples, n_samples))

    logging.getLogger(__name__).debug(
        f"[LMNN] Computing Mahalanobis distances for {n_samples} samples (may be slow)"
    )

    for i in range(n_samples):
        if i % 100 == 0 and i > 0:
            logging.getLogger(__name__).debug(f"  Progress: {i}/{n_samples}")

        diff = X - X[i, :]  # (n_samples, n_features)
        # (diff @ M @ diff.T) gives squared distances
        D[i, :] = np.sqrt(np.sum((diff @ M) * diff, axis=1))

    return D
