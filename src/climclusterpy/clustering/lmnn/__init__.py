"""Large-Margin Nearest-Neighbour metric learning for grid-cell clustering.

Plain Euclidean distance treats every climate feature as equally important.
LMNN instead *learns* from supervision labels (:mod:`climclusterpy.supervision`)
which directions in feature space separate ecologically different cells, and
clusters under that learned distance. Three modes:

* ``"global"`` (:mod:`~climclusterpy.clustering.lmnn.linear`) — one linear map
  (one Mahalanobis matrix) for the whole grid.
* ``"lowrank"`` (:mod:`~climclusterpy.clustering.lmnn.lowrank`) — a per-cell
  low-rank Mahalanobis metric, predicted by a small network, that also captures
  how features act together. The default.
* ``"diagonal"`` (same trainer) — one weight per feature per cell, so the metric
  varies across space but cannot rotate the feature axes.

All three are trained with ``torch`` (the ``[lmnn]`` extra).
:func:`~climclusterpy.clustering.lmnn.pipeline.run_lmnn_clustering` ties a mode
together with the hierarchical cut and is what the public API calls.

Importing this subpackage does **not** import ``torch``: the mode-specific
backends are loaded on first use, so the light core stays installable without
the ``[lmnn]`` extra.
"""

from .pipeline import LmnnClusteringResult, run_lmnn_clustering
from .train import (
    LDAMetricLearner,
    compute_feature_importance,
    compute_mahalanobis_distances,
    train_lmnn,
    transform_features,
)

#: The torch-backed public building blocks: the n x n distance matrices of the per-cell
#: metrics and the per-cell trainer. Resolved on first access, so importing this
#: package needs no torch. The networks, their loss and the oversampling dataset stay in
#: their modules (``local``, ``lowrank``) and are not part of the public promise.
_TORCH_BACKED = {
    "compute_distance_matrix_local": "local",
    "compute_local_mahalanobis_distance_matrix": "local",
    "train_local_mahalanobis_lmnn": "lowrank",
}

__all__ = [
    "LDAMetricLearner",
    "LmnnClusteringResult",
    "compute_feature_importance",
    "compute_mahalanobis_distances",
    "run_lmnn_clustering",
    "train_lmnn",
    "transform_features",
    *sorted(_TORCH_BACKED),
]


def __getattr__(name):
    if name in _TORCH_BACKED:
        import importlib

        try:
            module = importlib.import_module(f".{_TORCH_BACKED[name]}", __name__)
        except ModuleNotFoundError as e:
            if e.name != "torch":
                raise
            raise ImportError(
                f"climclusterpy.clustering.lmnn.{name} needs PyTorch, which is not installed. "
                "Install the learned-distance extra: pip install 'climclusterpy-base[lmnn]'."
            ) from e
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_TORCH_BACKED))
