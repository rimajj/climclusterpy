"""The global LMNN trainer: one linear map for every cell, trained in PyTorch.

It replaces the ``metric-learn`` dependency, so these tests pin what callers rely on:
the same inputs give the same metric, the learned metric actually separates the
supervision classes better than Euclidean distance, the requested rank is what comes
back, and a rank wider than the feature space is lowered rather than refused.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch", reason="the LMNN modes need the [lmnn] extra")

from climclusterpy.clustering.lmnn import run_lmnn_clustering, train_lmnn
from climclusterpy.clustering.lmnn.linear import (
    _impostor_candidates,
    _target_neighbours,
    train_global_lmnn,
)

pytestmark = pytest.mark.lmnn


@pytest.fixture
def two_classes():
    """Two classes told apart by one feature, hidden under five larger noise features.

    Euclidean distance is dominated by the noise, so plain nearest-neighbour labels are
    poor; a metric that learns to weight the first feature gets them right.
    """
    rng = np.random.default_rng(0)
    n = 200
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 6)) * 3.0
    X[:, 0] = np.where(y == 1, 1.0, -1.0) + 0.3 * rng.normal(size=n)
    return X, y


def _nn_accuracy(Z, y):
    """Leave-one-out 1-nearest-neighbour accuracy of labels ``y`` in the space ``Z``."""
    D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    return float((y[D.argmin(axis=1)] == y).mean())


def _within_between_ratio(Z, y):
    """Mean same-class distance over mean other-class distance (smaller = better separated)."""
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    same = y[:, None] == y[None, :]
    off_diag = ~np.eye(len(y), dtype=bool)
    return D[same & off_diag].mean() / D[~same].mean()


# ------------------------------------------------------------------ (a) determinism


def test_same_seed_gives_identical_metric(two_classes):
    X, y = two_classes
    L1, M1, d1 = train_lmnn(X, y, mode="global", k=3, max_iter=100, seed=7)
    L2, M2, d2 = train_lmnn(X, y, mode="global", k=3, max_iter=100, seed=7)
    np.testing.assert_array_equal(L1, L2)
    np.testing.assert_array_equal(M1, M2)
    assert d1["train_losses"] == d2["train_losses"]
    assert d1["seed"] == 7


def test_result_does_not_depend_on_chunk_size(two_classes):
    """Chunking only bounds memory; the gradient is that of the whole objective."""
    X, y = two_classes
    L_big, _, _ = train_global_lmnn(X, y, k=3, max_iter=60, chunk_size=4096)
    L_small, _, _ = train_global_lmnn(X, y, k=3, max_iter=60, chunk_size=7)
    np.testing.assert_allclose(L_small, L_big, rtol=0, atol=1e-10)


# ------------------------------------------------- (b) the metric separates the classes


def test_learned_metric_separates_classes_better_than_euclidean(two_classes):
    X, y = two_classes
    L, M, diag = train_lmnn(X, y, mode="global", k=3, max_iter=200, seed=0)
    Z = X @ L.T

    assert _nn_accuracy(Z, y) > _nn_accuracy(X, y) + 0.1
    assert _nn_accuracy(Z, y) >= 0.95
    assert _within_between_ratio(Z, y) < 0.8 * _within_between_ratio(X, y)
    # The informative feature is the one the metric weights most.
    assert np.argmax(np.diag(M)) == 0
    # Training lowered the objective.
    assert diag["train_losses"][-1] < diag["train_losses"][0]


def test_mahalanobis_matrix_is_symmetric_psd(two_classes):
    X, y = two_classes
    L, M, _ = train_lmnn(X, y, mode="global", k=3, max_iter=30)
    np.testing.assert_allclose(M, L.T @ L)
    np.testing.assert_allclose(M, M.T)
    assert np.linalg.eigvalsh(M).min() >= -1e-10


# ----------------------------------------------------------------- (c) rank honoured


@pytest.mark.parametrize("rank", [1, 2, 4, 6])
def test_rank_sets_the_number_of_rows_of_L(two_classes, rank):
    X, y = two_classes
    L, M, diag = train_lmnn(X, y, mode="global", rank=rank, max_iter=20)
    assert L.shape == (rank, X.shape[1])
    assert M.shape == (X.shape[1], X.shape[1])
    assert diag["rank"] == rank
    assert np.linalg.matrix_rank(M) <= rank


def test_rank_none_is_full_rank(two_classes):
    X, y = two_classes
    L, _, diag = train_lmnn(X, y, mode="global", max_iter=5)
    assert L.shape == (X.shape[1], X.shape[1])
    assert diag["rank"] == X.shape[1]


def test_reduced_rank_still_separates(two_classes):
    X, y = two_classes
    L, _, _ = train_lmnn(X, y, mode="global", rank=2, max_iter=200, seed=0)
    assert _nn_accuracy(X @ L.T, y) > _nn_accuracy(X, y) + 0.1


# --------------------------------------------------------- (d) rank above n_features


@pytest.mark.parametrize("rank", [7, 16, 999])
def test_rank_above_n_features_is_lowered(two_classes, rank, caplog):
    X, y = two_classes
    with caplog.at_level("DEBUG", logger="climclusterpy.clustering.lmnn.linear"):
        L, _, diag = train_lmnn(X, y, mode="global", rank=rank, max_iter=5)
    assert L.shape == (X.shape[1], X.shape[1])
    assert diag["rank"] == X.shape[1]
    assert "exceeds the 6 features" in caplog.text


@pytest.mark.parametrize("rank", [0, -3])
def test_rank_below_one_raises(two_classes, rank):
    X, y = two_classes
    with pytest.raises(ValueError, match="rank must be at least 1"):
        train_lmnn(X, y, mode="global", rank=rank)


# --------------------------------------------------------------- argument handling


def test_output_dim_is_refused_with_its_new_name(two_classes):
    X, y = two_classes
    with pytest.raises(TypeError, match="renamed to rank"):
        train_lmnn(X, y, mode="global", output_dim=3)
    with pytest.raises(TypeError, match="renamed to rank"):
        run_lmnn_clustering(X, y, 3, mode="global", output_dim=3)


def test_unknown_global_option_is_refused(two_classes):
    X, y = two_classes
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        train_lmnn(X, y, mode="global", max_epochs_typo=3)


def test_global_options_reach_the_trainer(two_classes):
    """Options of the global trainer pass through train_lmnn instead of being dropped."""
    X, y = two_classes
    a, _, da = train_lmnn(X, y, mode="global", max_iter=20, push_weight=0.9, learning_rate=0.05)
    b, _, db = train_lmnn(X, y, mode="global", max_iter=20)
    assert not np.allclose(a, b)
    assert da["n_iter"] == db["n_iter"] == 20


def test_single_class_raises():
    X = np.random.default_rng(0).normal(size=(30, 4))
    with pytest.raises(ValueError, match="at least two supervision classes"):
        train_lmnn(X, np.zeros(30, dtype=int), mode="global")


def test_all_singleton_classes_raise():
    X = np.random.default_rng(0).normal(size=(10, 3))
    with pytest.raises(ValueError, match="two or more cells"):
        train_lmnn(X, np.arange(10), mode="global")


def test_string_labels_are_accepted(two_classes):
    X, y = two_classes
    L, _, diag = train_lmnn(X, np.where(y == 1, "wet", "dry"), mode="global", max_iter=5)
    assert diag["n_classes"] == 2
    assert np.isfinite(L).all()


def test_diagnostics_contract(two_classes):
    X, y = two_classes
    _, _, diag = train_lmnn(X, y, mode="global", k=4, max_iter=10)
    for key in (
        "metric_type",
        "k",
        "rank",
        "n_features",
        "n_samples",
        "n_classes",
        "n_target_pairs",
        "train_losses",
        "n_iter",
        "converged",
        "impostor_lists_truncated",
        "seed",
    ):
        assert key in diag, key
    assert diag["metric_type"] == "global"
    assert diag["n_target_pairs"] == 4 * len(y)
    assert 0.0 <= diag["impostor_lists_truncated"] <= 1.0


# ------------------------------------------------------------------ the helpers


def test_target_neighbours_are_nearest_same_class_cells():
    X = np.array([[0.0], [1.0], [3.0], [10.0], [0.5], [11.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    anchors, targets = _target_neighbours(X, y, k=1)
    pairs = dict(zip(anchors.tolist(), targets.tolist(), strict=True))
    assert pairs == {0: 1, 1: 0, 2: 1, 3: 5, 4: 3, 5: 3}
    # A class smaller than k + 1 gives each cell every other member, and nothing more.
    anchors, targets = _target_neighbours(X, y, k=5)
    assert np.bincount(anchors).tolist() == [2] * 6
    assert (y[anchors] == y[targets]).all()


def test_impostor_candidates_are_exact_nearest_other_class_cells():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(60, 3))
    y = rng.integers(0, 3, 60)
    idx, valid, dist_sq = _impostor_candidates(Z, y, n_candidates=5)
    D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    for i in range(len(Z)):
        others = np.flatnonzero(y != y[i])
        expected = others[np.argsort(D[i, others], kind="stable")[:5]]
        np.testing.assert_allclose(np.sort(D[i, idx[i]]), np.sort(D[i, expected]))
        assert (y[idx[i]] != y[i]).all()
    assert valid.all()
    assert (np.diff(dist_sq, axis=1) >= 0).all()


def test_impostor_candidates_pad_when_too_few_other_cells():
    Z = np.arange(5, dtype=float)[:, None]
    y = np.array([0, 0, 0, 0, 1])
    idx, valid, _ = _impostor_candidates(Z, y, n_candidates=3)
    assert idx.shape == (5, 3)
    # Each class-0 cell has one other-class cell; the class-1 cell has four.
    assert valid.sum(axis=1).tolist() == [1, 1, 1, 1, 3]
    assert (idx[:4, 0] == 4).all()
    assert (idx[~valid] == np.nonzero(~valid)[0]).all()


# -------------------------------------------------------------- through the pipeline


def test_run_lmnn_clustering_global_uses_rank(two_classes):
    X, y = two_classes
    res = run_lmnn_clustering(X, y, 2, mode="global", rank=2, max_iter=150, seed=0)
    assert res.transform.shape == (2, X.shape[1])
    assert res.diagnostics["rank"] == 2
    # Two clusters under the learned metric recover the two supervision classes.
    agreement = max((res.labels - 1 == y).mean(), (res.labels - 1 != y).mean())
    assert agreement >= 0.95
