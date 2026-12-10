"""The learned distance matrix kept once, as the float64 condensed vector (finding 3.1).

Every number must be the same as on the former route (square float32 matrix, condensed with
``squareform``, converted to float64 by SciPy): the linkage, the labels and the medoids.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from climclusterpy.clustering._condensed import (
    CondensedDistances,
    condensed_float64,
    distance_memory_bytes,
)
from climclusterpy.clustering.medoid import select_medoids


def _learned_like(n, seed=0):
    """A symmetric float32 matrix with sqrt(eps) on the diagonal, as the learned metrics give."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1) + 1e-12).astype(np.float32)
    D = ((D + D.T) / 2).astype(np.float32)
    np.fill_diagonal(D, np.float32(np.sqrt(1e-12)))
    return D


@pytest.mark.parametrize("n", [2, 3, 50, 701])
def test_condensed_vector_equals_squareform(n):
    D = _learned_like(n)
    got = condensed_float64(D)
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, squareform(D, checks=False).astype(np.float64))


def test_submatrix_is_exactly_the_square_block():
    D = _learned_like(300, seed=1)
    C = CondensedDistances.from_square(D)
    rng = np.random.default_rng(2)
    rows, cols = rng.choice(300, 40, replace=False), rng.choice(300, 70, replace=False)
    np.testing.assert_array_equal(C.submatrix(rows, cols), D[np.ix_(rows, cols)])
    np.testing.assert_array_equal(C.submatrix(cols, cols), D[np.ix_(cols, cols)])
    assert C.submatrix(rows, cols).dtype == np.float32
    assert C.shape == (300, 300)


@pytest.mark.parametrize("n_clusters", [1, 4, 37])
def test_medoids_from_the_condensed_form_are_the_same(n_clusters):
    D = _learned_like(600, seed=3)
    rng = np.random.default_rng(4)
    labels = rng.integers(0, n_clusters, 600)
    candidates = rng.random(600) < 0.6
    C = CondensedDistances.from_square(D)
    assert select_medoids(C, labels) == select_medoids(D, labels)
    assert select_medoids(C, labels, candidates) == select_medoids(D, labels, candidates)


def test_linkage_is_identical_to_the_former_route():
    D = _learned_like(400, seed=5)
    former = linkage(squareform(D, checks=False), method="complete")
    now = linkage(condensed_float64(D), method="complete")
    np.testing.assert_array_equal(former, now)


def test_memory_estimate():
    n = 67_420
    # The former route held the square matrix, a float32 and a float64 condensed copy and
    # SciPy's own copy; now the condensed vector and SciPy's copy (about 36 GB).
    assert distance_memory_bytes(n) / 1e9 == pytest.approx(36.4, abs=0.1)
    assert distance_memory_bytes(n, keep_square=True) / 1e9 == pytest.approx(54.5, abs=0.1)


@pytest.mark.lmnn
def test_run_lmnn_clustering_condensed_matches_square():
    pytest.importorskip("torch")
    from climclusterpy.clustering.lmnn.pipeline import run_lmnn_clustering

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 5))
    y = (X[:, 0] > 0).astype(int) + 2 * (X[:, 1] > 0)
    kw = {"mode": "lowrank", "seed": 0, "rank": 2, "max_epochs": 3}
    square = run_lmnn_clustering(X, y, 6, return_distance_matrix=True, **kw)
    cond = run_lmnn_clustering(X, y, 6, return_distance_matrix="condensed", **kw)
    np.testing.assert_array_equal(square.labels, cond.labels)
    np.testing.assert_array_equal(square.linkage, cond.linkage)
    D = square.distance_matrix
    # the linkage is the one the former route computed from the same matrix
    former = linkage(squareform(D, checks=False), method="complete")
    np.testing.assert_array_equal(square.linkage, former)
    np.testing.assert_array_equal(fcluster(former, 6, criterion="maxclust"), square.labels)
    assert select_medoids(cond.distance_matrix, cond.labels) == select_medoids(D, square.labels)
    with pytest.raises(ValueError, match="return_distance_matrix"):
        run_lmnn_clustering(X, y, 6, return_distance_matrix="square", **kw)
