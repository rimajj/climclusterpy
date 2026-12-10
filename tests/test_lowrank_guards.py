"""Guards of the per-cell trainer (findings 2.15 and 3.22)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from climclusterpy.clustering.lmnn.lowrank import train_local_mahalanobis_lmnn

pytestmark = pytest.mark.lmnn


def _X(n, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 4)).astype(np.float32)


def test_one_class_is_refused():
    with pytest.raises(ValueError, match="one class only"):
        train_local_mahalanobis_lmnn(_X(40), np.zeros(40, int), seed=0, max_epochs=2)


def test_one_cell_per_class_is_refused():
    with pytest.raises(ValueError, match="single cell"):
        train_local_mahalanobis_lmnn(_X(40), np.arange(40), seed=0, max_epochs=2)


def test_validation_share_too_small_names_the_way_out():
    y = np.repeat(np.arange(20), 3)  # 20 classes, 60 cells: 12 validation cells
    with pytest.raises(ValueError, match="cannot hold one cell of each of the 20"):
        train_local_mahalanobis_lmnn(_X(60), y, seed=0, max_epochs=2)


def test_converged_means_early_stopping_ended_training():
    y = np.repeat([0, 1, 2], 40)
    X = _X(120) + y[:, None]
    _, stopped = train_local_mahalanobis_lmnn(
        X, y, seed=0, max_epochs=200, patience=1, batch_size=32
    )
    assert stopped["converged"] is True and stopped["n_epochs"] < 200
    _, ran_out = train_local_mahalanobis_lmnn(X, y, seed=0, max_epochs=2, patience=50)
    assert ran_out["converged"] is False and ran_out["n_epochs"] == 2
