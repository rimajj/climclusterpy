"""
Unit tests for LMNN global and local modes.

Tests:
1. Global LMNN mode (classic Mahalanobis matrix)
2. Local LMNN mode (neural network feature weights)
3. Mode compatibility and output consistency
4. Caching behavior
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from climclusterpy.clustering.lmnn import compute_feature_importance, train_lmnn, transform_features

# The whole module needs the [lmnn] extra: every mode, global included, is trained with torch.
pytestmark = pytest.mark.lmnn
pytest.importorskip("torch", reason="the LMNN modes need the [lmnn] extra")


def _model_weights(model, X):
    """Evaluate the local-LMNN weight network on ``X`` and return a numpy array.

    Runs on whatever device the trained model lives on (the trainer may leave it on
    a GPU) and copies the result back to the CPU, so the test is device-agnostic.
    """
    import torch

    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(np.asarray(X)).to(device)).cpu().numpy()


# ===== Fixtures =====


@pytest.fixture
def synthetic_data():
    """Create synthetic multi-class dataset for testing."""
    rng = np.random.default_rng(42)
    n_samples = 200
    n_features = 10
    n_classes = 3

    # Generate 3 well-separated clusters
    X = []
    y = []
    for class_id in range(n_classes):
        # Each class has mean shifted by 5 units
        class_mean = np.array([class_id * 5.0] * n_features)
        class_samples = rng.standard_normal((n_samples // n_classes, n_features)) + class_mean
        X.append(class_samples)
        y.extend([class_id] * (n_samples // n_classes))

    X = np.vstack(X)
    y = np.array(y)

    # Shuffle
    perm = rng.permutation(len(X))
    X = X[perm]
    y = y[perm]

    return X, y


# ===== Global LMNN Tests =====


def test_global_lmnn_training(synthetic_data):
    """Test global LMNN mode trains successfully."""
    X, y = synthetic_data

    # Train global LMNN
    L, M, diagnostics = train_lmnn(
        X,
        y,
        mode="global",
        k=3,
        rank=None,  # Full rank
        max_iter=50,  # Quick test
        verbose=False,
        seed=0,
    )

    # Check outputs
    assert L.shape[1] == X.shape[1], "L should have n_features columns"
    assert M.shape == (X.shape[1], X.shape[1]), "M should be (n_features, n_features)"
    assert "converged" in diagnostics and "n_iter" in diagnostics, (
        "Diagnostics should contain convergence info"
    )

    # Check M is symmetric and positive semidefinite
    assert np.allclose(M, M.T), "M should be symmetric"
    eigvals = np.linalg.eigvalsh(M)
    assert np.all(eigvals >= -1e-6), "M should be positive semidefinite"


def test_global_lmnn_transform(synthetic_data):
    """Test feature transformation works."""
    X, y = synthetic_data

    L, M, diagnostics = train_lmnn(
        X,
        y,
        mode="global",
        k=3,
        rank=5,  # Reduce dimensionality
        max_iter=50,
        verbose=False,
        seed=0,
    )

    # Transform features
    X_transformed = transform_features(X, L)

    assert X_transformed.shape[0] == X.shape[0], "Same number of samples"
    assert X_transformed.shape[1] == 5, "Reduced to 5 dimensions"


def test_global_lmnn_feature_importance(synthetic_data):
    """Test feature importance computation."""
    X, y = synthetic_data

    L, M, diagnostics = train_lmnn(X, y, mode="global", k=3, max_iter=50, verbose=False, seed=0)

    feature_names = [f"feat_{i}" for i in range(X.shape[1])]
    importance_df = compute_feature_importance(M, feature_names)

    assert len(importance_df) == X.shape[1], "One importance per feature"
    assert "feature" in importance_df.columns, "Should have feature column"
    assert "importance" in importance_df.columns, "Should have importance column"
    assert np.all(importance_df["importance"] >= 0), "Importance should be non-negative"


# ===== Diagonal per-cell LMNN Tests =====


def test_diagonal_lmnn_training(synthetic_data):
    """Test diagonal LMNN mode trains successfully."""
    pytest.importorskip("torch")  # Skip if torch not installed

    X, y = synthetic_data

    # Train local LMNN
    model, distance_fn, diagnostics = train_lmnn(
        X,
        y,
        mode="diagonal",
        max_epochs=10,  # Quick test
        batch_size=32,
        verbose=False,
        seed=0,
    )

    # Check outputs
    assert model is not None, "Should return trained model"
    assert callable(distance_fn), "Should return distance function"
    assert "train_losses" in diagnostics, "Should have training history"

    # Check model can predict weights
    weights = _model_weights(model, X[:5])

    assert weights.shape == (5, X.shape[1]), "Weights shape should match (n_samples, n_features)"
    assert np.all(weights >= 0), "Weights should be non-negative (Softplus output)"

    # Check weights are normalized
    weight_sums = weights.sum(axis=1)
    assert np.allclose(weight_sums, 1.0, atol=1e-5), "Weights should sum to 1 per sample"


def test_diagonal_lmnn_distance_matrix(synthetic_data):
    """Test distance matrix computation."""
    pytest.importorskip("torch")

    X, y = synthetic_data

    model, distance_fn, diagnostics = train_lmnn(
        X, y, mode="diagonal", max_epochs=10, verbose=False, seed=0
    )

    # Compute distance matrix
    D = distance_fn(X)

    assert D.shape == (len(X), len(X)), "Distance matrix should be (n_samples, n_samples)"
    assert np.allclose(D, D.T, atol=1e-5), "Distance matrix should be symmetric"
    assert np.allclose(np.diag(D), 0, atol=2e-4), "Diagonal should be near zero (self-distance)"
    assert np.all(D >= -1e-6), "Distances should be non-negative"


def test_diagonal_lmnn_feature_weights_variance(synthetic_data):
    """Test that local weights vary across samples."""
    pytest.importorskip("torch")

    X, y = synthetic_data

    model, distance_fn, diagnostics = train_lmnn(
        X, y, mode="diagonal", max_epochs=20, verbose=False, seed=0
    )

    weights = _model_weights(model, X)

    # Check that weights vary across samples (not constant)
    # Compute standard deviation per feature across all samples
    weight_stds = weights.std(axis=0)

    # At least some features should have varying importance
    assert np.any(weight_stds > 0.01), "Local weights should vary across samples"


# ===== Mode Compatibility Tests =====


def test_mode_parameter_validation():
    """Test that invalid mode raises error."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 5))
    y = rng.integers(0, 2, size=50)

    with pytest.raises(ValueError, match="Unknown mode"):
        train_lmnn(X, y, mode="invalid_mode", seed=0)


def test_global_output_format(synthetic_data):
    """Test global mode returns correct output types."""
    X, y = synthetic_data

    result = train_lmnn(X, y, mode="global", k=3, max_iter=20, verbose=False, seed=0)

    assert isinstance(result, tuple), "Should return tuple"
    assert len(result) == 3, "Should return (L, M, diagnostics)"

    L, M, diagnostics = result
    assert isinstance(L, np.ndarray), "L should be numpy array"
    assert isinstance(M, np.ndarray), "M should be numpy array"
    assert isinstance(diagnostics, dict), "Diagnostics should be dict"


def test_diagonal_output_format(synthetic_data):
    """Test diagonal mode returns correct output types."""
    pytest.importorskip("torch")

    X, y = synthetic_data

    result = train_lmnn(X, y, mode="diagonal", max_epochs=10, verbose=False, seed=0)

    assert isinstance(result, tuple), "Should return tuple"
    assert len(result) == 3, "Should return (model, distance_fn, diagnostics)"

    model, distance_fn, diagnostics = result
    assert model is not None, "Model should not be None"
    assert callable(distance_fn), "distance_fn should be callable"
    assert isinstance(diagnostics, dict), "Diagnostics should be dict"


# ===== Minimal Classes Test =====


def test_insufficient_classes_global():
    """With a single class there is nothing to separate, so global mode refuses."""
    X = np.random.default_rng(0).standard_normal((50, 5))
    y = np.zeros(50, dtype=int)  # Only 1 class

    with pytest.raises(ValueError, match="at least two supervision classes"):
        train_lmnn(X, y, mode="global", k=3, max_iter=10, verbose=False, seed=0)


# ===== Edge Cases =====


def test_small_dataset():
    """Test with very small dataset."""
    X = np.random.default_rng(0).standard_normal((20, 5))
    y = np.array([0] * 10 + [1] * 10)

    # Global mode
    L, M, diagnostics = train_lmnn(X, y, mode="global", k=2, max_iter=10, verbose=False, seed=0)
    assert L.shape[1] == 5


def test_high_dimensional():
    """Test with higher dimensional data."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 50))
    y = rng.integers(0, 3, size=100)

    # Global mode with dimensionality reduction
    L, M, diagnostics = train_lmnn(
        X, y, mode="global", k=3, rank=20, max_iter=20, verbose=False, seed=0
    )

    assert L.shape == (20, 50), "Should reduce to 20 dimensions"


def test_diagonal_early_stopping(synthetic_data):
    """Test diagonal LMNN early stopping."""
    pytest.importorskip("torch")

    X, y = synthetic_data

    model, distance_fn, diagnostics = train_lmnn(
        X,
        y,
        mode="diagonal",
        max_epochs=100,
        patience=5,  # Should stop early if no improvement
        verbose=False,
        seed=0,
    )

    # Check that training stopped before max_epochs (likely)
    # (not guaranteed but very likely with patience=5)
    assert "train_losses" in diagnostics
    assert "best_epoch" in diagnostics


# ===== Caching Test (simplified, doesn't test actual file I/O) =====


def test_removed_modes_raise_with_a_pointer_to_diagonal(synthetic_data):
    """``local`` and ``enhanced`` were different objectives; no silent alias."""
    X, y = synthetic_data
    for mode in ("local", "enhanced"):
        with pytest.raises(ValueError, match=r"removed in climclusterpy 0.6.0.*'diagonal'"):
            train_lmnn(X, y, mode=mode, seed=0)


def test_model_serialization():
    """Test that a diagonal model can be saved and loaded."""
    pytest.importorskip("torch")
    import torch

    X = np.random.default_rng(0).standard_normal((50, 5))
    y = np.array([0] * 25 + [1] * 25)

    model, distance_fn, diagnostics = train_lmnn(
        X, y, mode="diagonal", max_epochs=5, verbose=False, seed=0
    )

    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
        temp_path = f.name
        torch.save(model, temp_path)

    # Load and verify. weights_only=False is required on torch >= 2.6 (which flipped
    # the default to True) because we pickled a full custom nn.Module, not a state_dict;
    # the file is our own and trusted. Harmless no-op on older torch.
    loaded_model = torch.load(temp_path, weights_only=False)

    # Check predictions match (both models evaluated on their own device).
    weights_orig = _model_weights(model, X[:5])
    weights_loaded = _model_weights(loaded_model, X[:5])

    assert np.allclose(weights_orig, weights_loaded, atol=1e-6), (
        "Loaded model should give same predictions"
    )

    # Cleanup
    Path(temp_path).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
