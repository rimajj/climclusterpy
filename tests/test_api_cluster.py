"""Capability 1 & 2 integration tests for the public ``cluster`` API.

Exercises ``climclusterpy.cluster_matrix`` end-to-end on synthetic climate features:
Euclidean mode (array + DataFrame inputs, core deps only) and LMNN mode (``[lmnn]``
extra). These are the public-surface counterparts to examples 1 and 2.
"""

from __future__ import annotations

import numpy as np
import pytest

from climclusterpy import ClusterResult, cluster_matrix

# ===== Capability 1: Euclidean clustering (core deps only) =====


def test_cluster_euclidean_array(synthetic_features):
    """Euclidean clustering of a plain feature array returns a well-formed result."""
    X, _meta = synthetic_features
    n = X.shape[0]

    result = cluster_matrix(X, n_clusters=6, locally_weighted=False, standardize=True)

    assert isinstance(result, ClusterResult)
    assert result.mode == "euclidean"
    assert result.n_clusters == 6
    assert result.labels.shape == (n,)
    # SciPy fcluster labels are 1-indexed and within 1..n_clusters.
    assert result.labels.min() >= 1
    assert result.labels.max() <= 6
    assert set(np.unique(result.labels).tolist()) <= set(range(1, 7))
    # Both modes are agglomerative, so the linkage matrix is always populated.
    assert result.linkage is not None
    assert result.linkage.shape == (n - 1, 4)
    # Array input carries no metadata.
    assert result.metadata is None
    assert result.diagnostics == {}


def test_cluster_euclidean_dataframe_carries_metadata(synthetic_features):
    """A DataFrame input splits metadata columns off and carries them into the result."""
    X, meta = synthetic_features
    df = meta.copy()
    for j in range(X.shape[1]):
        df[f"feat_{j}"] = X[:, j]

    result = cluster_matrix(df, n_clusters=5, locally_weighted=False, standardize=True)

    assert result.metadata is not None
    # cell_id/latitude/longitude are recognised as metadata, not features.
    for col in ("cell_id", "latitude", "longitude"):
        assert col in result.metadata.columns
    frame = result.to_frame()
    assert "cluster_label" in frame.columns
    assert "cell_id" in frame.columns
    assert len(frame) == X.shape[0]
    np.testing.assert_array_equal(frame["cluster_label"].to_numpy(), result.labels)


def test_cluster_euclidean_feature_columns_selection(synthetic_features):
    """Explicit feature_columns select which numeric columns are clustered on."""
    X, meta = synthetic_features
    df = meta.copy()
    df["a"] = X[:, 0]
    df["b"] = X[:, 1]

    result = cluster_matrix(df, n_clusters=4, locally_weighted=False, feature_columns=["a", "b"])
    assert result.labels.shape == (X.shape[0],)
    assert result.metadata is not None


def test_cluster_is_deterministic(synthetic_features):
    """Euclidean clustering is deterministic for identical inputs."""
    X, _meta = synthetic_features
    a = cluster_matrix(X, n_clusters=6, locally_weighted=False, standardize=True)
    b = cluster_matrix(X, n_clusters=6, locally_weighted=False, standardize=True)
    np.testing.assert_array_equal(a.labels, b.labels)


# ===== Capability 1/2 error paths (core deps only — these raise before heavy imports) =====


def test_cluster_nan_features_raise(synthetic_features):
    X, _meta = synthetic_features
    Xn = X.copy()
    Xn[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        cluster_matrix(Xn, n_clusters=3, locally_weighted=False)


def test_cluster_1d_array_raises():
    with pytest.raises(TypeError):
        cluster_matrix(np.arange(10.0), n_clusters=3, locally_weighted=False)


# The two checks below run after the PyTorch check of the LMNN options: without torch the
# install hint (ImportError) comes first, so they need the [lmnn] extra.
@pytest.mark.lmnn
def test_cluster_lmnn_without_supervision_raises(synthetic_features):
    """locally_weighted=True with no supervision raises a clear ValueError (before any training)."""
    X, _meta = synthetic_features
    with pytest.raises(ValueError, match="requires supervision"):
        cluster_matrix(X, n_clusters=3, locally_weighted=True)


@pytest.mark.lmnn
def test_cluster_lmnn_supervision_length_mismatch_raises(synthetic_features):
    """Misaligned supervision length is caught before the LMNN trainer is imported."""
    X, _meta = synthetic_features
    y = np.zeros(X.shape[0] + 1, dtype=int)
    with pytest.raises(ValueError, match="must match"):
        cluster_matrix(X, n_clusters=3, locally_weighted=True, supervision=y)


# ===== Capability 2: LMNN clustering (needs the [lmnn] extra) =====


@pytest.mark.lmnn
def test_cluster_lmnn_global(synthetic_features):
    """Global LMNN clustering runs end-to-end and returns aligned labels + diagnostics."""
    pytest.importorskip("torch")
    X, meta = synthetic_features
    n = X.shape[0]
    # Three latitude bands as supervision, aligned row-for-row with X (cf. example 2).
    lat = meta["latitude"].to_numpy()
    y = np.digitize(lat, np.quantile(lat, [1 / 3, 2 / 3]))

    result = cluster_matrix(
        X,
        n_clusters=5,
        locally_weighted=True,
        supervision=y,
        standardize=True,
        lmnn_mode="global",
    )

    assert result.mode == "lmnn"
    assert result.labels.shape == (n,)
    assert set(np.unique(result.labels).tolist()) <= set(range(1, 6))
    assert result.linkage is not None
    assert isinstance(result.diagnostics, dict)


@pytest.mark.lmnn
def test_cluster_lmnn_accepts_supervision_result(synthetic_features, synthetic_monthly_climatology):
    """cluster_matrix() accepts a SupervisionResult directly as the supervision signal."""
    pytest.importorskip("torch")
    from climclusterpy import compute_supervision

    X, _meta = synthetic_features
    sup = compute_supervision("koppen_geiger", features=synthetic_monthly_climatology)
    # KG labels are aligned with the same valid-cell order as the feature matrix.
    assert len(sup.labels) == X.shape[0]

    result = cluster_matrix(
        X,
        n_clusters=4,
        locally_weighted=True,
        supervision=sup,
        standardize=True,
        lmnn_mode="global",
    )
    assert result.labels.shape == (X.shape[0],)
