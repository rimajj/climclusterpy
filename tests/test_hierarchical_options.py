"""``perform_hierarchical_clustering`` options (finding 3.23)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climclusterpy.clustering.hierarchical import perform_hierarchical_clustering
from climclusterpy.data.registry import DataRegistry


def _registry(n):
    return DataRegistry.from_cell_list(
        pd.DataFrame({"lat": np.zeros(n), "lon": np.arange(n) * 0.5})
    )


def test_scaled_features_can_be_kept_as_they_are(tmp_path):
    rng = np.random.default_rng(0)
    # The first feature separates two groups; the second is large noise. A learned metric
    # has already shrunk the noise; z-scoring would blow it up again.
    X = np.column_stack([np.repeat([0.0, 10.0], 20), 0.01 * rng.normal(size=40)])
    reg = _registry(40)
    kept = perform_hierarchical_clustering(
        {}, reg, 2, str(tmp_path / "a"), precomputed_features=X, standardize_features=False
    )
    labels = pd.read_csv(kept["labels_csv"])["cluster_label"].to_numpy()
    assert len(set(labels[:20])) == 1 and len(set(labels[20:])) == 1
    default = perform_hierarchical_clustering(
        {}, reg, 2, str(tmp_path / "b"), precomputed_features=X, linkage_method="average"
    )
    assert default["n_clusters"] == 2


def test_ward_is_refused_on_a_distance_matrix(tmp_path):
    D = np.abs(np.subtract.outer(np.arange(6.0), np.arange(6.0)))
    with pytest.raises(ValueError, match="ward"):
        perform_hierarchical_clustering(
            {}, _registry(6), 2, str(tmp_path), precomputed_distance_matrix=D, linkage_method="ward"
        )


@pytest.mark.lmnn  # clustering.lmnn.local imports torch at module level
def test_in_place_symmetrization_equals_the_expression():
    """The distance matrix is made symmetric without a second copy, same numbers (3.1)."""
    from climclusterpy.clustering.lmnn.local import _symmetrize_in_place

    rng = np.random.default_rng(0)
    for n in (1, 7, 2050):
        D = rng.random((n, n)).astype(np.float32)
        expected = (D + D.T) / 2.0
        _symmetrize_in_place(D, block=1024)
        np.testing.assert_array_equal(D, expected)
