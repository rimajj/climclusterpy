"""
Test sampling functionality for timeseries computation.

Tests cover:
- Fixed number sampling (n_samples as int)
- Fractional sampling (n_samples as float)
- Minimum samples enforcement
- Warning generation for clusters with fewer than min_samples
- Random seed reproducibility
"""

import logging

import pytest

from climclusterpy.timeseries import sample_cluster_indices


def test_fixed_number_sampling():
    """Test sampling with fixed number (n_samples as int)."""
    cluster_indices = {
        1: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        2: [10, 11, 12, 13, 14],
        3: [15, 16, 17],
    }

    sampled = sample_cluster_indices(
        cluster_indices,
        n_samples=5,
        min_samples=None,
        seed=42,
    )

    # Cluster 1 should have exactly 5 samples
    assert len(sampled[1]) == 5
    assert all(idx in cluster_indices[1] for idx in sampled[1])

    # Cluster 2 should have exactly 5 samples (all of them)
    assert len(sampled[2]) == 5
    assert set(sampled[2]) == set(cluster_indices[2])

    # Cluster 3 should have 3 samples (cannot exceed available)
    assert len(sampled[3]) == 3
    assert set(sampled[3]) == set(cluster_indices[3])


def test_fractional_sampling():
    """Test sampling with fraction (n_samples as float)."""
    cluster_indices = {
        1: list(range(100)),
        2: list(range(100, 150)),
        3: list(range(150, 160)),
    }

    sampled = sample_cluster_indices(
        cluster_indices,
        n_samples=0.3,  # 30% of cells
        min_samples=None,
        seed=42,
    )

    # Cluster 1: 30% of 100 = 30
    assert len(sampled[1]) == 30
    assert all(idx in cluster_indices[1] for idx in sampled[1])

    # Cluster 2: 30% of 50 = 15
    assert len(sampled[2]) == 15
    assert all(idx in cluster_indices[2] for idx in sampled[2])

    # Cluster 3: 30% of 10 = 3
    assert len(sampled[3]) == 3
    assert all(idx in cluster_indices[3] for idx in sampled[3])


def test_min_samples_enforcement():
    """Test that min_samples enforces minimum number of cells."""
    cluster_indices = {
        1: list(range(100)),
        2: list(range(100, 110)),  # 10 cells
        3: list(range(110, 115)),  # 5 cells
    }

    sampled = sample_cluster_indices(
        cluster_indices,
        n_samples=3,
        min_samples=8,
        seed=42,
    )

    # Cluster 1: n_samples=3 < min_samples=8, so sample min_samples=8
    assert len(sampled[1]) == 8
    assert all(idx in cluster_indices[1] for idx in sampled[1])

    # Cluster 2: n_samples=3 < min_samples=8, so sample min_samples=8
    assert len(sampled[2]) == 8
    assert all(idx in cluster_indices[2] for idx in sampled[2])

    # Cluster 3: only 5 cells available, cannot reach min_samples=8
    assert len(sampled[3]) == 5
    assert set(sampled[3]) == set(cluster_indices[3])


def test_min_samples_with_fraction():
    """Test min_samples with fractional n_samples."""
    cluster_indices = {
        1: list(range(100)),
        2: list(range(100, 120)),
    }

    sampled = sample_cluster_indices(
        cluster_indices,
        n_samples=0.05,  # 5%
        min_samples=10,
        seed=42,
    )

    # Cluster 1: 5% of 100 = 5, but min_samples=10, so use 10
    assert len(sampled[1]) == 10

    # Cluster 2: 5% of 20 = 1, but min_samples=10, so use 10
    assert len(sampled[2]) == 10


def test_warning_for_small_clusters(caplog):
    """Test that warnings are emitted for clusters smaller than min_samples."""
    cluster_indices = {
        1: list(range(100)),
        2: list(range(100, 105)),  # Only 5 cells, less than min_samples=10
    }

    with caplog.at_level(logging.WARNING):
        sampled = sample_cluster_indices(
            cluster_indices,
            n_samples=3,
            min_samples=10,
            seed=42,
        )

    # Check that warning was logged for cluster 2
    assert any("Cluster 2 has only 5 cells" in record.message for record in caplog.records)

    # Verify cluster 2 uses all available cells
    assert len(sampled[2]) == 5


def test_reproducibility_with_seed():
    """Test that same random seed produces same samples."""
    cluster_indices = {
        1: list(range(100)),
        2: list(range(100, 200)),
    }

    sampled1 = sample_cluster_indices(
        cluster_indices,
        n_samples=10,
        min_samples=None,
        seed=42,
    )

    sampled2 = sample_cluster_indices(
        cluster_indices,
        n_samples=10,
        min_samples=None,
        seed=42,
    )

    # Same seed should produce identical samples
    assert sampled1[1] == sampled2[1]
    assert sampled1[2] == sampled2[2]


def test_different_seeds_produce_different_samples():
    """Test that different seeds produce different samples."""
    cluster_indices = {
        1: list(range(100)),
    }

    sampled1 = sample_cluster_indices(
        cluster_indices,
        n_samples=10,
        min_samples=None,
        seed=42,
    )

    sampled2 = sample_cluster_indices(
        cluster_indices,
        n_samples=10,
        min_samples=None,
        seed=123,
    )

    # Different seeds should (very likely) produce different samples
    assert sampled1[1] != sampled2[1]


def test_none_samples_returns_all():
    """Test that n_samples=None returns all cells unchanged."""
    cluster_indices = {
        1: list(range(50)),
        2: list(range(50, 100)),
    }

    sampled = sample_cluster_indices(
        cluster_indices,
        n_samples=None,
        min_samples=None,
        seed=42,
    )

    # Should return all cells unchanged
    assert sampled == cluster_indices


def test_invalid_fraction_raises_error():
    """Test that invalid fraction values raise ValueError."""
    cluster_indices = {1: list(range(10))}

    with pytest.raises(ValueError, match="must be in \\(0, 1\\)"):
        sample_cluster_indices(cluster_indices, n_samples=1.5, min_samples=None, seed=42)

    with pytest.raises(ValueError, match="must be in \\(0, 1\\)"):
        sample_cluster_indices(cluster_indices, n_samples=0.0, min_samples=None, seed=42)

    with pytest.raises(ValueError, match="must be in \\(0, 1\\)"):
        sample_cluster_indices(cluster_indices, n_samples=-0.5, min_samples=None, seed=42)


def test_invalid_fixed_number_raises_error():
    """Test that invalid fixed numbers raise ValueError."""
    cluster_indices = {1: list(range(10))}

    with pytest.raises(ValueError, match="must be positive"):
        sample_cluster_indices(cluster_indices, n_samples=0, min_samples=None, seed=42)

    with pytest.raises(ValueError, match="must be positive"):
        sample_cluster_indices(cluster_indices, n_samples=-5, min_samples=None, seed=42)


def test_empty_cluster():
    """Test handling of empty clusters."""
    cluster_indices = {
        1: list(range(10)),
        2: [],  # Empty cluster
    }

    sampled = sample_cluster_indices(
        cluster_indices,
        n_samples=5,
        min_samples=None,
        seed=42,
    )

    # Cluster 1 should have 5 samples
    assert len(sampled[1]) == 5

    # Cluster 2 should remain empty
    assert len(sampled[2]) == 0


def test_single_cell_cluster():
    """Test sampling from clusters with only one cell."""
    cluster_indices = {
        1: [42],  # Single cell
        2: list(range(100)),
    }

    sampled = sample_cluster_indices(
        cluster_indices,
        n_samples=5,
        min_samples=None,
        seed=42,
    )

    # Cluster 1 can only return its single cell
    assert sampled[1] == [42]

    # Cluster 2 should have 5 samples
    assert len(sampled[2]) == 5
