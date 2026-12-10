"""
Utilities for sampling cells within clusters for timeseries computation.

Supports:
- Fixed number sampling (n_samples as int)
- Fractional sampling (n_samples as float between 0 and 1)
- Minimum sample enforcement with warnings
- Reproducible sampling via random seed
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def sample_cluster_indices(
    cluster_to_indices: dict[int, list],
    n_samples: int | float | None = None,
    min_samples: int | None = None,
    seed: int | None = None,
) -> dict[int, list]:
    """
    Sample indices within each cluster according to sampling configuration.

    Args:
        cluster_to_indices: Dictionary mapping cluster_id -> list of indices (can be any hashable type)
        n_samples: Number of samples per cluster:
            - If int: fixed number of samples
            - If float in (0, 1): fraction of available cells
            - If None: use all cells (no sampling)
        min_samples: Minimum number of samples per cluster (None to disable)
            - If cluster has fewer cells than min_samples, use all and warn
        seed: Random seed for reproducibility (None for non-deterministic)

    Returns
    -------
        Dictionary mapping cluster_id -> sampled list of indices

    Raises
    ------
        ValueError: If n_samples is invalid (e.g., float not in (0,1), negative int)
    """
    # Validate n_samples
    if n_samples is not None:
        if isinstance(n_samples, float):
            if not (0 < n_samples < 1):
                raise ValueError(f"n_samples as float must be in (0, 1), got {n_samples}")
        elif isinstance(n_samples, int):
            if n_samples <= 0:
                raise ValueError(f"n_samples as int must be positive, got {n_samples}")
        else:
            raise ValueError(f"n_samples must be int, float, or None, got {type(n_samples)}")

    if min_samples is not None and min_samples < 1:
        raise ValueError(f"min_samples must be >= 1 or None, got {min_samples}")

    # If no sampling requested, return original
    if n_samples is None:
        return cluster_to_indices

    # Set up random state
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()

    sampled_indices: dict[int, list] = {}
    clusters_below_min: list[int] = []

    for cluster_id, indices in cluster_to_indices.items():
        n_available = len(indices)

        # Compute target sample size
        if isinstance(n_samples, float):
            # Fractional sampling
            n_target = max(1, int(np.ceil(n_available * n_samples)))
        else:
            # Fixed sampling
            n_target = n_samples

        # Enforce minimum (if specified)
        if min_samples is not None and n_target < min_samples:
            n_target = min_samples

        # Cap at available
        if n_target >= n_available:
            # Use all cells
            sampled_indices[cluster_id] = indices
            if min_samples is not None and n_available < min_samples:
                clusters_below_min.append(cluster_id)
        else:
            # Sample without replacement
            sampled_idx = rng.choice(len(indices), size=n_target, replace=False)
            sampled_indices[cluster_id] = [indices[i] for i in sampled_idx]

    # Emit warning for clusters below minimum
    if clusters_below_min:
        cluster_sizes = {cid: len(cluster_to_indices[cid]) for cid in clusters_below_min}
        for cid in clusters_below_min:
            logger.warning(
                f"Cluster {cid} has only {cluster_sizes[cid]} cells, which is less than min_samples={min_samples}. "
                f"Using all available cells."
            )

    # Log summary
    if n_samples is not None:
        total_before = sum(len(v) for v in cluster_to_indices.values())
        total_after = sum(len(v) for v in sampled_indices.values())
        logger.debug(
            f"Sampling: reduced from {total_before} total cells to {total_after} "
            f"(n_samples={n_samples}, min_samples={min_samples})"
        )

    return sampled_indices
