"""Pick the one cell that best stands for a whole cluster.

The reduced grid runs the vegetation model on a single cell per cluster, so *which*
cell is chosen decides how well the cluster's simulated vegetation represents its
members. Two rules:

* **medoid** — the member with the smallest total distance to the other members,
  measured in the *learned* metric. Available whenever an LMNN distance matrix
  exists, and the rule the paper's reconstruction skill is computed with.
* **nearest-to-centroid** — the member closest to the cluster mean in feature
  space (see :mod:`climclusterpy.timeseries.representative`). The only option
  under plain Euclidean clustering, where there is no learned metric.

The medoid is preferred when available because it is an *actual member* chosen
under the same geometry the clustering used, whereas a centroid is a synthetic
point whose nearest member can sit off to one side of an elongated cluster.
"""

from __future__ import annotations

import numpy as np

__all__ = ["select_medoids"]

#: Rows of a cluster read at once from a condensed matrix (bounds the memory of one step).
_ROWS = 256


def select_medoids(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
    candidates: np.ndarray | None = None,
) -> dict[int, int]:
    """Return the medoid row index of every cluster.

    Parameters
    ----------
    distance_matrix : numpy.ndarray or CondensedDistances
        Square pairwise distance matrix, shape ``(n_cells, n_cells)``, in the same
        row order as ``labels``, or the same matrix in the condensed form
        :func:`~climclusterpy.create_clusters` keeps internally. Typically the LMNN distance matrix from
        :func:`climclusterpy.clustering.lmnn.pipeline.run_lmnn_clustering` called
        with ``return_distance_matrix=True``.
    labels : numpy.ndarray
        Cluster label per cell, shape ``(n_cells,)``.
    candidates : numpy.ndarray of bool, optional
        Which cells may be chosen, shape ``(n_cells,)``. The sum of distances still runs
        over all members of the cluster; only the choice is restricted. A cluster without
        any candidate is treated as if all its members were candidates.

    Returns
    -------
    dict
        ``{cluster_label: row_index}`` — for each cluster, the index of the member
        minimizing the sum of distances to the other members of that cluster.
        Single-member clusters map to their only member.

    Raises
    ------
    ValueError
        If ``distance_matrix`` is not square or its size disagrees with ``labels``.

    Examples
    --------
    >>> import numpy as np
    >>> D = np.array([[0.0, 1.0, 9.0], [1.0, 0.0, 8.0], [9.0, 8.0, 0.0]])
    >>> select_medoids(D, np.array([1, 1, 2]))
    {1: 0, 2: 2}
    """
    # A CondensedDistances (the form create_clusters keeps) is read in row blocks; any other
    # matrix is used as an array. Both give the same row sums: each is the float sum of the
    # same row of values.
    condensed = hasattr(distance_matrix, "submatrix")
    D = distance_matrix if condensed else np.asarray(distance_matrix)
    y = np.asarray(labels).reshape(-1)

    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"distance_matrix must be square (n_cells, n_cells); got shape {D.shape}.")
    if D.shape[0] != y.shape[0]:
        raise ValueError(
            f"distance_matrix has {D.shape[0]} rows but labels has {y.shape[0]} entries. "
            "The matrix must be in the same cell order as the labels."
        )

    allowed = None if candidates is None else np.asarray(candidates, dtype=bool).reshape(-1)
    if allowed is not None and allowed.shape[0] != y.shape[0]:
        raise ValueError(f"candidates has {allowed.shape[0]} entries but labels has {y.shape[0]}.")

    medoids: dict[int, int] = {}
    for label in np.unique(y):
        members = np.flatnonzero(y == label)
        if members.size == 1:
            medoids[int(label)] = int(members[0])
            continue
        # Row sums restricted to the cluster: the member closest to all the others.
        if condensed:
            sums = np.concatenate(
                [
                    D.submatrix(members[a : a + _ROWS], members).sum(axis=1)
                    for a in range(0, members.size, _ROWS)
                ]
            )
        else:
            within = D[np.ix_(members, members)]
            sums = within.sum(axis=1)
        if allowed is not None and allowed[members].any():
            sums = np.where(allowed[members], sums, np.inf)
        medoids[int(label)] = int(members[int(np.argmin(sums))])
    return medoids
