"""One linear LMNN metric for the whole grid (``lmnn_mode="global"``), trained in PyTorch.

Large-Margin Nearest-Neighbour (LMNN) metric learning looks for a linear map ``L`` such that,
after transforming the features with ``x -> L x``, every cell's nearest *same-class* cells (its
"target neighbours") are close, and cells of other classes stay at least a fixed margin farther
away than those target neighbours. The learned squared distance is

    d(i, j)² = ‖L (xᵢ - xⱼ)‖² = (xᵢ - xⱼ)ᵀ M (xᵢ - xⱼ),   with M = LᵀL,

so ``M`` is positive semi-definite by construction and clustering on ``X @ L.T`` with ordinary
Euclidean distance is clustering under the learned metric.

The objective is the standard one (Weinberger & Saul, 2009)::

    loss(L) = (1 - μ) · Σ_{i, j ∈ targets(i)} d(i, j)²
            +      μ  · Σ_{i, j ∈ targets(i), l : yₗ ≠ yᵢ} [ margin + d(i, j)² - d(i, l)² ]₊

The first ("pull") term draws target neighbours in; the second ("push") term is a hinge that is
non-zero only for an *impostor* ``l`` -- a cell of another class that sits inside the margin
around one of ``i``'s target neighbours.

How this scales to tens of thousands of cells
---------------------------------------------
A literal implementation of the push term looks at every (anchor, target, other-class cell)
triplet, which is ``n² · k`` terms and an ``n x n`` distance matrix. Two facts make that
unnecessary:

* **Target neighbours are fixed.** As in the original method they are each cell's ``k`` nearest
  same-class cells in the *input* space, found once with a nearest-neighbour search per class.
* **Only nearby cells can be impostors.** The hinge is zero for any cell farther away than the
  farthest target neighbour plus the margin, so each cell only needs a short list of its
  ``n_candidates`` nearest *differently labelled* cells under the *current* metric. That list is
  rebuilt every ``refresh_every`` iterations by an exact search in the transformed space, done a
  block of cells at a time so that only a ``block x n`` slice of distances exists at once.

The gradient of the full objective is then accumulated over chunks of anchor cells, so memory
stays at ``O(chunk_size · k · n_candidates)`` regardless of the grid size. The candidate list
leaves out an impostor only when a cell has more than ``n_candidates`` of them inside its margin;
the trainer reports how often that happened (``diagnostics["impostor_lists_truncated"]``).

Determinism
-----------
Nothing in the training draws random numbers: the start point is the identity (full rank) or the
leading principal axes (reduced rank), every iteration uses the gradient of the whole objective
rather than a random mini-batch, and nearest-neighbour searches are exact. Two runs on the same
inputs, machine and library versions therefore give the same ``L``. ``seed`` is still accepted,
recorded and applied to the global random number generators, so that every metric-learning mode
takes the same arguments.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from ._seeding import seed_all

logger = logging.getLogger(__name__)

#: How many pairwise distances the impostor search holds at once (2**25 doubles = 256 MiB).
_SEARCH_BLOCK_ELEMENTS = 2**25

__all__ = ["train_global_lmnn"]


def _resolve_rank(rank: int | None, n_features: int) -> int:
    """Turn the requested rank into the number of rows of ``L``.

    ``None`` means full rank. A rank above the number of features cannot add anything (the
    metric ``M = LᵀL`` is at most ``n_features`` wide), so it is lowered to ``n_features``
    rather than refused: the package default then works on small feature sets too.
    """
    if rank is None:
        return n_features
    rank = int(rank)
    if rank < 1:
        raise ValueError(
            f"rank must be at least 1; got {rank}. rank=1 projects onto a single direction, "
            f"rank=None (or {n_features}, the number of features) keeps every direction."
        )
    if rank > n_features:
        logger.debug(
            "[LMNN] rank=%d exceeds the %d features; using full rank (%d) instead.",
            rank,
            n_features,
            n_features,
        )
        return n_features
    return rank


def _target_neighbours(X: np.ndarray, y: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's ``k`` nearest same-class cells in the input space, as (anchor, target) pairs.

    A class with fewer than ``k + 1`` members gives each of its cells every other member as a
    target; a class of one cell gives none (it still serves as an impostor for other classes).

    Returns
    -------
    anchors, targets : numpy.ndarray
        Index arrays of equal length, sorted by anchor so the trainer can process anchors in
        contiguous chunks.
    """
    anchors, targets = [], []
    for cls in np.unique(y):
        members = np.flatnonzero(y == cls)
        n_c = members.size
        if n_c < 2:
            continue
        k_c = min(k, n_c - 1)
        _, idx = NearestNeighbors(n_neighbors=k_c + 1).fit(X[members]).kneighbors(X[members])
        # The query point normally comes back as its own nearest neighbour; drop it. With
        # duplicate rows it may be outranked by an identical twin and not appear at all, in
        # which case the farthest of the k_c + 1 is the one to drop.
        keep = idx != np.arange(n_c)[:, None]
        keep[keep.all(axis=1), -1] = False
        local = idx[keep].reshape(n_c, k_c)
        anchors.append(np.repeat(members, k_c))
        targets.append(members[local].ravel())
    if not anchors:
        raise ValueError(
            "Global LMNN needs at least one class with two or more cells to define target "
            "neighbours; every supervision class here has a single cell."
        )
    anchors = np.concatenate(anchors)
    targets = np.concatenate(targets)
    order = np.argsort(anchors, kind="stable")
    return anchors[order], targets[order]


def _impostor_candidates(
    Z: np.ndarray, y: np.ndarray, n_candidates: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each cell's nearest differently labelled cells under the current metric.

    An exact search: for a block of cells at a time, squared distances to every cell are
    computed, same-class cells are excluded, and the ``n_candidates`` smallest are kept. A
    tree-based nearest-neighbour search cannot exclude a cell's own class, and once training
    has pulled each class together a cell's nearest neighbours of *any* class are all its own,
    so filtering them afterwards would find almost no impostors.

    Parameters
    ----------
    Z : numpy.ndarray
        The features in the current metric space, ``X @ L.T``.
    y : numpy.ndarray
        Integer class labels.
    n_candidates : int
        How many nearest differently labelled cells to keep per cell.

    Returns
    -------
    idx : numpy.ndarray
        ``(n, m)`` indices of differently labelled cells, nearest first, with
        ``m = min(n_candidates, n - 1)``. Where fewer than ``m`` such cells exist the row is
        padded with the cell's own index.
    valid : numpy.ndarray
        ``(n, m)`` boolean mask, False on the padding.
    dist_sq : numpy.ndarray
        ``(n, m)`` squared distances to the listed cells (``inf`` on the padding).
    """
    n = Z.shape[0]
    m = min(int(n_candidates), n - 1)
    Zt = torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float64))
    yt = torch.from_numpy(np.asarray(y))
    sq = (Zt * Zt).sum(dim=1)
    rows = max(1, _SEARCH_BLOCK_ELEMENTS // n)
    idx = np.empty((n, m), dtype=np.int64)
    dist_sq = np.empty((n, m), dtype=np.float64)
    for s in range(0, n, rows):
        e = min(s + rows, n)
        d2 = sq[s:e, None] + sq[None, :] - 2.0 * (Zt[s:e] @ Zt.T)
        d2.clamp_(min=0.0)
        d2[yt[s:e, None] == yt[None, :]] = float("inf")
        vals, ind = torch.topk(d2, m, dim=1, largest=False, sorted=True)
        idx[s:e], dist_sq[s:e] = ind.numpy(), vals.numpy()
    valid = np.isfinite(dist_sq)
    idx = np.where(valid, idx, np.arange(n)[:, None])
    return idx, valid, dist_sq


def _initial_transform(X: np.ndarray, rank: int) -> np.ndarray:
    """Starting point for ``L``: the identity, or the leading principal axes at reduced rank.

    Starting from Euclidean distance (or its best ``rank``-dimensional approximation) means the
    target neighbours, which were chosen under Euclidean distance, are already close at the
    start, and training only has to correct what the supervision labels disagree with.
    """
    d = X.shape[1]
    if rank == d:
        return np.eye(d)
    _, _, vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    axes = vt[:rank]
    # An axis and its negative are the same direction; pick the sign that makes the largest
    # loading positive, so the start point does not depend on the linear-algebra library.
    flip = np.sign(axes[np.arange(rank), np.abs(axes).argmax(axis=1)])
    return axes * flip[:, None]


def train_global_lmnn(
    X: np.ndarray,
    y: np.ndarray,
    *,
    k: int = 5,
    rank: int | None = None,
    margin: float = 1.0,
    push_weight: float = 0.5,
    learning_rate: float = 1e-2,
    max_iter: int = 1000,
    tol: float = 1e-7,
    n_candidates: int = 50,
    refresh_every: int = 10,
    chunk_size: int = 2048,
    seed: int | None = None,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Learn one linear LMNN metric for all cells.

    Parameters
    ----------
    X : numpy.ndarray
        Standardized feature matrix ``(n_cells, n_features)``.
    y : numpy.ndarray
        Supervision labels ``(n_cells,)``, any hashable values. At least two classes.
    k : int, optional
        Target neighbours per cell (default 5): its ``k`` nearest same-class cells in the input
        space. Lowered per class for classes with ``k`` or fewer cells.
    rank : int or None, optional
        Number of rows of ``L``, i.e. the dimension of the space the cells are clustered in.
        ``None`` (default) is full rank, ``n_features``. A value above ``n_features`` is
        lowered to ``n_features``.
    margin : float, optional
        How much farther (in squared learned distance) a differently labelled cell must be than
        each target neighbour (default 1.0).
    push_weight : float, optional
        Weight ``μ`` of the push term, between 0 and 1; the pull term gets ``1 - μ``
        (default 0.5, the usual LMNN setting).
    learning_rate : float, optional
        Adam step size for the entries of ``L`` (default 1e-2).
    max_iter : int, optional
        Maximum number of full-gradient iterations (default 1000).
    tol : float, optional
        Stop when the loss changes by less than this fraction between two iterations
        (default 1e-7).
    n_candidates : int, optional
        Nearest differently labelled cells kept per cell as impostor candidates (default 50).
    refresh_every : int, optional
        Rebuild the impostor candidate lists every this many iterations (default 10), since
        the metric, and so who is near whom, changes as ``L`` is learned.
    chunk_size : int, optional
        Anchor cells per gradient chunk (default 2048). Changes memory use only, not the result
        beyond floating-point rounding.
    seed : int or None, optional
        Seeds the global random number generators. Training itself has no random component, so
        the result is reproducible either way; the seed is recorded in the diagnostics.
    verbose : bool, optional
        Log progress.

    Returns
    -------
    L : numpy.ndarray
        The learned linear map, shape ``(rank, n_features)``.
    M : numpy.ndarray
        The Mahalanobis matrix ``L.T @ L``, shape ``(n_features, n_features)``.
    diagnostics : dict
        ``metric_type`` (``"global"``), ``k``, ``rank``, ``n_features``, ``n_samples``,
        ``n_classes``, ``n_target_pairs``, ``train_losses``, ``n_iter``, ``converged``,
        ``impostor_lists_truncated`` (fraction of cells whose candidate list may have missed an
        impostor at the last refresh), ``seed``.

    Raises
    ------
    ValueError
        If ``X`` is not a finite 2-D array, ``y`` is misaligned, there are fewer than two
        classes, no class has two cells, or an option is out of range.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 6))
    >>> y = (X[:, 0] > 0).astype(int)
    >>> L, M, diag = train_global_lmnn(X, y, rank=3, max_iter=50)  # doctest: +SKIP
    >>> L.shape  # doctest: +SKIP
    (3, 6)
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D (n_cells, n_features); got shape {X.shape}.")
    if y.shape[0] != X.shape[0]:
        raise ValueError(f"labels length ({y.shape[0]}) must match X rows ({X.shape[0]}).")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values; impute or drop those cells first.")
    if int(k) < 1:
        raise ValueError(f"k must be at least 1; got {k}.")
    if not 0.0 <= push_weight <= 1.0:
        raise ValueError(f"push_weight must lie in [0, 1]; got {push_weight}.")
    if margin <= 0 or learning_rate <= 0:
        raise ValueError("margin and learning_rate must be positive.")
    if int(max_iter) < 1 or int(n_candidates) < 1 or int(refresh_every) < 1 or chunk_size < 1:
        raise ValueError("max_iter, n_candidates, refresh_every and chunk_size must be >= 1.")

    classes, y_int = np.unique(y, return_inverse=True)
    if classes.size < 2:
        raise ValueError(
            "Global LMNN needs at least two supervision classes: with one class there is "
            "nothing to separate, so no metric can be learned."
        )
    n, d = X.shape
    k = int(k)
    rank = _resolve_rank(rank, d)

    if seed is not None:
        seed_all(seed)

    anchors, targets = _target_neighbours(X, y_int, k)
    n_pairs = anchors.size
    # Pair positions where each chunk of anchors starts, so a chunk's pairs are one slice.
    chunk_starts = np.arange(0, n, chunk_size)
    pair_bounds = np.searchsorted(anchors, np.append(chunk_starts, n))

    if verbose:
        logger.debug(
            "[LMNN] Training global LMNN: %d cells, %d features, %d classes, k=%d, rank=%d, "
            "%d target pairs",
            n,
            d,
            classes.size,
            k,
            rank,
            n_pairs,
        )

    Xt = torch.from_numpy(X)
    anchors_t = torch.from_numpy(anchors)
    targets_t = torch.from_numpy(targets)
    L = torch.tensor(_initial_transform(X, rank), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([L], lr=learning_rate)

    losses: list[float] = []
    converged = False
    truncated = 0.0
    n_iter = 0
    for it in range(int(max_iter)):
        if it % int(refresh_every) == 0:
            with torch.no_grad():
                Z_now = (Xt @ L.T).numpy()
            imp_idx, imp_valid, imp_sq = _impostor_candidates(Z_now, y_int, int(n_candidates))
            imp_idx_t = torch.from_numpy(imp_idx)
            imp_valid_t = torch.from_numpy(imp_valid.astype(np.float64))
            # A full list whose farthest entry is still inside the margin of the farthest
            # target neighbour may have left out further impostors.
            if imp_idx.shape[1] > 0:
                target_sq = ((Z_now[anchors] - Z_now[targets]) ** 2).sum(axis=1)
                reach = np.zeros(n)
                np.maximum.at(reach, anchors, target_sq + margin)
                truncated = float(np.mean(imp_valid[:, -1] & (imp_sq[:, -1] < reach)))
            else:
                truncated = 0.0

        optimizer.zero_grad()
        # Project every cell once. Each chunk then differentiates its share of the loss with
        # respect to a detached copy of the projection, and the summed gradient is passed
        # back through the projection to L in a single step. This gives the exact gradient
        # of the whole objective while only one chunk's intermediate tensors are alive.
        Z_full = Xt @ L.T
        Z = Z_full.detach().requires_grad_(True)
        total = 0.0
        for c, a0 in enumerate(chunk_starts):
            p0, p1 = pair_bounds[c], pair_bounds[c + 1]
            if p0 == p1:
                continue
            a, t = anchors_t[p0:p1], targets_t[p0:p1]
            d_target = ((Z[a] - Z[t]) ** 2).sum(dim=1)
            loss = (1.0 - push_weight) * d_target.sum()
            if imp_idx_t.shape[1] > 0:
                a1 = min(a0 + chunk_size, n)
                za = Z[a0:a1]
                d_imp = ((za.unsqueeze(1) - Z[imp_idx_t[a0:a1]]) ** 2).sum(dim=2)
                rows = a - a0
                hinge = torch.relu(margin + d_target.unsqueeze(1) - d_imp[rows])
                loss = loss + push_weight * (hinge * imp_valid_t[a0:a1][rows]).sum()
            # Normalised by the number of target pairs so the step size does not depend on
            # the grid size.
            loss = loss / n_pairs
            loss.backward()
            total += float(loss.detach())
        Z_full.backward(Z.grad)
        optimizer.step()
        losses.append(total)
        n_iter = it + 1

        if verbose and (it % 50 == 0 or it == int(max_iter) - 1):
            logger.debug("[LMNN] iter %d  loss %.6f", it, total)
        if it > 0 and abs(losses[-2] - total) <= tol * max(abs(losses[-2]), 1e-12):
            converged = True
            break

    L_np = L.detach().numpy().copy()
    M = L_np.T @ L_np
    diagnostics = {
        "metric_type": "global",
        "k": k,
        "rank": rank,
        "n_features": d,
        "n_samples": n,
        "n_classes": int(classes.size),
        "n_target_pairs": int(n_pairs),
        "train_losses": losses,
        "n_iter": n_iter,
        "converged": converged,
        "impostor_lists_truncated": truncated,
        "seed": seed,
    }
    if verbose:
        logger.debug(
            "[LMNN] Global LMNN done after %d iterations (converged=%s), final loss %.6f",
            n_iter,
            converged,
            losses[-1],
        )
    return L_np, M, diagnostics
