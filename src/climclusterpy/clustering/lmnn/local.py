"""The two per-cell metric networks and their distance matrices.

* :class:`LocalWeightNetwork` predicts one positive weight per feature for every cell: a
  **diagonal** metric (``lmnn_mode="diagonal"``).
* :class:`LocalMahalanobisMLP` predicts a low-rank factor ``L_i`` of shape ``(d, r)`` for
  every cell, so that ``M_i = L_i L_iᵀ`` also captures how features act together
  (``lmnn_mode="lowrank"``).

Both are trained by :func:`~climclusterpy.clustering.lmnn.lowrank.train_local_mahalanobis_lmnn`.
The distance between two cells averages the metrics of the two cells, so it is symmetric:
``D(i, j)² = ½ [(xᵢ-xⱼ)ᵀ Mᵢ (xᵢ-xⱼ) + (xᵢ-xⱼ)ᵀ Mⱼ (xᵢ-xⱼ)]``, with ``Mᵢ = diag(wᵢ)`` in the
diagonal case.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Added under the square root in the local-Mahalanobis distance, matching the
# implementation the published global cluster sets were produced with. It shifts only
# pairs at (or numerically at) zero distance, the diagonal included, and the
# condensed form used for linkage discards the diagonal. Kept as a named
# constant so a parity comparison can cite one value rather than a literal.
_DIST_EPS = 1e-12


# Alias for backward compatibility and verification scripts that import
# ``LocalWeightMLP`` — the canonical class name is ``LocalWeightNetwork``.
# The alias is defined *after* the class (see below).


class LocalWeightNetwork(nn.Module):
    """
    Neural network that predicts local feature weights from input features.

    Given a feature vector x_i for cell i, predicts a weight vector w_i that
    determines how strongly each feature contributes to distances around that cell.

    Architecture:
        input (n_features) → FC(hidden_dims[0]) → ReLU → Dropout
                           → FC(hidden_dims[1]) → ReLU → Dropout
                           → FC(n_features) → Softplus → L1-normalize

    The output weights are:
    1. Positive (via Softplus activation)
    2. Normalized to sum to 1 (via L1 normalization)

    This ensures interpretable feature importance scores.

    Parameters
    ----------
    n_features : int
        Number of input features
    hidden_dims : list of int
        Sizes of hidden layers (default: [64, 32])
    dropout : float
        Dropout probability (default: 0.1)
    normalize_weights : bool
        If True, L1-normalize output weights to sum to 1 (default: True)

    Examples
    --------
    >>> model = LocalWeightNetwork(n_features=20, hidden_dims=[64, 32])
    >>> x = torch.randn(100, 20)  # 100 cells, 20 features
    >>> w = model(x)  # Shape: (100, 20), positive, sum to 1 per row
    """

    def __init__(
        self,
        n_features: int,
        hidden_dims: list[int] = None,
        dropout: float = 0.1,
        normalize_weights: bool = True,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [64, 32]

        self.n_features = n_features
        self.hidden_dims = hidden_dims
        self.dropout_p = dropout
        self.normalize_weights = normalize_weights

        # Build MLP layers
        layers = []
        in_dim = n_features

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim

        # Output layer (no activation yet)
        layers.append(nn.Linear(in_dim, n_features))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict local weights for input features.

        Parameters
        ----------
        x : torch.Tensor
            Input features, shape (batch_size, n_features)

        Returns
        -------
        w : torch.Tensor
            Local weights, shape (batch_size, n_features)
            Positive and optionally L1-normalized
        """
        # Pass through MLP
        w = self.mlp(x)

        # Apply Softplus to ensure positivity (smooth version of ReLU)
        w = F.softplus(w)

        # Optionally normalize to sum to 1
        if self.normalize_weights:
            w = w / (w.sum(dim=1, keepdim=True) + 1e-8)

        return w


# Alias so that verification scripts can ``from ... import LocalWeightMLP``
LocalWeightMLP = LocalWeightNetwork


class LocalMahalanobisMLP(nn.Module):
    """
    MLP that outputs a cell-specific low-rank Mahalanobis factor L_i,
    such that M_i = L_i @ L_i^T is a local PSD metric matrix.

    Output shape per cell: (d, r) — the low-rank factor L_i.
    Distance between cells i and j uses symmetrized local Mahalanobis:
        D(x_i, x_j) = sqrt((x_i-x_j)^T @ ((M_i + M_j)/2) @ (x_i-x_j))

    This captures cross-feature interactions unlike the diagonal variant,
    at the cost of higher memory (d*r outputs vs d outputs) and compute
    (matrix-vector products vs scalar multiplications in distance computation).

    Args:
        d:    number of input features
        r:    rank of the local Mahalanobis factor (r << d recommended)
              r=1:  rank-1, no interactions
              r=d:  full Mahalanobis (expensive)
              r=8:  recommended default for d=51
        hidden_width_factor: hidden layer width = int(d * factor)
        dropout_rate: dropout probability
    """

    def __init__(
        self,
        d: int,
        r: int = 8,
        hidden_width_factor: float = 2.0,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.d = d
        self.r = r
        hidden = int(d * hidden_width_factor)

        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, d * r),  # output: d*r values, reshaped to (d, r)
        )
        # Initialize output layer with small values to start near identity-like metric
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, d) input features
        Returns:
            L: (batch, d, r) low-rank Mahalanobis factor
               M_i = L[i] @ L[i].T  is (d, d) PSD.
        """
        batch = x.shape[0]
        out = self.net(x)  # (batch, d*r)
        L = out.view(batch, self.d, self.r)  # (batch, d, r)
        return L

    def compute_M(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convenience method: compute M_i = L_i @ L_i^T for each cell.
        Args:
            x: (batch, d).

        Returns
        -------
            M: (batch, d, d) PSD matrices
        """
        L = self.forward(x)  # (batch, d, r)
        M = torch.bmm(L, L.transpose(1, 2))  # (batch, d, d)
        return M


def _symmetrize_in_place(D: np.ndarray, block: int = 2048) -> None:
    """``D = (D + D.T) / 2`` without a second square matrix (finding 3.1).

    The same numbers as the expression (addition is commutative in floating point), one
    block pair at a time: at 67,420 cells the expression held another 18 GB matrix.
    """
    n = D.shape[0]
    for i0 in range(0, n, block):
        i1 = min(i0 + block, n)
        for j0 in range(i0, n, block):
            j1 = min(j0 + block, n)
            mean = (D[i0:i1, j0:j1] + D[j0:j1, i0:i1].T) / 2.0
            D[i0:i1, j0:j1] = mean
            D[j0:j1, i0:i1] = mean.T


def compute_local_distance(
    x_i: torch.Tensor, x_j: torch.Tensor, w_i: torch.Tensor, w_j: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """
    Compute distance between cells with local feature weights.

    Distance formula (symmetrized):
        D(i,j) = sqrt((x_i - x_j)^T * diag((w_i + w_j)/2) * (x_i - x_j))

    This symmetrizes the local weights to ensure D(i,j) = D(j,i).

    Parameters
    ----------
    x_i : torch.Tensor
        Features for cell i, shape (batch_size, n_features)
    x_j : torch.Tensor
        Features for cell j, shape (batch_size, n_features)
    w_i : torch.Tensor
        Local weights for cell i, shape (batch_size, n_features)
    w_j : torch.Tensor
        Local weights for cell j, shape (batch_size, n_features)
    eps : float
        Small constant for numerical stability in sqrt

    Returns
    -------
    dist : torch.Tensor
        Distances, shape (batch_size,)

    Notes
    -----
    The symmetrized weight (w_i + w_j)/2 acts as a diagonal Mahalanobis matrix
    that varies per pair of cells based on their local contexts.
    """
    # Compute difference vector
    diff = x_i - x_j

    # Symmetrize weights (average)
    w_avg = (w_i + w_j) / 2.0

    # Weighted squared difference: (x_i - x_j)^T * diag(w) * (x_i - x_j)
    # = sum_k w_k * (x_i[k] - x_j[k])^2
    weighted_sq_diff = w_avg * (diff**2)

    # Sum over features and take sqrt
    dist = torch.sqrt(weighted_sq_diff.sum(dim=1) + eps)

    return dist


def compute_distance_matrix_local(
    model: LocalWeightNetwork,
    X: np.ndarray,
    device: str = None,
    batch_size: int = 256,
    verbose: bool = False,
) -> np.ndarray:
    """
    Compute pairwise distance matrix using local weights.

    For memory efficiency, processes distances in batches.

    Parameters
    ----------
    model : LocalWeightNetwork
        Trained local weight network
    X : np.ndarray
        Feature matrix, shape (n_cells, n_features)
    device : str
        'cpu', 'cuda', or None for auto-detect (default: None)
    batch_size : int
        Batch size for processing (default: 256)
    verbose : bool
        Print progress (default: False)

    Returns
    -------
    D : np.ndarray
        Symmetric distance matrix, shape (n_cells, n_cells)

    Notes
    -----
    This function computes D[i,j] for all pairs (i,j) using the learned
    local weights. The distance is symmetric: D[i,j] = D[j,i].

    Examples
    --------
    >>> model = LocalWeightNetwork(n_features=20)
    >>> X = np.random.randn(1000, 20)
    >>> D = compute_distance_matrix_local(model, X)
    >>> assert D.shape == (1000, 1000)
    >>> assert np.allclose(D, D.T)  # Check symmetry
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()

    n_cells = X.shape[0]
    D = np.zeros((n_cells, n_cells), dtype=np.float32)

    # Convert to tensor
    X_t = torch.FloatTensor(X).to(device)

    with torch.no_grad():
        # Predict weights for all cells
        if verbose:
            logger.debug("Computing local weights for all cells...")

        weights = []
        for i in range(0, n_cells, batch_size):
            batch = X_t[i : i + batch_size]
            w_batch = model(batch)
            weights.append(w_batch.cpu().numpy())

        weights = np.vstack(weights)
        weights_t = torch.FloatTensor(weights).to(device)

        # Compute distances batch-wise
        if verbose:
            logger.debug("Computing pairwise distances...")

        for i in range(0, n_cells, batch_size):
            i_end = min(i + batch_size, n_cells)
            x_i = X_t[i:i_end]
            w_i = weights_t[i:i_end]

            for j in range(0, n_cells, batch_size):
                j_end = min(j + batch_size, n_cells)
                x_j = X_t[j:j_end]
                w_j = weights_t[j:j_end]

                # Expand for broadcasting
                # x_i: (i_batch, 1, features), x_j: (1, j_batch, features)
                x_i_exp = x_i.unsqueeze(1)
                x_j_exp = x_j.unsqueeze(0)
                w_i_exp = w_i.unsqueeze(1)
                w_j_exp = w_j.unsqueeze(0)

                # Broadcast to (i_batch, j_batch, features)
                x_i_bc = x_i_exp.expand(-1, j_end - j, -1)
                x_j_bc = x_j_exp.expand(i_end - i, -1, -1)
                w_i_bc = w_i_exp.expand(-1, j_end - j, -1)
                w_j_bc = w_j_exp.expand(i_end - i, -1, -1)

                # Flatten for distance computation
                n_pairs = (i_end - i) * (j_end - j)
                x_i_flat = x_i_bc.reshape(n_pairs, -1)
                x_j_flat = x_j_bc.reshape(n_pairs, -1)
                w_i_flat = w_i_bc.reshape(n_pairs, -1)
                w_j_flat = w_j_bc.reshape(n_pairs, -1)

                # Compute distances
                dist = compute_local_distance(x_i_flat, x_j_flat, w_i_flat, w_j_flat)
                dist_matrix = dist.reshape(i_end - i, j_end - j)

                # Store in output matrix
                D[i:i_end, j:j_end] = dist_matrix.cpu().numpy()

            if verbose and (i // batch_size) % 10 == 0:
                progress = (i + batch_size) / n_cells * 100
                logger.debug(f"  Progress: {progress:.1f}%")

    # Ensure symmetry (average with transpose to handle numerical errors)
    _symmetrize_in_place(D)

    if verbose:
        logger.debug(f"Distance matrix computed: {D.shape}")

    return D


# ==================== Mahalanobis Distance Matrix ====================


def compute_local_mahalanobis_distance_matrix(
    X: np.ndarray,
    model: LocalMahalanobisMLP,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """
    Compute full n × n pairwise distance matrix using local Mahalanobis metric.

    D(i,j) = sqrt( ½·[ ‖L_iᵀ(x_i-x_j)‖² + ‖L_jᵀ(x_i-x_j)‖² ] )

    which is the same quantity as ``(x_i-x_j)ᵀ ((M_i+M_j)/2) (x_i-x_j)`` with
    ``M = L Lᵀ``, but evaluated through ``L`` instead of through ``M``. The two
    are algebraically identical and **not** numerically identical in float32,
    and the difference is not negligible at the scale this is used:

    * The ``M``-form sums ``d²`` signed products, so it loses digits by
      cancellation exactly where the learned metric nearly annihilates the
      separation between two cells — i.e. at SHORT distances, which are the
      distances that decide the fine cuts of the dendrogram. It can even return
      a negative quadratic form, which is why it needed a clamp.
    * The ``L``-form sums ``r`` squares per cell and is non-negative by
      construction, so no cancellation is possible.

    Measured against a float64 evaluation, the two forms disagree by ~2.6e-07
    rms on the deployed global metric (67,420 cells, d=25, r=16). The ``M``-form was what this function used until
    v0.3.0 and it is the reason the ported trainer did not reproduce the
    deployed distance matrix bit-for-bit. The ``L``-form is what the
    implementation behind the deployed results has always used, so this is a
    parity fix, not a new choice.

    The ``+ _DIST_EPS`` under the square root matches that same reference
    implementation. It shifts only pairs at (or numerically at) zero distance,
    including the diagonal, which the condensed form used for linkage discards.

    Evaluating through ``L`` is also strictly cheaper: the intermediate is
    ``(batch, inner_batch, r)`` rather than the ``(batch, inner_batch, d, d)``
    symmetrized metric tensor — 33 MB instead of 1.3 GB per block at
    ``batch_size=512``, ``inner_batch=1024``, ``d=25`` — and the per-cell store
    is ``n·d·r`` rather than ``n·d²``.

    Args:
        X:          (n, d) feature matrix, numpy float32
        model:      trained LocalMahalanobisMLP in eval mode
        device:     torch device
        batch_size: number of anchor rows processed per GPU batch

    Returns
    -------
        D: (n, n) symmetric distance matrix, numpy float32
    """
    n, d = X.shape
    r = int(model.r)
    model.eval()
    model.to(device)

    X_tensor = torch.tensor(X, dtype=torch.float32)

    # Step 1: compute all L_i in batches, store on CPU to avoid VRAM OOM. Note
    # this keeps the (d, r) FACTOR, never the (d, d) product -- see the docstring.
    logger.debug("Computing L_i for %d cells (d=%d, r=%d)", n, d, r)
    L_all = np.zeros((n, d, r), dtype=np.float32)

    with torch.no_grad():
        for i in range(0, n, batch_size * 4):
            i_end = min(i + batch_size * 4, n)
            x_batch = X_tensor[i:i_end].to(device)
            L_batch = model(x_batch)  # (batch, d, r)
            L_all[i:i_end] = L_batch.cpu().numpy()
            del x_batch, L_batch
            if device.type == "cuda":
                torch.cuda.empty_cache()

    logger.debug("L_i computed; %.2f GB resident", L_all.nbytes / 1e9)

    # Step 2: compute pairwise distances with double inner-loop
    # to avoid materialising full (b, n, d) tensor.
    logger.debug("Computing %dx%d distance matrix in row batches", n, n)
    D = np.zeros((n, n), dtype=np.float32)
    L_tensor = torch.tensor(L_all, dtype=torch.float32)  # keep on CPU

    inner_batch = 1024  # columns processed at once

    with torch.no_grad():
        for i in range(0, n, batch_size):
            i_end = min(i + batch_size, n)
            b = i_end - i

            xi = X_tensor[i:i_end].to(device)  # (b, d)
            Li = L_tensor[i:i_end].to(device)  # (b, d, r)

            D_row = np.zeros((b, n), dtype=np.float32)

            for j in range(0, n, inner_batch):
                j_end = min(j + inner_batch, n)
                xj = X_tensor[j:j_end].to(device)  # (inner_b, d)
                Lj = L_tensor[j:j_end].to(device)  # (inner_b, d, r)

                diff = xi.unsqueeze(1) - xj.unsqueeze(0)  # (b, inner_b, d)
                # Project each difference through the metric of cell i, then of
                # cell j, and average the two squared r-norms. Both terms are
                # sums of squares, so neither can cancel.
                proj_i = torch.einsum("bmd,bdr->bmr", diff, Li)  # (b, inner_b, r)
                proj_j = torch.einsum("bmd,mdr->bmr", diff, Lj)  # (b, inner_b, r)
                dsq = 0.5 * ((proj_i * proj_i).sum(-1) + (proj_j * proj_j).sum(-1))
                D_row[:, j:j_end] = torch.sqrt(dsq.clamp(min=0.0) + _DIST_EPS).cpu().numpy()

                del xj, Lj, diff, proj_i, proj_j, dsq
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            D[i:i_end] = D_row

            del xi, Li, D_row
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if i % (batch_size * 20) == 0:
                logger.debug("Row %d/%d (%.1f%%)", i, n, 100 * i / n)

    model.cpu()

    # Symmetrise for numerical precision. The row-block and column-block
    # evaluations of one pair differ only in einsum reduction order, so this is
    # a small correction, not a repair of an asymmetric metric.
    _symmetrize_in_place(D)
    logger.debug("Distance matrix complete: shape %s", D.shape)
    return D
