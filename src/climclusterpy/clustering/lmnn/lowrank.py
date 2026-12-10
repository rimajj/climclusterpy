"""Per-cell metric learning: the **low-rank** and the **diagonal** form, one trainer.

``lmnn_mode="lowrank"`` learns a per-cell low-rank factor ``L_i`` of shape ``(d, r)``, giving a
PSD metric ``M_i = L_i L_iᵀ`` that captures cross-feature interaction ("temperature and
precipitation matter *jointly* here") at ``d·r`` outputs per cell. ``lmnn_mode="diagonal"``
learns one positive weight per feature per cell, ``M_i = diag(w_i)``: it can rescale axes but
not rotate them. The two forms share everything else: the same loss (linear hinge on squared
distances), the same adaptive-``k`` target schedule, the same margin scaling and the same
optimiser. Only the network that predicts the metric and the one line that turns its output
into squared distances differ (see :func:`_pairwise_sqdist`).

Distances are symmetrized over the two cells' metrics::

    D(i, j)² = ½ · [ (xᵢ-xⱼ)ᵀ Mᵢ (xᵢ-xⱼ) + (xᵢ-xⱼ)ᵀ Mⱼ (xᵢ-xⱼ) ]

For the low-rank form, ``r`` is a *modelling* choice, not an implementation detail: ``r=1`` admits a
single interaction direction and ``r=d`` is a full local Mahalanobis metric. It
is therefore a named ``rank`` argument all the way up the public API rather than
something smuggled through a kwargs dict -- see :func:`train_local_mahalanobis_lmnn`.

The default, ``DEFAULT_RANK = 16``, is the setting the published results use:
``rank=16`` on ``d=25`` climate and soil features for the global 67,420-cell
grid. It keeps most of the freedom of a full metric while needing about a third
fewer network outputs. On a feature set narrower than 16 the default is lowered
to the number of features (a full local metric), so it works on small inputs
too. A run record should still carry the rank it used; the trainer reports it in
its diagnostics.

Implementation notes
--------------------
The loss is **vectorised over the batch** and never materializes the
``(batch, k, d, d)`` target/impostor metric tensors a naive implementation
needs (~350 MB per batch at ``d=51``, ``batch=512``): distances are computed by
projecting differences through ``L`` and taking squared ``r``-norms, and the
identity regulariser uses ``‖LLᵀ‖_F² = ‖LᵀL‖_F²`` on the ``(r, r)`` Gram matrix.

Target neighbours are the adaptive-``k`` **nearest** same-class cells under the
*current learned* metric, chosen per anchor. Both properties matter and are easy
to get wrong: selecting by array order instead of distance makes the "nearest
neighbour" loss ignore distance entirely, and collapsing ``k`` to the batch
minimum -- as an earlier implementation did to keep tensors rectangular -- drops
every anchor to ``k=1`` as soon as one singleton class lands in the batch,
silently discarding the target neighbours of every other anchor.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from ._seeding import seed_all
from .local import (
    LocalMahalanobisMLP,
    LocalWeightNetwork,
    compute_distance_matrix_local,
    compute_local_mahalanobis_distance_matrix,
)

logger = logging.getLogger(__name__)

__all__ = [
    "METRIC_TYPES",
    "adaptive_k",
    "local_mahalanobis_lmnn_loss",
    "train_local_mahalanobis_lmnn",
]

# Defaults of this trainer when it is called directly. train_lmnn (and so create_clusters and
# cluster_matrix) passes its own batch_size=128, weight_decay=1e-4 and patience=10, so those
# three below apply only to direct calls. Rank 16 on 25 features is the published setting.
DEFAULT_RANK = 16
_DEFAULTS = {
    "alpha": 0.7,
    "delta_scale": 1.0,
    "k_min": 3,
    "k_max": 15,
    "beta": 0.005,
    "lambda_reg": 1e-3,
    "hidden_width_factor": 2.0,
    "dropout_rate": 0.1,
    "batch_size": 512,
    "learning_rate": 1e-3,
    "weight_decay": 1e-3,
}


def adaptive_k(n_same: int, k_min: int, k_max: int, beta: float) -> int:
    """Target-neighbour count for one anchor, scaled to its class size.

    ``k`` grows with the number of same-class cells available so that large
    classes get a neighbourhood proportional to their size, clamped to
    ``[k_min, k_max]``.

    Parameters
    ----------
    n_same : int
        Same-class cells available to this anchor (excluding the anchor).
    k_min, k_max : int
        Clamp bounds.
    beta : float
        Proportionality factor on ``n_same + 1``.

    Returns
    -------
    int
    """
    return int(min(k_max, max(k_min, int(beta * (n_same + 1)))))


METRIC_TYPES = ("lowrank", "diagonal")


def _pairwise_sqdist(
    x: torch.Tensor, L: torch.Tensor, metric_type: str = "lowrank"
) -> torch.Tensor:
    """Symmetrized local squared distances within one batch.

    Parameters
    ----------
    x : torch.Tensor
        ``(b, d)`` batch features.
    L : torch.Tensor
        The per-cell metric parameters: ``(b, d, r)`` low-rank factors (``metric_type="lowrank"``)
        or ``(b, d)`` positive weights (``"diagonal"``).
    metric_type : {"lowrank", "diagonal"}
        Which form ``L`` is.

    Returns
    -------
    torch.Tensor
        ``(b, b)`` squared distances.
    """
    diff = x.unsqueeze(1) - x.unsqueeze(0)  # (b, b, d)
    if metric_type == "diagonal":
        diff2 = diff * diff
        return 0.5 * (torch.einsum("ijd,id->ij", diff2, L) + torch.einsum("ijd,jd->ij", diff2, L))
    # Project each difference through the metric of cell i, then of cell j, and
    # average the two squared r-norms. Never forms an explicit (d, d) matrix.
    proj_i = torch.einsum("ijd,idr->ijr", diff, L)
    proj_j = torch.einsum("ijd,jdr->ijr", diff, L)
    return 0.5 * ((proj_i * proj_i).sum(-1) + (proj_j * proj_j).sum(-1))


def _identity_reg(L: torch.Tensor, d: int, metric_type: str = "lowrank") -> torch.Tensor:
    """Mean ``‖Mᵢ - I‖_F²`` over the batch (low-rank), without building any ``(d, d)`` matrix.

    Uses ``‖LLᵀ‖_F² = ‖LᵀL‖_F²`` and ``tr(M) = ‖L‖_F²``, so the expansion
    ``‖M - I‖_F² = ‖M‖_F² - 2·tr(M) + d`` costs only an ``(r, r)`` Gram matrix.

    Without this term the metric is free to collapse toward zero (making every
    cell equidistant) or explode. The diagonal form has no such term (weights are positive and
    sum to one), so it is zero there.
    """
    if metric_type != "lowrank":
        return torch.zeros((), device=L.device)
    LtL = torch.einsum("bdr,bds->brs", L, L)  # (b, r, r)
    fro_M = (LtL * LtL).sum(dim=(1, 2))
    tr_M = (L * L).sum(dim=(1, 2))
    return (fro_M - 2.0 * tr_M + d).mean()


def local_mahalanobis_lmnn_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    L: torch.Tensor,
    *,
    alpha: float,
    delta: float,
    lambda_reg: float,
    k_min: int,
    k_max: int,
    beta: float,
    metric_type: str = "lowrank",
) -> torch.Tensor:
    """LMNN loss under the per-cell low-rank or diagonal metric.

    ``loss = (1-alpha)·pull + alpha·push + lambda_reg·reg``, where ``pull`` is the
    mean squared distance to each anchor's adaptive-``k`` nearest same-class
    neighbours and ``push`` is the mean hinge
    ``relu(delta + D²(anchor, target) - D²(anchor, impostor))`` over
    different-class cells.

    Parameters
    ----------
    x : torch.Tensor
        ``(b, d)`` batch features.
    y : torch.Tensor
        ``(b,)`` integer supervision labels.
    L : torch.Tensor
        The network's output: ``(b, d, r)`` low-rank factors from
        :class:`~climclusterpy.clustering.lmnn.local.LocalMahalanobisMLP`, or ``(b, d)`` weights
        from :class:`~climclusterpy.clustering.lmnn.local.LocalWeightNetwork`.
    alpha : float
        Weight on the push (margin) term; ``1-alpha`` weights pull.
    delta : float
        Margin, already scaled for dimensionality by the caller.
    lambda_reg : float
        Weight on the identity regulariser (low-rank only; zero for the diagonal form).
    k_min, k_max, beta : see :func:`adaptive_k`.
    metric_type : {"lowrank", "diagonal"}
        Which form ``L`` is.

    Returns
    -------
    torch.Tensor
        Scalar loss.

    Notes
    -----
    A batch in which every cell is its own class has no target neighbours at
    all; that returns the regulariser alone (plus a zero-weighted term that
    keeps ``L`` in the autograd graph) rather than raising, because whether such
    a batch occurs depends on shuffling, not on the caller's configuration.
    """
    b, d = x.shape
    Dsq = _pairwise_sqdist(x, L, metric_type)

    same = y.unsqueeze(0) == y.unsqueeze(1)
    eye = torch.eye(b, dtype=torch.bool, device=x.device)
    same = same & ~eye
    diff = ~same & ~eye

    # Targets: the adaptive-k NEAREST same-class neighbours, per anchor. Masking
    # non-same-class entries to +inf before argsort keeps them out of the top-k.
    big = torch.finfo(Dsq.dtype).max / 4
    order = torch.argsort(Dsq.masked_fill(~same, big), dim=1)
    n_same = same.sum(dim=1)
    target_mask = torch.zeros_like(same)
    for i in range(b):
        ns = int(n_same[i].item())
        if ns == 0:
            continue
        ki = min(adaptive_k(ns, k_min, k_max, beta), ns)
        target_mask[i, order[i, :ki]] = True

    reg = _identity_reg(L, d, metric_type)
    if not bool(target_mask.any()):
        return lambda_reg * reg + 0.0 * Dsq.sum()

    pull = Dsq[target_mask].mean()

    push_total = x.new_zeros(())
    n_terms = 0
    for i in range(b):
        tgt_idx = target_mask[i].nonzero(as_tuple=True)[0]
        imp_idx = diff[i].nonzero(as_tuple=True)[0]
        if tgt_idx.numel() == 0 or imp_idx.numel() == 0:
            continue
        dt = Dsq[i, tgt_idx].unsqueeze(1)  # (k, 1)
        di = Dsq[i, imp_idx].unsqueeze(0)  # (1, m)
        push_total = push_total + torch.clamp(delta + dt - di, min=0.0).mean()
        n_terms += 1
    push = push_total / max(n_terms, 1)

    return (1.0 - alpha) * pull + alpha * push + lambda_reg * reg


def train_local_mahalanobis_lmnn(
    X: np.ndarray,
    y: np.ndarray,
    *,
    metric_type: str = "lowrank",
    rank: int | None = None,
    k_min: int = 3,
    k_max: int = 15,
    beta: float = 0.005,
    alpha: float = 0.7,
    delta_scale: float = 1.0,
    margin_d0: int | None = None,
    lambda_reg: float | None = None,
    hidden_width_factor: float = 2.0,
    dropout_rate: float = 0.1,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-3,
    max_epochs: int = 100,
    patience: int = 25,
    val_split: float = 0.2,
    enable_oversampling: bool = True,
    small_class_threshold: int = 20,
    device: str | None = None,
    seed: int | None = None,
    verbose: bool = False,
) -> tuple[LocalMahalanobisMLP | LocalWeightNetwork, dict]:
    """Train a per-cell metric, low-rank (default) or diagonal.

    Parameters
    ----------
    X : numpy.ndarray
        Standardized feature matrix ``(n_cells, n_features)``.
    y : numpy.ndarray
        Supervision labels ``(n_cells,)``. Must already be contiguous integers
        (the callers in :mod:`~climclusterpy.clustering.lmnn.pipeline` encode
        them); torch casts them with ``LongTensor``.
    metric_type : {"lowrank", "diagonal"}, optional
        The form of the per-cell metric (default ``"lowrank"``). ``"diagonal"`` predicts one
        weight per feature instead of a rank-``r`` factor; everything else is shared.
    rank : int or None, optional
        ``"lowrank"`` only: rank ``r`` of the per-cell factor (``None`` = 16, the published
        setting: ``rank=16`` on 25 features -- see this module's docstring). Must be at
        least 1; a rank above ``n_features`` is lowered to ``n_features`` (a
        full local metric) and logged. Passing it with ``"diagonal"`` raises.
    k_min, k_max, beta : int, int, float, optional
        Adaptive target-neighbour schedule; see :func:`adaptive_k`.
    alpha : float, optional
        Push/pull balance (default 0.7 -- the margin term dominates).
    delta_scale : float, optional
        Margin before dimensional scaling (default 1.0).
    margin_d0 : int or None, optional
        Reference feature count for margin scaling
        ``delta = delta_scale · sqrt(d / d0)``. Defaults to ``n_features``,
        which makes ``delta_scale`` the margin directly. Euclidean distances
        grow with dimensionality, so a fixed margin loses gradient signal as
        the feature count rises.
    lambda_reg : float or None, optional
        Identity-regulariser weight (``None`` = 1e-3). Low-rank only; the diagonal form has no
        such term, so passing it with ``"diagonal"`` raises.
    hidden_width_factor, dropout_rate : float, optional
        Network shape: the hidden width is ``int(d · hidden_width_factor)`` for the low-rank
        network; the diagonal network has two hidden layers of ``max(16, round(d · factor))``
        and half that (at least 8).
    batch_size, learning_rate, weight_decay, max_epochs, patience : optional
        Optimisation settings (AdamW).
    val_split : float, optional
        Validation fraction for early stopping (default 0.2).
    enable_oversampling : bool, optional
        Oversample classes smaller than ``small_class_threshold`` with
        physically-plausible jitter (default True).
    small_class_threshold : int, optional
        See ``enable_oversampling``.
    device : str or None, optional
        ``"cpu"``, ``"cuda"``, or None to auto-detect.
    seed : int or None, optional
        Seed for **every** RNG the trainer draws from -- torch weight init,
        batch shuffling, dropout masks, the oversampling jitter and the
        train/validation split. ``None`` (default) leaves the global RNGs
        untouched, so **training is not reproducible**; pass a seed for any run
        whose numbers you intend to cite. See :func:`._seeding.seed_all`.
    verbose : bool, optional
        Log per-epoch losses.

    Returns
    -------
    model : LocalMahalanobisMLP
        The trained network, restored to its best-validation state.
    diagnostics : dict
        ``train_losses``, ``val_losses``, ``best_epoch``, ``best_val_loss``,
        ``converged``, ``n_epochs``, ``metric_type``, ``rank`` (``None`` for the diagonal form),
        ``delta``, ``seed``.

    Raises
    ------
    ValueError
        If ``X`` is not 2D, if ``y`` is misaligned with ``X``, if ``metric_type`` is unknown,
        if ``rank`` is below 1, or if ``rank`` or ``lambda_reg`` is given with ``"diagonal"``.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.randn(400, 12)
    >>> y = np.random.randint(0, 5, 400)
    >>> model, diag = train_local_mahalanobis_lmnn(
    ...     X, y, rank=4, max_epochs=2, seed=0
    ... )  # doctest: +SKIP
    """
    from sklearn.model_selection import train_test_split

    from ._oversampling import OversamplingDataset

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D (n_cells, n_features); got shape {X.shape}.")
    if y.shape[0] != X.shape[0]:
        raise ValueError(f"labels length ({y.shape[0]}) must match X rows ({X.shape[0]}).")

    if metric_type not in METRIC_TYPES:
        raise ValueError(f"metric_type must be one of {METRIC_TYPES}; got {metric_type!r}.")
    d = X.shape[1]
    if metric_type == "diagonal":
        given = [n for n, v in (("rank", rank), ("lambda_reg", lambda_reg)) if v is not None]
        if given:
            raise ValueError(
                f"{' and '.join(given)} {'applies' if len(given) == 1 else 'apply'} to the "
                "low-rank metric only; the diagonal metric has one weight per feature, so there "
                "is no rank and no identity regulariser."
            )
        lambda_reg = 0.0
        rank = None
    else:
        rank = DEFAULT_RANK if rank is None else int(rank)
        lambda_reg = _DEFAULTS["lambda_reg"] if lambda_reg is None else lambda_reg
    if rank is not None and rank < 1:
        raise ValueError(
            f"rank must be at least 1; got {rank}. rank=1 admits a single interaction "
            f"direction, rank={d} (the number of features) is a full local Mahalanobis "
            "metric; the published setting is 16 on 25 features."
        )
    if rank is not None and rank > d:
        # A factor wider than the feature space adds no freedom (M_i is d x d either
        # way), so lower it instead of refusing: the default then works on narrow inputs.
        logger.debug("rank=%d exceeds the %d features; using full rank (%d) instead.", rank, d, d)
        rank = d
    if k_max < k_min:
        # Before 0.7.0 this was silently changed to k_min + 1 (finding 3.8).
        raise ValueError(f"k_max ({k_max}) must not be smaller than k_min ({k_min}).")
    if margin_d0 is not None and not margin_d0 > 0:
        raise ValueError(f"margin_d0 must be a positive number of features; got {margin_d0!r}.")

    # Seed BEFORE anything stochastic: weight init, shuffling, dropout, jitter
    # and the split all draw from RNGs seeded here.
    if seed is not None:
        seed_all(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)

    d0 = int(margin_d0) if margin_d0 is not None else d
    delta = delta_scale * (d / d0) ** 0.5

    if verbose:
        logger.debug(
            "Training %s local LMNN on %s: %d cells, %d features, %d classes, rank=%s, delta=%.4f",
            metric_type,
            device,
            X.shape[0],
            d,
            len(np.unique(y)),
            rank,
            delta,
        )

    if metric_type == "diagonal":
        h1 = max(16, round(hidden_width_factor * d))
        model = LocalWeightNetwork(
            n_features=d, hidden_dims=[h1, max(8, h1 // 2)], dropout=dropout_rate
        )
    else:
        model = LocalMahalanobisMLP(
            d=d, r=rank, hidden_width_factor=hidden_width_factor, dropout_rate=dropout_rate
        )
    model = model.to(torch_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    _, class_counts = np.unique(y, return_counts=True)
    if class_counts.size < 2:
        raise ValueError(
            "The supervision has one class only, so there is nothing to tell apart and no "
            "distance to learn. Use supervision with at least two classes."
        )
    if class_counts.max() < 2:
        raise ValueError(
            "Every supervision class has a single cell, so no cell has a neighbour of its own "
            "class to be pulled towards. Use fewer, larger classes."
        )
    stratify = y if class_counts.min() >= 2 else None
    n_validation = int(np.ceil(val_split * len(y)))
    if stratify is not None and n_validation < class_counts.size:
        raise ValueError(
            f"The validation share (val_split={val_split:g}, {n_validation} of {len(y)} cells) "
            f"cannot hold one cell of each of the {class_counts.size} supervision classes. Use "
            "fewer classes (supervision_granularity=), or a larger val_split in lmnn_kwargs."
        )
    # random_state is driven by `seed` so that one argument controls every
    # stream; sklearn needs it explicitly because it does not read numpy's
    # global RNG when given an int, and leaving it hard-coded was how the
    # previous trainers ended up only-partly seeded.
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=val_split, random_state=seed, stratify=stratify
    )
    if enable_oversampling:
        os_ds = OversamplingDataset(X_tr, y_tr, small_class_threshold=small_class_threshold)
        X_tr, y_tr = os_ds.X, os_ds.y

    def _loader(Xa, ya, *, shuffle):
        ds = torch.utils.data.TensorDataset(
            torch.tensor(np.asarray(Xa, dtype=np.float32), device=torch_device),
            torch.tensor(np.asarray(ya), dtype=torch.long, device=torch_device),
        )
        return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_dl = _loader(X_tr, y_tr, shuffle=True)
    val_dl = _loader(X_va, y_va, shuffle=False)

    loss_kwargs = dict(
        alpha=alpha,
        delta=delta,
        lambda_reg=lambda_reg,
        k_min=k_min,
        k_max=k_max,
        beta=beta,
        metric_type=metric_type,
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    best_epoch = 0
    patience_ctr = 0
    best_state = None

    for epoch in range(max_epochs):
        model.train()
        run, nb = 0.0, 0
        for bx, by in train_dl:
            # A batch of <4 cells cannot supply both a target and an impostor
            # for any anchor, so its gradient is noise.
            if bx.shape[0] < 4:
                continue
            optimizer.zero_grad()
            loss = local_mahalanobis_lmnn_loss(bx, by, model(bx), **loss_kwargs)
            loss.backward()
            optimizer.step()
            run += float(loss.item())
            nb += 1
        train_losses.append(run / max(nb, 1))

        model.eval()
        vrun, vnb = 0.0, 0
        with torch.no_grad():
            for bx, by in val_dl:
                if bx.shape[0] < 4:
                    continue
                vrun += float(local_mahalanobis_lmnn_loss(bx, by, model(bx), **loss_kwargs).item())
                vnb += 1
        avg_val = vrun / max(vnb, 1)
        val_losses.append(avg_val)

        if verbose and (epoch % 10 == 0 or epoch == max_epochs - 1):
            logger.debug(
                "Epoch %d/%d | train %.4f | val %.4f",
                epoch + 1,
                max_epochs,
                train_losses[-1],
                avg_val,
            )

        if avg_val < best_val - 1e-6:
            best_val, best_epoch, patience_ctr = avg_val, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                if verbose:
                    logger.debug("Early stopping at epoch %d (best %d)", epoch + 1, best_epoch + 1)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(torch_device)
    if val_losses and not np.any(np.asarray(val_losses, dtype=float)):
        import warnings

        warnings.warn(
            "The validation loss was 0 in every epoch: the validation share holds too few "
            f"cells ({len(y_va)}) to form a batch with neighbours, so early stopping had "
            "nothing to go by and the model of the first epoch is returned. Use more cells or "
            "a larger val_split in lmnn_kwargs.",
            UserWarning,
            stacklevel=2,
        )

    diagnostics = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        # True when the validation loss stopped improving (early stopping ended the training),
        # False when it ran into max_epochs.
        "converged": patience_ctr >= patience,
        "n_epochs": len(train_losses),
        "metric_type": metric_type,
        "rank": rank,
        "delta": delta,
        "seed": seed,
    }
    if verbose:
        logger.debug("Training complete. Best val loss %.4f at epoch %d", best_val, best_epoch + 1)
    return model, diagnostics


def make_distance_fn(
    model: LocalMahalanobisMLP | LocalWeightNetwork,
    device: str | None = None,
    batch_size: int = 512,
):
    """Return ``distance_fn(X) -> D`` for a trained low-rank or diagonal model.

    :func:`~climclusterpy.clustering.lmnn.train.train_lmnn` returns the same
    ``(model, distance_fn, diagnostics)`` shape for every per-cell mode.
    """
    torch_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    def distance_fn(X_new: np.ndarray) -> np.ndarray:
        model.eval()
        if isinstance(model, LocalWeightNetwork):
            return compute_distance_matrix_local(
                model, np.asarray(X_new, dtype=np.float32), device=str(torch_device), batch_size=256
            )
        return compute_local_mahalanobis_distance_matrix(
            np.asarray(X_new, dtype=np.float32),
            model,
            device=torch_device,
            batch_size=batch_size,
        )

    return distance_fn
