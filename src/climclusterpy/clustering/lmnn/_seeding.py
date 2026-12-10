"""Reproducibility helper for the torch-backed LMNN trainers.

Why this module exists
----------------------
The per-cell (low-rank and diagonal) trainers are **stochastic**, and until v0.3.0 no
combination of public arguments could pin them down. ``random_state`` reached
only :func:`sklearn.model_selection.train_test_split`; three further sources of
randomness drew from *global* RNGs that the library never seeded:

1. the metric network's weight initialization (``torch``),
2. ``DataLoader(shuffle=True)`` batch order (``torch``),
3. ``nn.Dropout`` masks on every training forward pass (``torch``),

plus the small-class jittering in
:class:`~climclusterpy.clustering.lmnn._oversampling.OversamplingDataset` (``numpy``).

The measured consequence, on real data, was two runs of one configuration on
identical inputs differing by up to 0.086 combined reconstruction skill --
larger than several effects that had already been reported as results. A metric
learner that cannot reproduce its own training on request cannot support a
published number, so :func:`seed_all` seeds every stream the trainers touch and
the trainers thread a single ``seed`` argument down to it.

This module deliberately imports ``torch`` at call time, not import time, so the
light core stays installable without the ``[lmnn]`` extra.
"""

from __future__ import annotations

import random

import numpy as np

__all__ = ["seed_all"]


def seed_all(seed: int) -> None:
    """Seed every RNG the LMNN trainers draw from.

    Seeds Python's :mod:`random`, NumPy's legacy global RNG (which scikit-learn
    and the oversampling jitter consume) and torch's global CPU **and** CUDA
    generators.

    Parameters
    ----------
    seed : int
        The seed. Callers pass the same value they record in provenance.

    Notes
    -----
    This does **not** enable deterministic cuDNN kernels. Seeding alone makes a
    run reproducible on the same device and library versions, which is the
    guarantee the trainers document; bit-identity across devices would also
    require ``torch.use_deterministic_algorithms(True)`` and carries a
    substantial slowdown, so it is left to the caller.

    Examples
    --------
    >>> seed_all(42)
    """
    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
