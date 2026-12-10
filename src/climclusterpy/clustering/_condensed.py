"""A learned distance matrix held once, in the form SciPy's linkage reads (finding 3.1).

At 67,420 cells the square float32 matrix is 18.2 GB. The former route kept it alive while
SciPy's linkage ran on a float32 condensed copy (9.1 GB), which SciPy converted to float64
(18.2 GB) and copied again inside its clustering (18.2 GB). Measured at 30,000 cells the
peak was 10.8 GB, which scales to about 55 GB at 67,420 cells.

Here the float64 condensed vector is written straight from the square matrix, row by row, so
SciPy needs no conversion; the square matrix can then be dropped before the linkage runs, and
the medoids are read from the condensed vector. Peak: the condensed vector and SciPy's copy,
about 36 GB at 67,420 cells (measured at 30,000 cells: 7.4 GB). Every number is the same as before: float32 to float64 is exact,
and the square matrix is exactly symmetric (it is symmetrised in place), so the upper triangle
holds every value.
"""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["CondensedDistances", "condensed_float64", "distance_memory_bytes"]


def condensed_float64(D: np.ndarray) -> np.ndarray:
    """``squareform(D, checks=False).astype(float64)`` without the float32 intermediate."""
    D = np.asarray(D)
    n = D.shape[0]
    out = np.empty(n * (n - 1) // 2, dtype=np.float64)
    k = 0
    for i in range(n - 1):
        m = n - i - 1
        out[k : k + m] = D[i, i + 1 :]
        k += m
    return out


class CondensedDistances:
    """A symmetric ``(n, n)`` distance matrix kept as its float64 condensed upper triangle.

    ``condensed`` is what :func:`scipy.cluster.hierarchy.linkage` reads; ``diagonal`` keeps the
    matrix's own diagonal (a learned metric gives ``sqrt(eps)``, not 0) and ``dtype`` the type
    of the square matrix, so that :meth:`submatrix` returns exactly the values of
    ``D[np.ix_(rows, cols)]``.
    """

    def __init__(self, condensed: np.ndarray, diagonal: np.ndarray, dtype=np.float32):
        self.condensed = condensed
        self.diagonal = np.asarray(diagonal)
        self.dtype = np.dtype(dtype)
        n = self.diagonal.shape[0]
        if condensed.shape[0] != n * (n - 1) // 2:
            raise ValueError("condensed and diagonal describe matrices of different sizes")
        self.shape = (n, n)
        self.ndim = 2

    @classmethod
    def from_square(cls, D: np.ndarray) -> CondensedDistances:
        D = np.asarray(D)
        return cls(condensed_float64(D), np.diagonal(D).copy(), D.dtype)

    @property
    def nbytes(self) -> int:
        return int(self.condensed.nbytes + self.diagonal.nbytes)

    def submatrix(self, rows, cols) -> np.ndarray:
        """``D[np.ix_(rows, cols)]`` in the matrix's own type, exactly."""
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        n = self.shape[0]
        i = rows[:, None]
        j = cols[None, :]
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        off = lo != hi
        k = n * lo - lo * (lo + 1) // 2 + (hi - lo - 1)
        out = np.empty((rows.size, cols.size), dtype=self.dtype)
        out[off] = self.condensed[k[off]].astype(self.dtype)
        on = ~off
        out[on] = self.diagonal[np.broadcast_to(i, on.shape)[on]]
        return out


def distance_memory_bytes(n_cells: int, *, keep_square: bool = False) -> int:
    """Peak bytes of a per-cell distance matrix and its linkage on ``n_cells`` cells.

    The square float32 matrix and the float64 condensed vector exist together while the
    vector is written; then SciPy copies the vector while it clusters. With ``keep_square``
    (``cluster_matrix(return_distance_matrix=True)``) the square matrix is kept throughout.
    """
    n = int(n_cells)
    square = 4 * n * n
    condensed = 8 * (n * (n - 1) // 2)
    linkage_peak = 2 * condensed + (square if keep_square else 0)
    return max(square + condensed, linkage_peak)


def available_memory_bytes() -> int | None:
    """Memory this process may still use: the smaller of the job's limit and the free RAM.

    Reads the cgroup limit (Slurm and containers set one) and ``MemAvailable`` of
    ``/proc/meminfo``; returns ``None`` where neither can be read (not Linux).
    """
    found = []
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    found.append(int(line.split()[1]) * 1024)
                    break
    except OSError:
        pass
    try:
        with open("/proc/self/cgroup") as fh:
            entries = [line.strip().split(":", 2) for line in fh if line.strip()]
        for _, _controllers, path in entries:
            for limit_file, usage_file in (
                (f"/sys/fs/cgroup{path}/memory.max", f"/sys/fs/cgroup{path}/memory.current"),
                (
                    f"/sys/fs/cgroup/memory{path}/memory.limit_in_bytes",
                    f"/sys/fs/cgroup/memory{path}/memory.usage_in_bytes",
                ),
            ):
                if not os.path.isfile(limit_file):
                    continue
                with open(limit_file) as fh:
                    raw = fh.read().strip()
                if raw == "max" or not raw.isdigit() or int(raw) >= 1 << 60:
                    continue
                used = 0
                if os.path.isfile(usage_file):
                    with open(usage_file) as fh:
                        used = int(fh.read().strip() or 0)
                found.append(max(0, int(raw) - used))
    except (OSError, ValueError):
        pass
    return min(found) if found else None


def warn_if_too_large(n_cells: int, *, keep_square: bool = False, what: str) -> None:
    """Warn before an hour of training when the distance matrix will not fit in memory."""
    import warnings

    need = distance_memory_bytes(n_cells, keep_square=keep_square)
    have = available_memory_bytes()
    logger.debug(
        "%s on %d cells needs about %.1f GB at its peak (%.1f GB available)",
        what,
        n_cells,
        need / 1e9,
        float("nan") if have is None else have / 1e9,
    )
    if have is not None and need > have:
        warnings.warn(
            f"{what} on {n_cells:,} cells needs about {need / 1e9:.1f} GB of memory at its "
            f"peak (the distance matrix and SciPy's clustering of it), but only "
            f"{have / 1e9:.1f} GB are available to this process. Run it where more memory is "
            "available (for a batch job, ask for more), or cluster fewer cells.",
            UserWarning,
            stacklevel=3,
        )
