"""MPI: the package runs as one process and refuses to be started on several ranks.

climclusterpy does not split any work across MPI ranks. Started under ``mpirun -n 4``,
every rank used to load the data, build the features, cluster and write the same files
(finding 2.21 of the 0.6.0 review). The public entry points therefore refuse a world of
more than one process (:func:`require_single_process`); the few writers that check
:func:`is_mpi_root` keep doing so. Without ``mpi4py`` the launcher's environment variables
tell the world size.
"""

from __future__ import annotations

import os

__all__ = ["is_mpi_root", "mpi_rank", "mpi_world_size", "require_single_process"]

#: Environment variables in which MPI launchers (Open MPI, MPICH/Hydra, PMIx) give the size.
_SIZE_VARIABLES = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS")


def mpi_rank() -> int:
    """The MPI rank of this process, or 0 when not running under MPI."""
    try:
        from mpi4py import MPI

        return MPI.COMM_WORLD.Get_rank()
    # mpi4py missing (ImportError), or present but with no MPI runtime to talk to (it raises
    # a RuntimeError subclass, or OSError when the MPI library cannot be loaded).
    except (ImportError, RuntimeError, OSError):
        return 0


def is_mpi_root() -> bool:
    """True on MPI rank 0, and always when not running under MPI."""
    return mpi_rank() == 0


def mpi_world_size() -> int:
    """How many processes the MPI launcher started (1 outside MPI)."""
    try:
        from mpi4py import MPI

        return int(MPI.COMM_WORLD.Get_size())
    except (ImportError, RuntimeError, OSError):
        pass
    for name in _SIZE_VARIABLES:
        value = os.environ.get(name, "")
        if value.isdigit():
            return int(value)
    return 1


def require_single_process(function: str) -> None:
    """Refuse to run ``function`` on more than one MPI process."""
    size = mpi_world_size()
    if size > 1:
        raise RuntimeError(
            f"{function}() was started on {size} MPI processes. climclusterpy does not split "
            "its work across MPI ranks: every rank would repeat the whole run and write the "
            "same files. Start it as one process (no mpirun, or mpirun -n 1); use n_jobs= "
            "for the cores of one node."
        )
