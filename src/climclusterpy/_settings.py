"""The environment variables climclusterpy reads, in one place.

Only settings that do not change what is computed live here: how much data is read or held
in memory at once, and which of two tested-identical read paths is used. (The time chunk
length can move a time average in its last floating-point digit, because it changes the order
the values are added in.) Anything that changes what is computed is a function argument
instead, so it shows up in the call that produced a result.
The user-facing list is in the how-to page on large inputs (``docs/src/howto/resources.rst``); keep the
two in step.

Every value is read when it is needed (not at import), so a variable set after
``import climclusterpy`` still applies. A value that cannot be parsed raises a ``ValueError``
naming the variable rather than falling back to the default.
"""

from __future__ import annotations

import contextlib
import os
import sys
import warnings

CHUNK_TIME = "CLIMCLUSTERPY_CHUNK_TIME"
DISTRIBUTED_TIME_CHUNK = "CLIMCLUSTERPY_DISTRIBUTED_TIME_CHUNK"
DISTRIBUTED_EXPAND_THRESHOLD_GB = "CLIMCLUSTERPY_DISTRIBUTED_EXPAND_THRESHOLD_GB"
DIRECT_READ = "CLIMCLUSTERPY_DIRECT_READ"
DEBUG = "CLIMCLUSTERPY_DEBUG"
NUM_THREADS = "CLIMCLUSTERPY_NUM_THREADS"

#: Threads dask may use to read input files. Reads of one NetCDF file run one at a time
#: inside the HDF5 library, so more threads read no faster; each only holds one more
#: decompressed block in memory.
MAX_READ_THREADS = 4

# Names read before 0.4.0. Setting one now does nothing, so say so instead of ignoring it.
_RETIRED = {
    "CHUNK_TIME": f"it is now called {CHUNK_TIME}",
    "DISTRIBUTED_TIME_CHUNK": f"it is now called {DISTRIBUTED_TIME_CHUNK}",
    "DISTRIBUTED_EXPAND_THRESHOLD_GB": f"it is now called {DISTRIBUTED_EXPAND_THRESHOLD_GB}",
    "CCP_DIRECT_READ": f"it is now called {DIRECT_READ}",
    "MAX_TIME_STEPS": (
        "the whole climate series is always used now; to cluster on a shorter period, "
        "select that period from the input before passing it in"
    ),
}

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _warn_if_retired(retired: str | None) -> None:
    if retired is not None and os.environ.get(retired, "").strip():
        warnings.warn(
            f"The environment variable {retired} is set but no longer read: {_RETIRED[retired]}.",
            UserWarning,
            stacklevel=4,
        )


def _raw(name: str, retired: str | None = None) -> str | None:
    """The stripped value of ``name``, or ``None`` when it is unset or empty."""
    _warn_if_retired(retired)
    value = os.environ.get(name, "").strip()
    return value or None


def _positive_int(name: str, default: int, retired: str | None = None) -> int:
    value = _raw(name, retired)
    if value is None:
        return default
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number <= 0:
        raise ValueError(
            f"Environment variable {name}={value!r} is not a positive whole number. Set it to "
            f"one (for example {default}, the default), or unset it."
        )
    return number


def _positive_float(name: str, default: float, retired: str | None = None) -> float:
    value = _raw(name, retired)
    if value is None:
        return default
    try:
        number = float(value)
    except ValueError:
        number = float("nan")
    if not number > 0 or number == float("inf"):
        raise ValueError(
            f"Environment variable {name}={value!r} is not a positive number. Set it to one "
            f"(for example {default:g}, the default), or unset it."
        )
    return number


def _flag(name: str, default: bool, retired: str | None = None) -> bool:
    value = _raw(name, retired)
    if value is None:
        return default
    if value.lower() in _TRUE:
        return True
    if value.lower() in _FALSE:
        return False
    raise ValueError(
        f"Environment variable {name}={value!r} is not a yes/no value. Set it to 1 or 0 "
        "(true/false, yes/no and on/off also work), or unset it."
    )


def chunk_time() -> int:
    """Time steps per dask chunk when an input file is opened (default 500)."""
    return _positive_int(CHUNK_TIME, 500, retired="CHUNK_TIME")


def distributed_time_chunk() -> int:
    """Time steps read at once when distributed cells are extracted (default 2000)."""
    return _positive_int(DISTRIBUTED_TIME_CHUNK, 2000, retired="DISTRIBUTED_TIME_CHUNK")


def distributed_expand_threshold_gb() -> float:
    """Size in GB above which a distributed variable stores each repeated cell once (default 50)."""
    return _positive_float(
        DISTRIBUTED_EXPAND_THRESHOLD_GB, 50.0, retired="DISTRIBUTED_EXPAND_THRESHOLD_GB"
    )


def direct_read() -> bool:
    """Whether distributed cells are read straight from the input files (default on)."""
    return _flag(DIRECT_READ, True, retired="CCP_DIRECT_READ")


def available_cpus() -> int:
    """How many CPUs this process may use (its CPU affinity, where the system reports one)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):  # not Linux
        return os.cpu_count() or 1


def default_workers() -> int:
    """The number of workers that ``n_jobs=-1`` stands for.

    In this order: ``CLIMCLUSTERPY_NUM_THREADS`` when set; the cores a Slurm job asked for
    (``SLURM_CPUS_PER_TASK``); else the CPUs this process may use.
    """
    explicit = _raw(NUM_THREADS)
    if explicit is not None:
        return _positive_int(NUM_THREADS, 1)
    slurm = os.environ.get("SLURM_CPUS_PER_TASK", "").strip()
    if slurm.isdigit() and int(slurm) > 0:
        return int(slurm)
    return available_cpus()


def resolve_n_jobs(n_jobs: int | None) -> int:
    """``n_jobs`` as a positive count: itself when positive, else :func:`default_workers`."""
    if n_jobs is not None and int(n_jobs) > 0:
        return int(n_jobs)
    return default_workers()


@contextlib.contextmanager
def limit_threads(n_jobs: int | None = -1):
    """Hold the thread pools to ``n_jobs`` workers while the block runs; yields the count.

    dask reads the input with at most ``min(count, MAX_READ_THREADS)`` threads. When
    ``CLIMCLUSTERPY_NUM_THREADS`` is set, the numerical libraries already loaded (BLAS,
    OpenMP; PyTorch when it is imported) are limited to the count as well, through
    ``threadpoolctl`` where it is installed. Without the variable they are left alone.
    """
    count = resolve_n_jobs(n_jobs)
    with contextlib.ExitStack() as stack:
        try:
            import dask
        except ImportError:  # pragma: no cover - dask is a dependency
            dask = None
        if dask is not None:
            stack.enter_context(dask.config.set(num_workers=min(count, MAX_READ_THREADS)))
        if _raw(NUM_THREADS) is not None:
            try:
                from threadpoolctl import threadpool_limits
            except ImportError:  # pragma: no cover - installed with scikit-learn
                threadpool_limits = None
            if threadpool_limits is not None:
                stack.enter_context(threadpool_limits(limits=count))
            torch = sys.modules.get("torch")
            if torch is not None:
                before = torch.get_num_threads()
                torch.set_num_threads(count)
                stack.callback(torch.set_num_threads, before)
        yield count


def debug() -> bool:
    """Whether the ``climclu`` command prints full tracebacks (default off).

    Unlike the other flags this one never raises: it is read while an error is being reported,
    and a second error there would hide the first. Any value other than empty, ``0``,
    ``false``, ``no`` or ``off`` turns it on.
    """
    return os.environ.get(DEBUG, "").strip().lower() not in {""} | _FALSE


def warn_retired_time_limit() -> None:
    """Warn when ``MAX_TIME_STEPS`` is set: it used to shorten the climate series."""
    _warn_if_retired("MAX_TIME_STEPS")
