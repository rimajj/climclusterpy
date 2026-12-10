"""Fingerprints that let a cached result be reused only for the inputs that produced it.

Several steps save an expensive intermediate (a dendrogram, an ecoregion assignment) and read
it back on the next call in the same folder. They used to decide "same inputs" from the file
name alone, so a second call with different traits, another grid or another shapefile got
the first call's result back -- plausible and wrong. Every such cache now carries a
fingerprint of what went into it, and a cached file is reused only when that matches.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np

__all__ = ["file_identity", "fingerprint", "read_fingerprint", "write_fingerprint"]


def fingerprint(*parts) -> str:
    """A short hex digest of arrays and plain values, stable across processes.

    Arrays are hashed by dtype, shape and bytes, so two arrays holding the same numbers in a
    different order or precision differ; anything else by its ``repr``.
    """
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            a = np.ascontiguousarray(part)
            h.update(f"{a.dtype.str}{a.shape}".encode())
            # The buffer itself, not a copy of it (tobytes() doubled the memory of an 18 GB
            # condensed distance vector; finding 3.1). Same digest.
            if a.dtype == object:
                h.update(repr(a.tolist()).encode())
            else:
                h.update(a.reshape(-1).view(np.uint8))
        else:
            h.update(repr(part).encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def file_identity(path: str) -> tuple:
    """What a file is, for a fingerprint: absolute path, size and modification time."""
    st = os.stat(path)
    return (os.path.abspath(path), st.st_size, st.st_mtime_ns)


def _sidecar(path: str) -> str:
    return f"{path}.inputs"


def read_fingerprint(path: str) -> str | None:
    """The fingerprint recorded beside ``path``, or ``None`` when there is none."""
    try:
        with open(_sidecar(path)) as fh:
            return fh.read().strip() or None
    except OSError:
        return None


def write_fingerprint(path: str, value: str) -> None:
    """Record the fingerprint of the inputs that produced ``path`` beside it."""
    with open(_sidecar(path), "w") as fh:
        fh.write(value + "\n")
