"""Read the values of chosen grid cells without holding the whole grid in memory."""

from __future__ import annotations

import numpy as np
import xarray as xr

#: Upper bound, in bytes, for one block of a lazily opened field read at a time.
BLOCK_BYTES = 512 * 1024**2


def _is_lazy(da: xr.DataArray) -> bool:
    return hasattr(da.data, "__dask_graph__")


def read_cell_values(
    da: xr.DataArray,
    lat_index: np.ndarray,
    lon_index: np.ndarray,
    lat_dim: str = "latitude",
    lon_dim: str = "longitude",
    dtype=None,
) -> np.ndarray:
    """Return the values of ``da`` at the cells ``(lat_index[i], lon_index[i])``.

    The result has shape ``(n_cells, *other)``, where ``other`` are the sizes of the
    dimensions of ``da`` that are not latitude or longitude, in their order in ``da``.
    The values are those of ``da``, cast to ``dtype`` when one is given.

    A lazily opened (dask-backed) field is read block by block along its first other
    dimension (time, as a rule), and only the chosen cells of each block are kept. The full
    latitude x longitude grid is therefore never held for more than one block (at most
    about half a gigabyte, or one stored chunk when that is larger).
    """
    lat_index = np.asarray(lat_index, dtype=np.intp)
    lon_index = np.asarray(lon_index, dtype=np.intp)
    other = [d for d in da.dims if d not in (lat_dim, lon_dim)]
    ordered = da.transpose(*other, lat_dim, lon_dim)
    out_dtype = np.dtype(da.dtype if dtype is None else dtype)
    out = np.empty((lat_index.size, *(ordered.sizes[d] for d in other)), dtype=out_dtype)

    if not other or not _is_lazy(ordered):
        # In memory already (transpose is a view): one indexing step, no copy of the grid.
        picked = np.asarray(ordered.values)[..., lat_index, lon_index]
        out[...] = np.moveaxis(picked, -1, 0)
        return out

    lead = other[0]
    n_lead = ordered.sizes[lead]
    bytes_per_step = max(1, ordered.dtype.itemsize * int(np.prod(ordered.shape[1:])))
    chunk = int(ordered.chunks[0][0]) if ordered.chunks else 1
    # Whole stored chunks per block, so no chunk is read twice.
    step = max(chunk, (BLOCK_BYTES // bytes_per_step // chunk) * chunk)
    for start in range(0, n_lead, step):
        stop = min(start + step, n_lead)
        block = np.asarray(ordered.isel({lead: slice(start, stop)}).values)
        out[:, start:stop] = np.moveaxis(block[..., lat_index, lon_index], -1, 0)
        del block
    return out
