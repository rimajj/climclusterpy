"""Reading only the cells that are needed: same values as before, without the whole grid.

Before, one daily field was loaded whole (ocean included), transposed and reshaped (a second
copy) before the land cells were selected; and every climate field was loaded whole once more
before one cell per cluster was read from it. These tests pin that the block-by-block reads
give bit-identical values, and that no read asks a lazily opened field for more than one
block of time steps.
"""

from __future__ import annotations

import dask.array as dsa
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import _settings
from climclusterpy.data import DataRegistry
from climclusterpy.data import cells as cells_module
from climclusterpy.data.cells import read_cell_values
from climclusterpy.timeseries import extract_representative_cells

N_TIME, N_LAT, N_LON = 23, 5, 7
LATS = 40.25 + 0.5 * np.arange(N_LAT)
LONS = 10.25 + 0.5 * np.arange(N_LON)


def _field(dtype="float32", seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(10, 5, (N_TIME, N_LAT, N_LON)).astype(dtype)
    data[:, 0, :3] = np.nan  # ocean
    data[:, 3, 5] = np.nan
    return data


def _mask():
    mask = np.ones((N_LAT, N_LON), dtype=bool)
    mask[0, :3] = False
    mask[3, 5] = False
    return mask


def _registry():
    return DataRegistry.from_mask(
        xr.DataArray(
            _mask().astype("int8"),
            dims=("latitude", "longitude"),
            coords={"latitude": LATS, "longitude": LONS},
        ).to_dataset(name="mask")
    )


def _array(data, dims=("time", "latitude", "longitude"), lazy=False, chunks=4):
    coords = {"time": np.arange(N_TIME), "latitude": LATS, "longitude": LONS}
    if lazy:
        data = dsa.from_array(data, chunks=(chunks, N_LAT, N_LON))
    da = xr.DataArray(data, dims=("time", "latitude", "longitude"), coords=coords)
    return da.transpose(*dims)


def _flatten_as_before(da: xr.DataArray, mask: np.ndarray) -> np.ndarray:
    """The implementation this replaces: load whole, transpose, reshape, then select."""
    dims = list(da.dims)
    arr = np.asarray(da.astype(np.float32).values)
    lat_idx, lon_idx = dims.index("latitude"), dims.index("longitude")
    other = [i for i in range(len(dims)) if i not in (lat_idx, lon_idx)]
    arr = np.transpose(arr, [lat_idx, lon_idx, *other])
    rest = int(np.prod(arr.shape[2:])) if arr.ndim > 2 else 1
    return arr.reshape(arr.shape[0] * arr.shape[1], rest)[mask.reshape(-1)]


class _CountingSource:
    """An array that records the largest number of time steps asked of it in one read."""

    def __init__(self, data):
        self.data, self.shape, self.dtype, self.ndim = data, data.shape, data.dtype, data.ndim
        self.largest_read = 0

    def __getitem__(self, key):
        out = self.data[key]
        self.largest_read = max(self.largest_read, out.shape[0] if out.ndim == 3 else 1)
        return out


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    "dims",
    [
        ("time", "latitude", "longitude"),
        ("latitude", "longitude", "time"),
        ("latitude", "time", "longitude"),
    ],
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_flatten_on_valid_is_bit_identical_to_the_whole_grid_version(lazy, dims, dtype):
    da = _array(_field(dtype), dims=dims, lazy=lazy)
    got = _registry().flatten_on_valid(da)
    expected = _flatten_as_before(da, _mask())
    assert got.dtype == np.float32 and got.shape == (int(_mask().sum()), N_TIME)
    np.testing.assert_array_equal(got, expected)  # NaN == NaN here; bit for bit otherwise
    assert got.tobytes() == expected.tobytes()


def test_flatten_on_valid_static_field_and_wrong_grid():
    registry = _registry()
    static = _array(_field())[0]
    np.testing.assert_array_equal(
        registry.flatten_on_valid(static), _flatten_as_before(static, _mask())
    )
    with pytest.raises(ValueError, match="align it first"):
        registry.flatten_on_valid(static.isel(latitude=slice(1, None)))


def test_a_lazy_field_is_never_read_whole(monkeypatch):
    """No single read covers more than one block of time steps (here: one stored chunk)."""
    monkeypatch.setattr(cells_module, "BLOCK_BYTES", 1)  # one chunk per block
    source = _CountingSource(_field())
    lazy = dsa.from_array(source, chunks=(4, N_LAT, N_LON))
    da = xr.DataArray(
        lazy,
        dims=("time", "latitude", "longitude"),
        coords={"time": np.arange(N_TIME), "latitude": LATS, "longitude": LONS},
    )
    got = _registry().flatten_on_valid(da)
    assert source.largest_read == 4
    np.testing.assert_array_equal(got, _flatten_as_before(_array(_field()), _mask()))


def test_read_cell_values_keeps_type_order_and_extra_dimensions():
    rng = np.random.default_rng(1)
    data = rng.integers(0, 100, (6, 3, N_LAT, N_LON)).astype("int16")
    lat_i, lon_i = np.array([4, 0, 2, 2]), np.array([6, 1, 3, 3])
    expected = np.stack([data[:, :, a, b] for a, b in zip(lat_i, lon_i, strict=True)])
    for lazy in (False, True):
        values = dsa.from_array(data, chunks=(2, 3, N_LAT, N_LON)) if lazy else data
        da = xr.DataArray(values, dims=("time", "band", "latitude", "longitude"))
        got = read_cell_values(da, lat_i, lon_i)
        assert got.dtype == np.int16 and got.shape == (4, 6, 3)
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(
            read_cell_values(da.transpose("latitude", "time", "longitude", "band"), lat_i, lon_i),
            expected,
        )


@pytest.mark.parametrize("as_float32", [False, True])
def test_chosen_cells_series_equal_a_cell_by_cell_read(as_float32):
    """Lazy and in-memory input give the series a per-cell read gives, in the same type."""
    mask = _mask()
    lat_i, lon_i = np.nonzero(mask)
    labels = pd.DataFrame(
        {
            "cell_id": np.arange(lat_i.size),
            "cluster_label": np.arange(lat_i.size) % 4,
            "latitude": LATS[lat_i],
            "longitude": LONS[lon_i],
        }
    )
    chosen = labels.groupby("cluster_label").nth(2).reset_index()

    def climate(lazy):
        return {
            "temperature": _array(_field("float64", 2), lazy=lazy).to_dataset(name="tas"),
            "precipitation": _array(_field("float32", 3), lazy=lazy).to_dataset(name="pr"),
        }

    results = [
        extract_representative_cells(
            [0, 1, 2, 3],
            labels,
            climate(lazy),
            selection_method="precomputed_cells",
            representative_cells=chosen,
            n_jobs=2,
            as_float32=as_float32,
        )
        for lazy in (False, True)
    ]
    reference = climate(False)
    for result in results:
        for name, var in (("temperature", "tas"), ("precipitation", "pr")):
            expected = np.stack(
                [
                    reference[name][var].sel(latitude=row.latitude, longitude=row.longitude).values
                    for row in chosen.sort_values("cluster_label").itertuples()
                ]
            )
            if as_float32:
                expected = expected.astype(np.float32)
            assert result[name].dtype == expected.dtype
            assert result[name].values.tobytes() == expected.tobytes()
    only = extract_representative_cells(
        [0, 1, 2, 3],
        labels,
        climate(True),
        selection_method="precomputed_cells",
        representative_cells=chosen,
        n_jobs=1,
        fields={"precipitation"},
    )
    assert "precipitation" in only and "temperature" not in only


# ---------------------------------------------------------------- worker and thread counts


def test_default_workers_prefers_the_setting_then_slurm_then_the_allowed_cpus(monkeypatch):
    monkeypatch.delenv("CLIMCLUSTERPY_NUM_THREADS", raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    assert _settings.default_workers() == _settings.available_cpus() >= 1
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
    assert _settings.default_workers() == 6
    assert _settings.resolve_n_jobs(-1) == 6
    assert _settings.resolve_n_jobs(3) == 3
    monkeypatch.setenv("CLIMCLUSTERPY_NUM_THREADS", "2")
    assert _settings.default_workers() == 2
    monkeypatch.setenv("CLIMCLUSTERPY_NUM_THREADS", "many")
    with pytest.raises(ValueError, match="CLIMCLUSTERPY_NUM_THREADS"):
        _settings.default_workers()


def test_limit_threads_bounds_dask_and_restores_it(monkeypatch):
    import dask

    monkeypatch.delenv("CLIMCLUSTERPY_NUM_THREADS", raising=False)
    before = dask.config.get("num_workers", None)
    with _settings.limit_threads(2) as count:
        assert count == 2 and dask.config.get("num_workers") == 2
    with _settings.limit_threads(64):
        assert dask.config.get("num_workers") == _settings.MAX_READ_THREADS
    assert dask.config.get("num_workers", None) == before


def test_the_setting_also_limits_the_numerical_libraries(monkeypatch):
    threadpoolctl = pytest.importorskip("threadpoolctl")
    monkeypatch.setenv("CLIMCLUSTERPY_NUM_THREADS", "1")
    with _settings.limit_threads(-1) as count:
        assert count == 1
        assert all(pool["num_threads"] == 1 for pool in threadpoolctl.threadpool_info())


def test_create_clusters_runs_inside_the_thread_limit(
    synthetic_paths, synthetic_dir, tmp_path, monkeypatch
):
    import dask

    import climclusterpy.timeseries.representative as rep
    from climclusterpy import create_clusters

    seen = {}
    real = rep.extract_representative_cells

    def spy(*args, **kwargs):
        seen["dask"] = dask.config.get("num_workers", None)
        seen["n_jobs"] = kwargs["n_jobs"]
        return real(*args, **kwargs)

    monkeypatch.setattr(rep, "extract_representative_cells", spy)
    create_clusters(synthetic_dir, n_clusters=4, output_dir=str(tmp_path / "o"), n_jobs=2)
    assert seen == {"dask": 2, "n_jobs": 2}
