"""The environment-variable settings, and errors that used to be swallowed.

Fast checks on tiny synthetic data: each setting's default, valid and invalid values, the
warning for a name that is no longer read, and a sample of failures that now stop with a
specific error instead of continuing with partial or default results.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import _settings

_ALL_NAMES = (
    _settings.CHUNK_TIME,
    _settings.DISTRIBUTED_TIME_CHUNK,
    _settings.DISTRIBUTED_EXPAND_THRESHOLD_GB,
    _settings.DIRECT_READ,
    _settings.DEBUG,
    *_settings._RETIRED,
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in _ALL_NAMES:
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------- #
# the settings helper
# --------------------------------------------------------------------------- #
def test_every_setting_has_its_default_when_unset():
    assert _settings.chunk_time() == 500
    assert _settings.distributed_time_chunk() == 2000
    assert _settings.distributed_expand_threshold_gb() == 50.0
    assert _settings.direct_read() is True
    assert _settings.debug() is False


def test_every_setting_is_prefixed():
    for name in (
        _settings.CHUNK_TIME,
        _settings.DISTRIBUTED_TIME_CHUNK,
        _settings.DISTRIBUTED_EXPAND_THRESHOLD_GB,
        _settings.DIRECT_READ,
        _settings.DEBUG,
    ):
        assert name.startswith("CLIMCLUSTERPY_")


def test_valid_values_are_read(monkeypatch):
    monkeypatch.setenv("CLIMCLUSTERPY_CHUNK_TIME", " 120 ")
    monkeypatch.setenv("CLIMCLUSTERPY_DISTRIBUTED_TIME_CHUNK", "7")
    monkeypatch.setenv("CLIMCLUSTERPY_DISTRIBUTED_EXPAND_THRESHOLD_GB", "0.5")
    monkeypatch.setenv("CLIMCLUSTERPY_DIRECT_READ", "0")
    assert _settings.chunk_time() == 120
    assert _settings.distributed_time_chunk() == 7
    assert _settings.distributed_expand_threshold_gb() == 0.5
    assert _settings.direct_read() is False


def test_an_empty_value_means_the_default(monkeypatch):
    monkeypatch.setenv("CLIMCLUSTERPY_CHUNK_TIME", "")
    assert _settings.chunk_time() == 500


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_flag_true_spellings(monkeypatch, value):
    monkeypatch.setenv("CLIMCLUSTERPY_DIRECT_READ", value)
    assert _settings.direct_read() is True


@pytest.mark.parametrize("value", ["0", "False", "no", "OFF"])
def test_flag_false_spellings(monkeypatch, value):
    monkeypatch.setenv("CLIMCLUSTERPY_DIRECT_READ", value)
    assert _settings.direct_read() is False


@pytest.mark.parametrize(
    ("name", "getter", "value"),
    [
        ("CLIMCLUSTERPY_CHUNK_TIME", _settings.chunk_time, "abc"),
        ("CLIMCLUSTERPY_CHUNK_TIME", _settings.chunk_time, "0"),
        ("CLIMCLUSTERPY_CHUNK_TIME", _settings.chunk_time, "-5"),
        ("CLIMCLUSTERPY_CHUNK_TIME", _settings.chunk_time, "2.5"),
        ("CLIMCLUSTERPY_DISTRIBUTED_TIME_CHUNK", _settings.distributed_time_chunk, "lots"),
        (
            "CLIMCLUSTERPY_DISTRIBUTED_EXPAND_THRESHOLD_GB",
            _settings.distributed_expand_threshold_gb,
            "big",
        ),
        (
            "CLIMCLUSTERPY_DISTRIBUTED_EXPAND_THRESHOLD_GB",
            _settings.distributed_expand_threshold_gb,
            "0",
        ),
        (
            "CLIMCLUSTERPY_DISTRIBUTED_EXPAND_THRESHOLD_GB",
            _settings.distributed_expand_threshold_gb,
            "nan",
        ),
        (
            "CLIMCLUSTERPY_DISTRIBUTED_EXPAND_THRESHOLD_GB",
            _settings.distributed_expand_threshold_gb,
            "inf",
        ),
        ("CLIMCLUSTERPY_DIRECT_READ", _settings.direct_read, "maybe"),
    ],
)
def test_an_invalid_value_raises_naming_the_variable(monkeypatch, name, getter, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        getter()


def test_debug_never_raises(monkeypatch):
    # It is read while another error is being reported; a second error would hide the first.
    monkeypatch.setenv("CLIMCLUSTERPY_DEBUG", "verbose")
    assert _settings.debug() is True
    monkeypatch.setenv("CLIMCLUSTERPY_DEBUG", "off")
    assert _settings.debug() is False


@pytest.mark.parametrize(
    ("old", "getter", "new"),
    [
        ("CHUNK_TIME", _settings.chunk_time, "CLIMCLUSTERPY_CHUNK_TIME"),
        (
            "DISTRIBUTED_TIME_CHUNK",
            _settings.distributed_time_chunk,
            "CLIMCLUSTERPY_DISTRIBUTED_TIME_CHUNK",
        ),
        (
            "DISTRIBUTED_EXPAND_THRESHOLD_GB",
            _settings.distributed_expand_threshold_gb,
            "CLIMCLUSTERPY_DISTRIBUTED_EXPAND_THRESHOLD_GB",
        ),
        ("CCP_DIRECT_READ", _settings.direct_read, "CLIMCLUSTERPY_DIRECT_READ"),
    ],
)
def test_an_old_name_warns_and_is_not_read(monkeypatch, old, getter, new):
    default = getter()
    monkeypatch.setenv(old, "1")
    with pytest.warns(UserWarning, match=f"{old} is set but no longer read.*{new}"):
        assert getter() == default


def test_settings_are_read_when_needed_not_at_import(monkeypatch):
    assert _settings.chunk_time() == 500
    monkeypatch.setenv("CLIMCLUSTERPY_CHUNK_TIME", "33")
    assert _settings.chunk_time() == 33


# --------------------------------------------------------------------------- #
# where the settings are used
# --------------------------------------------------------------------------- #
def test_loader_chunks_by_the_setting(monkeypatch, synthetic_paths):
    from climclusterpy.data.loader import _open_dataset

    monkeypatch.setenv("CLIMCLUSTERPY_CHUNK_TIME", "5")
    ds = _open_dataset(synthetic_paths.temperature)
    assert ds["temperature"].chunksizes["time"][0] == 5


def test_loader_rejects_an_invalid_chunk_setting(monkeypatch, synthetic_paths):
    from climclusterpy.data.loader import _open_dataset

    monkeypatch.setenv("CLIMCLUSTERPY_CHUNK_TIME", "five")
    with pytest.raises(ValueError, match="CLIMCLUSTERPY_CHUNK_TIME"):
        _open_dataset(synthetic_paths.temperature)


def test_max_time_steps_no_longer_shortens_the_series(monkeypatch, synthetic_data, tmp_path):
    from climclusterpy.clustering.hierarchical import perform_hierarchical_clustering

    datasets, registry = synthetic_data
    plain = perform_hierarchical_clustering(
        datasets, registry, n_clusters=4, output_dir=str(tmp_path / "plain")
    )
    monkeypatch.setenv("MAX_TIME_STEPS", "3")
    with pytest.warns(UserWarning, match="MAX_TIME_STEPS"):
        limited = perform_hierarchical_clustering(
            datasets, registry, n_clusters=4, output_dir=str(tmp_path / "limited")
        )
    pd.testing.assert_frame_equal(
        pd.read_csv(plain["labels_csv"]), pd.read_csv(limited["labels_csv"])
    )


# --------------------------------------------------------------------------- #
# failures that are no longer swallowed
# --------------------------------------------------------------------------- #
def test_create_test_data_stops_when_soil_has_no_valid_cell(synthetic_paths):
    from climclusterpy.data import create_test_data

    with xr.open_dataset(synthetic_paths.soil_code) as ds:
        empty = ds.load()
    empty["soil_code"][:] = 0
    os.remove(synthetic_paths.soil_code)
    empty.to_netcdf(synthetic_paths.soil_code)
    # The registry of the full grid already refuses an all-zero soil map, or create_test_data
    # does; either way it must not hand back the full data as if it were a test subset.
    with pytest.raises(ValueError):
        create_test_data(synthetic_paths, n_cells=4)


@pytest.mark.parametrize("use_nan", [False, True])
def test_create_test_data_writes_integer_ids_and_codes(synthetic_paths, tmp_path, use_nan):
    from climclusterpy.data import create_test_data
    from climclusterpy.data.loader import INT_SENTINEL

    out = tmp_path / "small"
    reduced, registry = create_test_data(
        synthetic_paths, n_cells=5, out_dir=str(out), use_nan=use_nan
    )
    for key in reduced:
        assert (out / f"{key}_test.nc").exists()
    with xr.open_dataset(out / "soil_code_test.nc", mask_and_scale=False) as ds:
        assert ds["soil_code"].dtype == np.int32
        assert ds["original_cell_id"].dtype == np.int32
        codes = ds["soil_code"].values
        assert int((codes != INT_SENTINEL).sum()) == 5
    with xr.open_dataset(out / "temperature_test.nc") as ds:
        assert ds["temperature"].dtype == np.float64
        assert int(ds["temperature"].isel(time=0).notnull().sum()) == 5


def test_create_test_data_by_range_writes_integer_ids(synthetic_paths, tmp_path):
    from climclusterpy.data import create_test_data_by_latlon_range

    out = tmp_path / "box"
    create_test_data_by_latlon_range(
        synthetic_paths, lat_range=(40.0, 41.0), lon_range=(10.0, 11.0), out_dir=str(out)
    )
    with xr.open_dataset(out / "temperature_test.nc", mask_and_scale=False) as ds:
        assert ds["original_cell_id"].dtype == np.int32
        assert ds["latitude"].dtype == np.float32


def test_flatten_without_spatial_axes_names_the_problem(synthetic_data):
    # This branch used to import a helper from a module that does not have it.
    _datasets, registry = synthetic_data
    da = xr.DataArray(np.zeros((8, 8)), dims=("row", "col"))
    with pytest.raises(ValueError, match="lat/lon"):
        registry.flatten_on_valid(da)


def test_koppen_period_needs_calendar_dates(synthetic_data):
    from climclusterpy.preprocessing import compute_koppen_classification_from_data

    datasets, registry = synthetic_data
    # The synthetic inputs number their months 0, 1, 2, ...: "the last 30 years" of that
    # used to be skipped silently, so the whole record was used instead.
    with pytest.raises(ValueError, match="use_last_n_years=30 needs calendar dates"):
        compute_koppen_classification_from_data(datasets, registry, use_last_n_years=30)


def test_unreadable_labels_csv_is_reported(tmp_path):
    from climclusterpy.grid.build import _gather_cluster_centers

    bad = tmp_path / "labels.csv"
    bad.write_text("")
    ds = xr.Dataset({"cluster_label": ("cluster", np.array([1, 2]))})
    with pytest.raises(pd.errors.EmptyDataError):
        _gather_cluster_centers(ds, str(bad))
