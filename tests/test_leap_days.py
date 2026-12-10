"""29 February in daily input: no crash, one warning, an option to remove the days."""

from __future__ import annotations

import warnings

import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from typer.testing import CliRunner

from climclusterpy import check_inputs, create_clusters, reconstruct_original_grid
from climclusterpy.cli import app

_LAT = np.arange(6) * 0.5 + 50.0
_LON = np.arange(6) * 0.5 + 10.0


def _write_daily(tmp_path, calendar="standard", monthly=False):
    """Two years (2011, 2012: 2012 is a leap year) of tas and pr on a 6 x 6 grid."""
    if monthly:
        time = pd.date_range("2011-01-01", periods=24, freq="MS")
    elif calendar == "standard":
        time = pd.date_range("2011-01-01", "2012-12-31", freq="D")
    else:
        time = xr.date_range(
            "2011-01-01", "2012-12-31", freq="D", calendar="noleap", use_cftime=True
        )
    n = len(time)
    rng = np.random.default_rng(1)
    doy = np.arange(n) % 365
    seasonal = np.sin(2 * np.pi * doy / 365)[:, None, None]
    grad = np.linspace(0, 6, 6)[None, :, None] + np.linspace(0, 2, 6)[None, None, :]
    tas = 8 + 10 * seasonal + grad + rng.normal(0, 0.3, (n, 6, 6))
    pr = np.clip(2 + seasonal + 0.3 * grad + rng.normal(0, 0.2, (n, 6, 6)), 0, None)
    paths = {}
    for name, data, units in (("temperature", tas, "degC"), ("precipitation", pr, "mm")):
        ds = xr.Dataset(
            {name: (("time", "latitude", "longitude"), data.astype("float32"), {"units": units})},
            coords={"time": time, "latitude": _LAT, "longitude": _LON},
        )
        path = tmp_path / f"{name}.nc"
        ds.to_netcdf(path)
        paths[name] = str(path)
    return paths


def _run(paths, out, **kw):
    return create_clusters(climate=paths, n_clusters=5, output_dir=str(out), n_jobs=1, seed=0, **kw)


def _leap_warnings(record):
    return [w for w in record if "29 February" in str(w.message)]


def _read(result, name="temperature"):
    path = next(p for k, p in result.netcdf_files.items() if k == name)
    return xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))


def test_standard_calendar_runs_warns_and_keeps_all_days(tmp_path):
    paths = _write_daily(tmp_path)
    with pytest.warns(UserWarning) as rec:
        res = _run(paths, tmp_path / "keep")
    assert len(_leap_warnings(rec)) == 1
    assert "drop_leap_days" in str(_leap_warnings(rec)[0].message)
    ds = _read(res)
    assert ds.sizes["time"] == 731
    times = ds["time"].values
    assert any(t.month == 2 and t.day == 29 for t in times)
    assert not isinstance(times[0], cftime.DatetimeNoLeap)
    src = xr.open_dataset(paths["temperature"])["temperature"]
    sel = res.selected_cells.iloc[0]
    slot = res.slot_sources[res.slot_sources["cell_id"] == sel.cell_id].iloc[0]
    got = ds["temperature"].sel(
        latitude=slot.grid_latitude, longitude=slot.grid_longitude, method="nearest"
    )
    want = src.sel(latitude=slot.source_latitude, longitude=slot.source_longitude)
    assert np.allclose(got.values, want.values, atol=1e-5)


def test_drop_leap_days_removes_them_and_keeps_clusters(tmp_path):
    paths = _write_daily(tmp_path)
    with pytest.warns(UserWarning):
        keep = _run(paths, tmp_path / "keep")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        drop = _run(paths, tmp_path / "drop", drop_leap_days=True)
    assert not _leap_warnings(rec)
    ds = _read(drop)
    assert ds.sizes["time"] == 730
    assert all(isinstance(t, cftime.DatetimeNoLeap) for t in ds["time"].values)
    assert not any(t.month == 2 and t.day == 29 for t in ds["time"].values)
    full = _read(keep)
    mask = ~((full["time"].dt.month == 2) & (full["time"].dt.day == 29))
    assert np.allclose(
        ds["temperature"].values,
        full["temperature"].values[mask.values],
        atol=1e-5,
        equal_nan=True,
    )
    assert np.array_equal(keep.labels["cluster_label"], drop.labels["cluster_label"])
    import json

    rec_json = json.load(open(tmp_path / "drop" / "climclusterpy_run.json"))
    assert rec_json["diagnostics"]["drop_leap_days"] is True


def test_noleap_input_gives_no_warning_and_is_unchanged(tmp_path):
    paths = _write_daily(tmp_path, calendar="noleap")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = _run(paths, tmp_path / "n")
        res2 = _run(paths, tmp_path / "n2", drop_leap_days=True)
    assert not _leap_warnings(rec)
    assert _read(res).sizes["time"] == 730
    assert _read(res2).sizes["time"] == 730


def test_monthly_input_gives_no_warning(tmp_path):
    paths = _write_daily(tmp_path, monthly=True)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _run(paths, tmp_path / "m")
    assert not _leap_warnings(rec)


def test_check_inputs_reports_the_warning(tmp_path):
    report = check_inputs(climate=_write_daily(tmp_path))
    assert any("29 February" in w for w in report.warnings)
    (tmp_path / "clean").mkdir()
    clean = check_inputs(climate=_write_daily(tmp_path / "clean", calendar="noleap"))
    assert not any("29 February" in w for w in clean.warnings)


@pytest.mark.parametrize("drop", [False, True])
def test_reconstruct_accepts_either_calendar(tmp_path, drop):
    paths = _write_daily(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _run(paths, tmp_path / "c", drop_leap_days=drop)
    ref = _read(res)
    rng = np.random.default_rng(0)
    vals = np.where(np.isnan(ref["temperature"].values), np.nan, rng.random(ref.temperature.shape))
    out = xr.Dataset(
        {"vegc": (("time", "latitude", "longitude"), vals)},
        coords={"time": ref["time"].values, "latitude": ref.latitude, "longitude": ref.longitude},
    )
    path = tmp_path / "vegc_out.nc"
    out.to_netcdf(path)
    full = reconstruct_original_grid(str(path), res)
    assert full.kind == "output"
    with xr.open_dataset(full.path, decode_times=False) as fds:
        out_vals = fds["vegc"].values
    assert out_vals.shape[0] == ref.sizes["time"]
    assert np.isfinite(out_vals).any()
    assert out_vals.shape[-2:] == (_LAT.size, _LON.size)


def test_cli_flag(tmp_path):
    paths = _write_daily(tmp_path)
    args = ["create-clusters", "--n-clusters", "5", "--n-jobs", "1", "--drop-leap-days"]
    for k, v in paths.items():
        args += ["--climate", f"{k}={v}"]
    out = tmp_path / "cli"
    result = CliRunner().invoke(app, [*args, "--output-dir", str(out)])
    assert result.exit_code == 0, result.output
    ds = xr.open_dataset(
        next(out.glob("temperature_*.nc")), decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)
    )
    assert ds.sizes["time"] == 730


@pytest.mark.parametrize("drop,n_time", [(False, 731), (True, 730)])
def test_distributed_route(tmp_path, drop, n_time):
    paths = _write_daily(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _run(
            paths,
            tmp_path / "d",
            cell_selection="distributed",
            cells_per_cluster=2,
            drop_leap_days=drop,
        )
    assert _read(res).sizes["time"] == n_time


def test_undated_daily_axis_is_read_as_days():
    """365 undated steps are a year of days, not 365 months (3.18)."""
    import numpy as np
    import xarray as xr

    from climclusterpy.data.calendar import with_dates

    da = xr.DataArray(np.zeros(730), dims="time", coords={"time": np.arange(730)})
    out = with_dates(da)
    assert out["time"].dt.year.values[-1] == 2001 and out["time"].dt.calendar == "noleap"
    months = with_dates(xr.DataArray(np.zeros(24), dims="time", coords={"time": np.arange(24)}))
    assert months["time"].dt.month.values[13] == 2
