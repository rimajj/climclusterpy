"""Calendars and 29 February in daily climate input.

LPJmL and other models with a 365-day year cannot read forcing files that contain 29 February.
The package keeps the input's own calendar when it writes the reduced grid, warns when a daily
input has leap days, and removes them on request (``drop_leap_days=True``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

__all__: list[str] = []

#: How the leap-day warning starts; ``create_clusters`` skips it when the days are dropped.
LEAP_DAY_WARNING_START = "The daily input contains"

#: Calendars whose years all have 365 days.
_NO_LEAP = frozenset({"noleap", "365_day"})
#: Calendars that are not 365-day and have no 29 February to remove.
_OTHER_NON_365 = frozenset({"360_day", "all_leap", "366_day"})


def calendar_name(time_values) -> str:
    """CF calendar name of a decoded time axis (``"standard"`` for numpy datetimes)."""
    values = np.asarray(time_values)
    if values.size == 0 or np.issubdtype(values.dtype, np.datetime64):
        return "standard"
    return str(getattr(values.flat[0], "calendar", "standard")).lower() or "standard"


def _month_day(time_values) -> tuple[np.ndarray, np.ndarray] | None:
    values = np.asarray(time_values)
    if values.size == 0:
        return None
    if np.issubdtype(values.dtype, np.datetime64):
        idx = pd.DatetimeIndex(values)
        return np.asarray(idx.month), np.asarray(idx.day)
    if hasattr(values.flat[0], "month"):
        return (
            np.array([v.month for v in values.flat]),
            np.array([v.day for v in values.flat]),
        )
    return None


def leap_day_mask(time_values) -> np.ndarray:
    """Boolean array, True at every 29 February of a decoded time axis."""
    md = _month_day(time_values)
    if md is None:
        return np.zeros(np.asarray(time_values).shape, dtype=bool)
    return (md[0] == 2) & (md[1] == 29)


def time_encoding(time_values) -> dict:
    """The ``units`` and ``calendar`` to write a decoded time axis with.

    The calendar is the input's own, so a standard-calendar input keeps its leap days.
    """
    cal = calendar_name(time_values)
    if cal in _NO_LEAP:
        return {"units": "days since 2015-01-01", "calendar": "noleap"}
    return {"units": "days since 1901-01-01", "calendar": cal}


def drop_leap_days_from(ds: xr.Dataset) -> xr.Dataset:
    """``ds`` without 29 February, on a 365-day (``noleap``) calendar.

    A dataset without a time axis, or already on a 365-day calendar, is returned unchanged.
    """
    if "time" not in ds.coords:
        return ds
    values = ds["time"].values
    cal = calendar_name(values)
    if cal in _NO_LEAP:
        return ds
    from ..features.climate import _time_step_days

    step = _time_step_days(next(iter(ds.data_vars.values()))) if ds.data_vars else None
    if step is not None and step >= 2.0:
        # Monthly (or coarser) data has no leap day to drop; a month stamped on 29 February
        # must not lose its whole February.
        return ds
    if cal in _OTHER_NON_365:
        raise ValueError(
            f"drop_leap_days=True cannot convert a '{cal}' calendar to 365 days; the input has "
            "no 29 February to remove. Resample the input to a standard or 365-day calendar."
        )
    keep = ~leap_day_mask(values)
    out = ds.isel(time=np.flatnonzero(keep))
    # The same dates on a 365-day calendar. Built directly rather than with
    # Dataset.convert_calendar, which on xarray before 2025 also broadcast variables without
    # a time axis (cluster_label) along time (finding 2.20).
    import cftime

    values = np.asarray(out["time"].values)
    stamps = pd.DatetimeIndex(values) if np.issubdtype(values.dtype, np.datetime64) else values
    new_time = [
        cftime.DatetimeNoLeap(t.year, t.month, t.day, t.hour, t.minute, t.second) for t in stamps
    ]
    time_attrs = dict(out["time"].attrs)
    out = out.assign_coords(time=("time", np.array(new_time, dtype=object), time_attrs))
    out["time"].encoding = {}
    return out


def leap_day_warnings(datasets: dict, static_names=frozenset()) -> list[str]:
    """One plain-language warning if a daily climate input has 29 February (else ``[]``)."""
    from ..features.climate import _time_step_days

    for name, ds in datasets.items():
        if name in static_names or ds is None or "time" not in ds.coords:
            continue
        da = next(iter(ds.data_vars.values())) if isinstance(ds, xr.Dataset) else ds
        if "time" not in da.dims:
            continue
        step = _time_step_days(da)
        if step is None or step >= 2.0:
            continue
        values = ds["time"].values
        cal = calendar_name(values)
        if cal in _OTHER_NON_365:
            return [
                f"The daily input has a '{cal}' calendar, not a 365-day year. LPJmL and other "
                "models with a 365-day year cannot read the reduced-grid files. The package "
                "writes the input's calendar unchanged."
            ]
        n = int(leap_day_mask(values).sum())
        if n:
            return [
                f"{LEAP_DAY_WARNING_START} {n} days of 29 February. LPJmL and other models with "
                "a 365-day year cannot read forcing files with leap days. The reduced-grid files "
                "keep the input's calendar and all days; pass drop_leap_days=True (CLI: "
                "--drop-leap-days) to remove 29 February and write a 365-day calendar. "
                "The clusters are the same either way."
            ]
        return []
    return []


def with_dates(da: xr.DataArray, time_dim: str = "time") -> xr.DataArray:
    """``da`` with calendar dates on ``time_dim``; an undated axis gets dates from its length.

    A time axis that already holds dates (numpy or cftime) is kept. An undated (integer) axis,
    as LPJmL forcing often has, is read as whole years of days when its length is a multiple
    of 365 (365-day calendar from 1 January 2000), else as consecutive months from January
    2000, the only reading before 0.7.0 -- which took 365 undated days for 365 months
    (finding 3.18).
    """
    try:
        _ = da[time_dim].dt  # xarray raises AttributeError when the axis is not dates
        return da
    except (AttributeError, TypeError):
        pass
    n = int(da.sizes.get(time_dim, da[time_dim].size))
    if n >= 365 and n % 365 == 0:
        import cftime

        start = cftime.DatetimeNoLeap(2000, 1, 1)
        new_time = xr.date_range(
            start=start, periods=n, freq="D", calendar="noleap", use_cftime=True
        ).values
    else:
        new_time = pd.date_range("2000-01-01", periods=n, freq="MS")
    return da.assign_coords({time_dim: new_time})
