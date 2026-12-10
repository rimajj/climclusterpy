"""Daily precipitation goes into calendar months by its dates, whatever day the record starts."""

import numpy as np
import pytest
import xarray as xr

from climclusterpy.features.climate import DAYS_PER_MONTH, _summarize_precipitation


def _month_valued_series(start, n_days, calendar):
    """One cell whose value on every day is the number of that day's month."""
    time = xr.date_range(start, periods=n_days, freq="D", calendar=calendar, use_cftime=True)
    values = np.array([t.month for t in time.values], dtype="float32")
    da = xr.DataArray(values[:, None, None], dims=("time", "latitude", "longitude"))
    da = da.assign_coords(time=time)
    return da, values[None, :]


def _monthly_totals(da, flat):
    feats = _summarize_precipitation(da, flat, "pr")
    return np.array([feats[f"pr_month_{m:02d}"][0] for m in range(1, 13)])


@pytest.mark.parametrize("start", ["2001-01-01", "2001-03-01", "2001-07-01", "2001-10-17"])
@pytest.mark.parametrize("calendar", ["noleap", "standard"])
def test_each_month_gets_its_own_days(start, calendar):
    da, flat = _month_valued_series(start, 3 * 365 + 40, calendar)
    expected = np.arange(1, 13) * np.array(DAYS_PER_MONTH)
    np.testing.assert_allclose(_monthly_totals(da, flat), expected)


def test_360_day_calendar_has_thirty_days_in_every_month():
    da, flat = _month_valued_series("2001-01-01", 4 * 360, "360_day")
    np.testing.assert_allclose(_monthly_totals(da, flat), np.arange(1, 13) * 30.0)


def test_record_shorter_than_every_month_says_which_months_are_missing():
    # 300 days from 10 February never hold a whole January or February
    da, flat = _month_valued_series("2001-02-10", 300, "noleap")
    with pytest.raises(ValueError, match="no complete calendar month"):
        _summarize_precipitation(da, flat, "pr")


def test_sub_daily_precipitation_is_refused():
    time = xr.date_range("2001-01-01", periods=4 * 800, freq="6h", use_cftime=True)
    da = xr.DataArray(np.ones((time.size, 1, 1), "float32"), dims=("time", "latitude", "longitude"))
    da = da.assign_coords(time=time)
    with pytest.raises(ValueError, match="add the sub-daily values up to"):
        _summarize_precipitation(da, np.ones((1, time.size), "float32"), "pr")


def test_dated_annual_values_are_not_taken_for_months():
    """24 annual values with dates are refused, not read as two years of months (3.17)."""
    import numpy as np
    import pandas as pd
    import pytest
    import xarray as xr

    from climclusterpy.features.climate import _monthly_climatology_by_date

    time = pd.date_range("2000-01-01", periods=24, freq="YS")
    da = xr.DataArray(np.ones((24, 1)), dims=("time", "cell"), coords={"time": time}, name="tas")
    with pytest.raises(ValueError, match=r"calendar month\(s\) \[2, 3"):
        _monthly_climatology_by_date(da, np.ones((1, 24)))
    # 18 months from July cover every calendar month: fine
    time = pd.date_range("2000-07-31", periods=18, freq="ME")
    da = xr.DataArray(np.arange(18.0)[:, None], dims=("time", "cell"), coords={"time": time})
    out = _monthly_climatology_by_date(da, np.arange(18.0)[None, :])
    assert out.shape == (1, 12) and out[0, 6] == pytest.approx((0 + 12) / 2)
