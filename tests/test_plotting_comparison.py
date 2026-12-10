import matplotlib
import numpy as np
import pytest
import xarray as xr

matplotlib.use("Agg")  # Use non-interactive backend for tests

# create_comparison_plot draws on a cartopy map axis -> needs the [viz] extra.
pytest.importorskip("cartopy")
pytestmark = pytest.mark.viz

from climclusterpy.viz import create_comparison_plot


def make_small_da():
    lats = [0.0, 1.0]
    lons = [10.0, 11.0]
    vals = np.array([[1.0, 2.0], [3.0, 4.0]])
    return xr.DataArray(
        vals, coords={"latitude": lats, "longitude": lons}, dims=["latitude", "longitude"]
    )


def test_create_comparison_plot(tmp_path):
    ds1 = make_small_da()
    ds2 = make_small_da()
    diff = (ds1 - ds2) * 100.0

    out = tmp_path / "out.png"
    # Should not raise
    create_comparison_plot(
        ds1_da=ds1,
        ds2_da=ds2,
        diff_da=diff,
        title_suffix="test",
        output_path=out,
        variable_name="VegC",
        font_size=8,
        outlier_percentile=95.0,
        convert_vegc_units=False,
    )

    assert out.exists()
