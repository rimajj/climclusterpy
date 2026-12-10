"""Coordinate naming, rounding and grid-compatibility checks in ``climclusterpy.data.coords``.

Every module joins grids through these helpers, so the tests pin the exact values and the
wording of the errors a user sees when two grids disagree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy.data import coords as C


def _grid(lat, lon, lat_name="latitude", lon_name="longitude", var="v"):
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    data = np.arange(lat.size * lon.size, dtype=float).reshape(lat.size, lon.size)
    return xr.Dataset({var: ((lat_name, lon_name), data)}, coords={lat_name: lat, lon_name: lon})


# --- constants ---------------------------------------------------------------


def test_canonical_names_are_probed_first_and_precision_is_five_decimals_in_float32():
    assert C.LAT_NAMES[0] == "latitude"
    assert C.LON_NAMES[0] == "longitude"
    assert C.LAT_NAMES == ["latitude", "lat", "Latitude", "LAT"]
    assert C.LON_NAMES == ["longitude", "lon", "Longitude", "LON"]
    assert C.COORD_PRECISION == 5
    assert C.COORD_DTYPE is np.float32


# --- get_lat_lon_coords --------------------------------------------------------


def test_get_lat_lon_coords_returns_canonical_coordinate_values():
    ds = _grid([1.0, 2.0], [10.0, 11.0, 12.0])
    lat, lon = C.get_lat_lon_coords(ds, "x")
    np.testing.assert_array_equal(lat, [1.0, 2.0])
    np.testing.assert_array_equal(lon, [10.0, 11.0, 12.0])


@pytest.mark.parametrize(
    ("lat_name", "lon_name"),
    [("lat", "lon"), ("Latitude", "Longitude"), ("LAT", "LON"), ("latitude", "lon")],
)
def test_get_lat_lon_coords_accepts_every_listed_name_variant(lat_name, lon_name):
    ds = _grid([5.0, 6.0], [7.0], lat_name=lat_name, lon_name=lon_name)
    lat, lon = C.get_lat_lon_coords(ds, "x")
    np.testing.assert_array_equal(lat, [5.0, 6.0])
    np.testing.assert_array_equal(lon, [7.0])


def test_get_lat_lon_coords_works_on_a_dataarray():
    da = _grid([1.0, 2.0], [3.0], lat_name="lat", lon_name="lon")["v"]
    lat, lon = C.get_lat_lon_coords(da, "x")
    np.testing.assert_array_equal(lat, [1.0, 2.0])
    np.testing.assert_array_equal(lon, [3.0])


def test_get_lat_lon_coords_names_the_dataset_and_lists_coordinates_when_latitude_is_missing():
    ds = _grid([1.0], [2.0], lat_name="y", lon_name="lon")
    with pytest.raises(ValueError, match="latitude coordinate in soil_code") as exc:
        C.get_lat_lon_coords(ds, "soil_code")
    assert "'y'" in str(exc.value) and "'lon'" in str(exc.value)


def test_get_lat_lon_coords_names_the_dataset_when_longitude_is_missing():
    ds = _grid([1.0], [2.0], lat_name="lat", lon_name="x")
    with pytest.raises(ValueError, match="longitude coordinate in temperature") as exc:
        C.get_lat_lon_coords(ds, "temperature")
    assert "'x'" in str(exc.value)


# --- check_grid_compatibility ---------------------------------------------------


def test_identical_grids_pass_the_compatibility_check_even_with_different_coordinate_names():
    a = _grid([0.0, 0.5], [10.0, 10.5])
    b = _grid([0.0, 0.5], [10.0, 10.5], lat_name="lat", lon_name="lon")
    assert C.check_grid_compatibility(a, b, "a", "b") is None


def test_shifted_latitude_reports_both_axes_and_the_first_differing_index():
    a = _grid([0.0, 0.5, 1.0], [10.0])
    b = _grid([0.0, 0.5, 1.5], [10.0])
    with pytest.raises(ValueError) as exc:
        C.check_grid_compatibility(a, b, "precipitation", "soil_code")
    msg = str(exc.value)
    assert "precipitation and soil_code are not on the same grid (latitude differs)" in msg
    assert "precipitation: 3 values from 0 to 1, step 0.5" in msg
    assert "soil_code: 3 values from 0 to 1.5, step 0.75" in msg
    assert "First difference at index 2: 1 vs 1.5." in msg
    assert "regrid the offending file first" in msg


def test_a_reversed_latitude_axis_is_reported_as_running_in_opposite_directions():
    a = _grid([0.0, 0.5, 1.0], [10.0])
    b = _grid([1.0, 0.5, 0.0], [10.0])
    with pytest.raises(ValueError, match="The latitude axis runs in opposite directions"):
        C.check_grid_compatibility(a, b, "a", "b")


def test_a_longitude_axis_of_different_length_is_reported_without_an_index():
    a = _grid([0.0], [10.0, 10.5])
    b = _grid([0.0], [10.0, 10.5, 11.0])
    with pytest.raises(ValueError, match=r"\(longitude differs\)") as exc:
        C.check_grid_compatibility(a, b, "a", "b")
    msg = str(exc.value)
    assert "a: 2 values from 10 to 10.5, step 0.5; b: 3 values from 10 to 11, step 0.5." in msg
    assert "First difference" not in msg
    assert "opposite directions" not in msg


def test_a_single_cell_axis_is_described_without_a_step_and_an_empty_one_as_zero_values():
    assert C._describe_axis(np.array([3.25])) == "1 values from 3.25 to 3.25"
    assert C._describe_axis(np.array([])) == "0 values"
    text = C._describe_axis_difference("latitude", np.array([]), np.array([1.0]), "a", "b")
    assert text == "a: 0 values; b: 1 values from 1 to 1."


def test_float_noise_in_the_last_digit_is_enough_to_fail_the_compatibility_check():
    """The check is exact on purpose; coordinates must be standardized before comparing."""
    a = _grid([0.1, 0.2], [0.0])
    b = _grid([0.1 + 1e-12, 0.2], [0.0])
    with pytest.raises(ValueError, match="First difference at index 0"):
        C.check_grid_compatibility(a, b, "a", "b")
    sa = C.standardize_dataset_coordinates(a)
    sb = C.standardize_dataset_coordinates(b)
    C.check_grid_compatibility(sa, sb, "a", "b")


# --- regrid_to_reference -------------------------------------------------------


def test_regrid_to_reference_takes_the_nearest_value_onto_the_reference_grid():
    src = _grid([0.0, 1.0, 2.0], [10.0, 11.0])
    ref = _grid([0.1, 1.9], [10.9])
    out = C.regrid_to_reference(src, ref)
    np.testing.assert_array_equal(out["latitude"].values, [0.1, 1.9])
    np.testing.assert_array_equal(out["longitude"].values, [10.9])
    # nearest source cells: (0, 11) -> 1 and (2, 11) -> 5
    np.testing.assert_array_equal(out["v"].values, [[1.0], [5.0]])


def test_regrid_to_reference_linear_method_interpolates():
    src = _grid([0.0, 1.0], [10.0, 11.0])
    ref = _grid([0.5], [10.5])
    out = C.regrid_to_reference(src, ref, method="linear")
    assert float(out["v"].values[0, 0]) == pytest.approx(1.5)


def test_regrid_to_reference_handles_short_coordinate_names_on_both_sides():
    src = _grid([0.0, 1.0, 2.0], [10.0, 11.0], lat_name="lat", lon_name="lon")
    ref = _grid([2.0], [10.0], lat_name="LAT", lon_name="LON")
    out = C.regrid_to_reference(src, ref)
    assert "lat" in out.coords and "lon" in out.coords
    np.testing.assert_array_equal(out["v"].values, [[4.0]])


def test_regrid_to_reference_refuses_data_without_recognizable_coordinates():
    src = _grid([0.0, 1.0], [10.0], lat_name="y", lon_name="x")
    ref = _grid([0.0], [10.0])
    with pytest.raises(ValueError, match="Could not find lat/lon coordinates in data_to_regrid"):
        C.regrid_to_reference(src, ref)


# --- standardize_dataset_coordinates ------------------------------------------


def test_standardize_dataset_coordinates_rounds_to_five_decimals_in_float32():
    ds = _grid([0.123456789, -45.000004], [0.0])
    out = C.standardize_dataset_coordinates(ds)
    assert out["latitude"].dtype == np.float32
    assert out["longitude"].dtype == np.float32
    np.testing.assert_allclose(out["latitude"].values, [0.12346, -45.0], atol=1e-6)


def test_standardize_dataset_coordinates_honours_precision_and_dtype_arguments():
    ds = _grid([0.123456789], [1.987654321])
    out = C.standardize_dataset_coordinates(ds, precision=2, dtype=np.float64)
    assert out["latitude"].dtype == np.float64
    assert out["latitude"].values.tolist() == [0.12]
    assert out["longitude"].values.tolist() == [1.99]


def test_standardize_dataset_coordinates_uses_explicitly_named_coordinates():
    ds = _grid([1.0, 2.0], [10.0, 200.0], lat_name="y", lon_name="x")
    out = C.standardize_dataset_coordinates(ds, lat_coord_name="y", lon_coord_name="x")
    assert set(out.dims) == {"latitude", "longitude"}
    assert "y" not in out.coords and "x" not in out.coords
    np.testing.assert_allclose(out["longitude"].values, [10.0, -160.0])
    np.testing.assert_array_equal(out["v"].values, ds["v"].values)


def test_standardize_dataset_coordinates_raises_keyerror_for_an_explicit_name_not_present():
    ds = _grid([1.0], [2.0])
    with pytest.raises(KeyError):
        C.standardize_dataset_coordinates(ds, lat_coord_name="nope")


def test_standardize_dataset_coordinates_names_the_missing_longitude():
    ds = _grid([1.0], [2.0], lat_name="lat", lon_name="x")
    with pytest.raises(ValueError, match="Could not find a longitude coordinate") as exc:
        C.standardize_dataset_coordinates(ds)
    assert "ds.rename({'<yours>': 'longitude'})" in str(exc.value)


def test_standardize_dataset_coordinates_keeps_180_and_shifts_only_values_above_it():
    ds = _grid([0.0], [0.0, 179.5, 180.0, 180.5, 359.5])
    out = C.standardize_dataset_coordinates(ds)
    np.testing.assert_allclose(out["longitude"].values, [0.0, 179.5, 180.0, -179.5, -0.5])


def test_standardize_dataset_coordinates_does_not_resort_a_0_to_360_grid():
    ds = _grid([0.0], [90.0, 270.0])
    out = C.standardize_dataset_coordinates(ds)
    np.testing.assert_allclose(out["longitude"].values, [90.0, -90.0])
    np.testing.assert_array_equal(out["v"].values, [[0.0, 1.0]])


def test_standardize_dataset_coordinates_leaves_the_input_untouched():
    ds = _grid([0.123456789], [350.0], lat_name="lat", lon_name="lon")
    C.standardize_dataset_coordinates(ds)
    assert "lat" in ds.coords and "latitude" not in ds.coords
    assert ds["lat"].dtype == np.float64
    assert ds["lon"].values.tolist() == [350.0]


def test_standardize_dataset_coordinates_prefers_the_canonical_name_when_both_exist():
    ds = _grid([1.0], [2.0])
    ds = ds.assign_coords(lat=("latitude", [99.0]))
    out = C.standardize_dataset_coordinates(ds)
    assert out["latitude"].values.tolist() == [1.0]
    assert out["lat"].values.tolist() == [99.0]


# --- standardize_coordinates --------------------------------------------------


def test_standardize_coordinates_does_not_shift_longitudes_above_180():
    out = C.standardize_coordinates([350.25, 180.5])
    np.testing.assert_allclose(out, [350.25, 180.5])


def test_standardize_coordinates_honours_precision_and_dtype():
    out = C.standardize_coordinates(np.array([1.23456789]), precision=3, dtype=np.float64)
    assert out.dtype == np.float64
    assert out.tolist() == [1.235]


def test_standardize_coordinates_ignores_the_name_argument():
    a = C.standardize_coordinates([0.1234567], name="latitude")
    b = C.standardize_coordinates([0.1234567])
    np.testing.assert_array_equal(a, b)


def test_standardize_coordinates_rounds_a_series_and_keeps_its_float32_values():
    s = pd.Series([0.1234567, 2.0000049], index=["a", "b"], name="lon")
    out = C.standardize_coordinates(s)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out.to_numpy(), [0.12346, 2.0], atol=1e-6)
    assert list(out.index) == ["a", "b"]


def test_standardized_values_from_both_helpers_compare_equal():
    """A dataset and a table of the same cells must give byte-equal coordinates to join on."""
    raw = [12.3456789, -0.0000041, 45.25]
    ds = _grid(raw, [0.0])
    from_ds = C.standardize_dataset_coordinates(ds)["latitude"].values
    from_list = C.standardize_coordinates(raw)
    np.testing.assert_array_equal(from_ds, from_list)
