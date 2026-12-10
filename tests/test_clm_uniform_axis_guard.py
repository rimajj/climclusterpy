"""The guard that makes handing a grid to cdf2clm/cdf2soil safe.

Both tools take each axis's step from its first and last coordinate only
(``lpjml:src/netcdf/getlatlon_netcdf.c:81-94``) and never look at the interior, so an
unevenly spaced latitude axis gives every cell the wrong row's data with no warning and no
non-zero exit status. ``assert_uniform_axes`` is the check that turns that silent wrong
answer into a failure.

These tests pin the guard itself, not the binaries — nothing here shells out, so they run
anywhere.
"""

from typing import ClassVar

import numpy as np
import pytest
import xarray as xr

from climclusterpy import assert_uniform_axes
from climclusterpy.io.clm import UNIFORM_AXIS_TOLERANCE_DEG


def _write(tmp_path, lats, lons, name="grid.nc"):
    lats = np.asarray(lats, dtype="float64")
    lons = np.asarray(lons, dtype="float64")
    ds = xr.Dataset(
        {"soil_code": (("lat", "lon"), np.ones((lats.size, lons.size), dtype="float32"))},
        coords={"lat": ("lat", lats), "lon": ("lon", lons)},
    )
    path = tmp_path / name
    ds.to_netcdf(path)
    return str(path)


def test_uniform_axes_pass_and_report_their_step(tmp_path):
    path = _write(tmp_path, np.arange(-10.25, 10.25, 0.5), np.arange(0.25, 5.25, 0.5))
    steps = assert_uniform_axes(path)
    assert steps["lat"] == pytest.approx(0.5)
    assert steps["lon"] == pytest.approx(0.5)


def test_a_single_uneven_step_fails_and_the_message_names_it(tmp_path):
    lats = np.arange(-10.25, 10.25, 0.5)
    lats[7] += 0.25  # one row out of place — the case the tools cannot see
    path = _write(tmp_path, lats, np.arange(0.25, 2.25, 0.5))

    with pytest.raises(ValueError) as excinfo:
        assert_uniform_axes(path)
    message = str(excinfo.value)
    assert "'lat'" in message
    assert "not uniformly spaced" in message
    # Actionable: it names where, both steps, and the way out.
    assert "index 6" in message
    assert "build_reduced_grid" in message


def test_longitude_is_guarded_too(tmp_path):
    lons = np.arange(0.25, 6.25, 0.5)
    lons[3] += 0.1
    path = _write(tmp_path, np.arange(-2.25, 2.25, 0.5), lons)
    with pytest.raises(ValueError, match="'lon'"):
        assert_uniform_axes(path)


def test_the_lattice_snap_measured_on_disk_would_trip_the_guard(tmp_path):
    """The adaptive lattice search snaps axes by 0.0003-0.00125 deg on real grids.

    The default tolerance is deliberately below that, so an axis carrying the snap is
    rejected rather than converted. If this test ever fails because the tolerance was
    raised, the hazard is back.
    """
    lats = np.arange(-10.25, 10.25, 0.5)
    lats[5] += 0.00125
    path = _write(tmp_path, lats, np.arange(0.25, 2.25, 0.5))
    assert 0.00125 > UNIFORM_AXIS_TOLERANCE_DEG
    with pytest.raises(ValueError):
        assert_uniform_axes(path)


def test_float32_storage_of_a_uniform_axis_does_not_trip_it(tmp_path):
    """The other side of the tolerance: representation noise must not read as a defect.

    A uniform axis stored as float32 near the poles has steps that differ from each other
    in the last bits. That is not a non-uniform grid and must not fail.
    """
    lats = np.arange(60.25, 89.75, 0.5).astype("float32").astype("float64")
    path = _write(tmp_path, lats, np.arange(0.25, 2.25, 0.5))
    steps = assert_uniform_axes(path)
    assert steps["lat"] == pytest.approx(0.5, abs=1e-4)


def test_an_axis_with_no_interior_cannot_disagree_with_itself(tmp_path):
    """Two points define a step; there is nothing for the endpoints to hide."""
    path = _write(tmp_path, np.array([0.25, 0.75]), np.array([0.25, 0.75]))
    steps = assert_uniform_axes(path)
    assert steps["lat"] == pytest.approx(0.5)


def test_a_descending_axis_is_uniform_too(tmp_path):
    """Sign of the step is not the question; constancy is."""
    path = _write(tmp_path, np.arange(10.25, -10.25, -0.5), np.arange(0.25, 2.25, 0.5))
    steps = assert_uniform_axes(path)
    assert steps["lat"] == pytest.approx(-0.5)


def test_named_latitude_longitude_coordinates_are_found(tmp_path):
    """The reduced grids write `latitude`/`longitude`, not `lat`/`lon`."""
    lats = np.arange(-2.25, 2.25, 0.5)
    lats[2] += 0.3
    ds = xr.Dataset(
        {"temperature": (("latitude", "longitude"), np.ones((lats.size, 2), "float32"))},
        coords={"latitude": ("latitude", lats), "longitude": ("longitude", [0.25, 0.75])},
    )
    path = tmp_path / "named.nc"
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match="'latitude'"):
        assert_uniform_axes(str(path))


# --------------------------------------------------------------------------------------------
# which file defines the grid: soil_code_file= instead of a file-name match
# --------------------------------------------------------------------------------------------


class _FakeConverter:
    calls: ClassVar[list] = []

    def __init__(self, **kwargs):
        pass

    def convert_soil_code(self, path, output_dir, var_name=None):
        _FakeConverter.calls.append(("soil", path))
        return {"grid_file": str(output_dir) + "/grid.clm"}

    def convert_climate_file(self, path, grid_file, output_dir):
        _FakeConverter.calls.append(("climate", path))
        return path + ".clm"


@pytest.fixture
def fake_converter(monkeypatch):
    import climclusterpy.io.clm as clm

    _FakeConverter.calls = []
    monkeypatch.setattr(clm, "CLMConverter", _FakeConverter)
    return _FakeConverter.calls


def _touch(tmp_path, *names):
    for name in names:
        (tmp_path / name).write_bytes(b"")
    return [str(tmp_path / n) for n in names]


def test_soil_code_file_names_the_grid_whatever_the_file_names(tmp_path, fake_converter):
    from climclusterpy import convert_netcdf_to_clm

    soil, tas = _touch(tmp_path, "texture_v2.nc", "tas.nc")
    out = convert_netcdf_to_clm([soil, tas], str(tmp_path), soil_code_file=soil)
    assert fake_converter == [("soil", soil), ("climate", tas)]
    assert out[soil].endswith("grid.clm")


def test_two_name_matches_are_refused_not_guessed(tmp_path, fake_converter):
    from climclusterpy import convert_netcdf_to_clm

    files = _touch(tmp_path, "soil_code.nc", "soil_code_old.nc", "tas.nc")
    with pytest.raises(RuntimeError, match="soil_code_file="):
        convert_netcdf_to_clm(files, str(tmp_path))
    assert fake_converter == []


def test_a_missing_grid_file_is_an_error_not_a_fallback(tmp_path, fake_converter):
    from climclusterpy import convert_netcdf_to_clm

    files = _touch(tmp_path, "soil_code.nc", "tas.nc")
    with pytest.raises(FileNotFoundError, match="grid_file not found"):
        convert_netcdf_to_clm(files, str(tmp_path), grid_file=str(tmp_path / "nope.clm"))
    with pytest.raises(ValueError, match="not both"):
        convert_netcdf_to_clm(files, str(tmp_path), grid_file=files[0], soil_code_file=files[0])
