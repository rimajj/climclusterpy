"""Input handling fixed after the second review of 0.6.0 (external review,
partly found in an AI-assisted review): example data, console output, fields that cover
another area, units by role, dates."""

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import climclusterpy as ccp
from climclusterpy.features.climate import resolve_variable_dispatch_names


@pytest.fixture
def example(tmp_path):
    return ccp.write_example_inputs(str(tmp_path / "input"))


def _rewrite(path, change):
    with xr.open_dataset(path) as ds:
        ds = change(ds.load())
    ds.to_netcdf(path)


# --- example data and the stand-in model -------------------------------------------------


def test_tutorial_round_trip_with_the_packaged_example(example, tmp_path, capsys):
    clusters = ccp.create_clusters(
        climate=example.climate, static=example.static, n_clusters=6, output_dir=str(tmp_path / "c")
    )
    out = capsys.readouterr().out
    assert "Input: 8 x 8 grid, 64 cells" in out
    assert "Features: 64 cells" in out
    assert "Reduced grid: 6 clusters" in out
    assert "soil_code" in out.splitlines()[-1]  # every written field is listed
    assert len(out.strip().splitlines()) <= 6  # short by default
    model_output = ccp.run_toy_model(clusters, str(tmp_path / "model.nc"))
    full = ccp.reconstruct_original_grid(model_output, clusters=clusters)
    with xr.open_dataset(full.path) as ds, xr.open_dataset(model_output) as reduced:
        grid = ds["vegc"].isel(time=0).values
        values = np.sort(np.unique(reduced["vegc"].values[np.isfinite(reduced["vegc"].values)]))
    assert np.isfinite(grid).all()
    # every cell carries the value of one reduced-grid cell, and cells of one cluster the same
    assert np.isin(np.unique(grid), values).all()
    labels = clusters.labels["cluster_label"].to_numpy().reshape(grid.shape)
    for k in np.unique(labels):
        assert np.unique(grid[labels == k]).size == 1


def test_details_are_shown_at_debug_level(example, tmp_path, capsys):
    ccp.set_verbosity("debug")
    try:
        ccp.check_inputs(climate=example.climate)
        ccp.create_clusters(climate=example.climate, n_clusters=3, output_dir=str(tmp_path / "c"))
    finally:
        ccp.set_verbosity("info")
    assert "[FeatureFilter]" in capsys.readouterr().out


def test_written_files_open_without_a_fill_value_warning(example, tmp_path):
    clusters = ccp.create_clusters(
        climate=example.climate, static=example.static, n_clusters=4, output_dir=str(tmp_path / "c")
    )
    for name, path in clusters.netcdf_files.items():
        if name.startswith("__"):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with xr.open_dataset(path) as ds:
                ds[name].load()
        with xr.open_dataset(path, mask_and_scale=False) as raw:
            attrs = raw[name].attrs
            assert np.asarray(attrs["_FillValue"]).dtype == np.asarray(attrs["missing_value"]).dtype


def test_daily_example_data(tmp_path):
    example = ccp.write_example_inputs(
        str(tmp_path / "d"), n_lat=4, n_lon=5, n_years=1, step="daily"
    )
    with xr.open_dataset(example.climate["precipitation"]) as ds:
        assert ds.sizes == {"time": 365, "latitude": 4, "longitude": 5}


# --- a static field that covers a larger area --------------------------------------------


def _wider_soil(example, tmp_path, flip=False):
    """The example's soil depth on a 20 x 30 grid that contains the 8 x 8 climate grid."""
    lat = 37.0 + 0.5 * np.arange(20)
    lon = 6.0 + 0.5 * np.arange(30)
    data = np.add.outer(lat, lon).astype("float32")
    if flip:
        lat, data = lat[::-1], data[::-1]
    path = str(tmp_path / "wide_soil.nc")
    xr.Dataset({"depth": (("lat", "lon"), data)}, coords={"lat": lat, "lon": lon}).to_netcdf(path)
    return path


@pytest.mark.parametrize("flip", [False, True])
def test_field_on_a_larger_area_is_cut_to_the_grid(example, tmp_path, flip):
    wide = _wider_soil(example, tmp_path, flip)
    with xr.open_dataset(example.climate["temperature"]) as t:
        lat, lon = t["latitude"].values, t["longitude"].values
    cut = str(tmp_path / "cut.nc")
    xr.Dataset(
        {"depth": (("lat", "lon"), np.add.outer(lat, lon).astype("float32"))},
        coords={"lat": lat, "lon": lon},
    ).to_netcdf(cut)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # cutting to the grid is not a "grid mismatch"
        report = ccp.check_inputs(climate=example.climate, static={"depth": (wide, "continuous")})
    assert report.ok, report.problems
    assert report.facts["grid"]["n_land_cells"] == 64
    a = ccp.create_clusters(
        climate=example.climate, static={"depth": (wide, "continuous")}, n_clusters=5,
        output_dir=str(tmp_path / "a"),
    )  # fmt: skip
    b = ccp.create_clusters(
        climate=example.climate, static={"depth": (cut, "continuous")}, n_clusters=5,
        output_dir=str(tmp_path / "b"),
    )  # fmt: skip
    assert a.labels["cluster_label"].tolist() == b.labels["cluster_label"].tolist()
    with (
        xr.open_dataset(a.netcdf_files["depth"]) as fa,
        xr.open_dataset(b.netcdf_files["depth"]) as fb,
    ):
        np.testing.assert_array_equal(fa["depth"].values, fb["depth"].values)


def test_field_somewhere_else_names_the_field_and_both_grids(example, tmp_path):
    path = str(tmp_path / "far.nc")
    xr.Dataset(
        {"elev": (("lat", "lon"), np.ones((3, 4), "float32"))},
        coords={"lat": [-10.0, -9.5, -9.0], "lon": [100.0, 100.5, 101.0, 101.5]},
    ).to_netcdf(path)
    report = ccp.check_inputs(climate=example.climate, static={"elev": (path, "continuous")})
    assert not report.ok
    text = report.problems[0]
    assert "'elev'" in text and "3 x 4" in text and "8 x 8" in text and "broadcast" not in text


def test_masks_are_combined_by_coordinate_not_by_position(example, tmp_path):
    # temperature has no data in the row at 41.0 N; precipitation is stored north to south
    def hole(ds):
        ds["temperature"].loc[{"latitude": 41.0}] = np.nan
        return ds

    _rewrite(example.climate["temperature"], hole)
    _rewrite(example.climate["precipitation"], lambda ds: ds.isel(latitude=slice(None, None, -1)))
    report = ccp.check_inputs(
        climate={k: example.climate[k] for k in ("temperature", "precipitation")}
    )
    assert report.ok, report.problems
    assert report.facts["grid"]["n_land_cells"] == 56
    clusters = ccp.create_clusters(
        climate={k: example.climate[k] for k in ("temperature", "precipitation")},
        n_clusters=3,
        output_dir=str(tmp_path / "c"),
    )
    assert 41.0 not in set(clusters.labels["latitude"].round(3))
    assert 43.0 in set(clusters.labels["latitude"].round(3))


# --- the report of check_inputs ---------------------------------------------------------


def test_report_lists_static_fields_and_cells_left_out(example):
    def sea(ds):
        ds["soil_code"] = ds["soil_code"].astype("float32")
        ds["soil_code"][0, :5] = np.nan
        return ds

    _rewrite(example.paths["soil_code"], sea)
    report = ccp.check_inputs(climate=example.climate, static=example.static)
    assert report.facts["grid"]["n_land_cells"] == 59
    assert report.facts["left_out"] == {"soil_code": 5}
    assert report.facts["static"]["soil_code"]["kind"] == "categorical"
    assert report.facts["static"]["soil_code"]["classes"] == [1.0, 2.0, 3.0]
    text = str(report)
    assert "soil_code: categorical, 3 classes (1, 2, 3), 59 cells with data" in text
    assert "soil_depth: continuous, range 0.5 to 2" in text
    assert "5 cell(s) that have data in every other field have no soil_code data" in text


# --- units ------------------------------------------------------------------------------


def _as_flux(ds, units="kg m-2 s-1"):
    seconds = np.array([t.daysinmonth for t in ds["time"].values], "float64") * 86400.0
    ds["precipitation"] = (ds["precipitation"] / seconds[:, None, None]).astype("float32")
    if units:
        ds["precipitation"].attrs["units"] = units
    else:
        ds["precipitation"].attrs.pop("units", None)
    return ds


def test_flux_with_a_units_attribute_is_converted_for_the_features(example, tmp_path, capsys):
    mm = ccp.create_clusters(climate=example.climate, n_clusters=5, output_dir=str(tmp_path / "mm"))
    _rewrite(example.climate["precipitation"], _as_flux)
    report = ccp.check_inputs(climate=example.climate)
    assert report.ok, report.problems
    assert "converted to mm per time step" in str(report)
    capsys.readouterr()
    flux = ccp.create_clusters(
        climate=example.climate, n_clusters=5, output_dir=str(tmp_path / "flux")
    )
    assert "Precipitation is a flux" in capsys.readouterr().out
    assert flux.feature_columns == mm.feature_columns
    np.testing.assert_allclose(
        flux.features[flux.feature_columns], mm.features[mm.feature_columns], atol=2e-3
    )
    # the written file keeps the input's values
    with xr.open_dataset(flux.netcdf_files["precipitation"]) as ds:
        assert float(ds["precipitation"].max()) < 1e-3


def test_flux_without_units_is_still_a_problem_under_any_field_name(example):
    _rewrite(example.climate["precipitation"], lambda ds: _as_flux(ds, units=None))
    report = ccp.check_inputs(climate={"tas": example.climate["temperature"], "pr": example.climate["precipitation"]})  # fmt: skip
    assert not report.ok
    assert "field 'pr'" in report.problems[0] and "looks like a flux" in report.problems[0]


def test_unit_checks_apply_to_fields_recognised_under_other_names(example):
    def hot(ds):
        ds["temperature"] = ds["temperature"] * 0 + 120.0
        return ds

    _rewrite(example.climate["temperature"], hot)
    report = ccp.check_inputs(climate={"tas": example.climate["temperature"]})
    assert any("neither" in p and "field 'tas'" in p for p in report.problems)


def test_dry_start_is_not_taken_for_a_flux(tmp_path):
    example = ccp.write_example_inputs(
        str(tmp_path / "d"), n_lat=3, n_lon=3, n_years=1, step="daily"
    )

    def dry_start(ds):
        ds["precipitation"][:60] = 0.0
        return ds

    _rewrite(example.climate["precipitation"], dry_start)
    report = ccp.check_inputs(climate=example.climate)
    assert report.ok, report.problems

    _rewrite(example.climate["precipitation"], lambda ds: ds * 0.0)
    report = ccp.check_inputs(climate=example.climate)
    assert report.ok, report.problems
    assert any("precipitation is 0 on every land cell" in w for w in report.warnings)


# --- which field is which ---------------------------------------------------------------


def _field(name):
    time = xr.date_range("2001-01-01", periods=2, freq="MS", use_cftime=True)
    return xr.Dataset({name: (("time",), np.zeros(2))}, coords={"time": time})


def test_roles_need_whole_names():
    names = ["pressure", "precipitation", "tasmax", "prsn", "vapour_pressure_deficit",
             "specific_humidity", "air_temperature", "pr_daily"]  # fmt: skip
    roles = resolve_variable_dispatch_names({n: _field(n) for n in names})
    assert roles["precipitation"] == "pr"  # the whole-name match wins over 'pr_daily'
    assert roles["air_temperature"] == "tas"
    for other in ("pressure", "tasmax", "prsn", "vapour_pressure_deficit", "specific_humidity", "pr_daily"):  # fmt: skip
        assert roles[other] == other


@pytest.mark.parametrize(
    "name, role", [("t2m", "tas"), ("tp", "pr"), ("SWdown", "rsds"), ("LWdown", "rlds")]
)
def test_documented_names_are_recognised(name, role):
    assert resolve_variable_dispatch_names({name: _field(name)})[name] == role


def test_name_in_the_file_is_recognised(example, tmp_path):
    _rewrite(example.climate["temperature"], lambda ds: ds.rename(temperature="t2m") + 273.15)
    clusters = ccp.create_clusters(
        climate={
            "warmth": example.climate["temperature"],
            "rain": example.climate["precipitation"],
        },
        n_clusters=3,
        output_dir=str(tmp_path / "c"),
    )
    assert any(c.startswith("tas_") for c in clusters.features.columns)


def test_two_fields_with_the_same_role_are_refused():
    with pytest.raises(ValueError, match="only one field can have that role"):
        resolve_variable_dispatch_names(
            {"tas": _field("tas"), "temperature": _field("temperature")}
        )


# --- dates ------------------------------------------------------------------------------


def test_fields_covering_different_years_are_a_problem(example, tmp_path):
    def later(ds):
        return ds.assign_coords(
            time=xr.date_range("2011-01-01", periods=ds.sizes["time"], freq="MS", calendar="noleap", use_cftime=True)
        )  # fmt: skip

    _rewrite(example.climate["precipitation"], later)
    report = ccp.check_inputs(climate=example.climate)
    assert any("do not cover the same dates" in p and "2011-01-01" in p for p in report.problems)
    with pytest.raises(ValueError, match="do not cover the same dates"):
        ccp.create_clusters(climate=example.climate, n_clusters=3, output_dir=str(tmp_path / "c"))


# --- gaps -------------------------------------------------------------------------------


def test_a_series_with_gaps_is_refused_and_named(example, tmp_path):
    def gap(ds):
        ds["precipitation"][5:20, 2, 3] = np.nan
        return ds

    _rewrite(example.climate["precipitation"], gap)
    with pytest.raises(ValueError, match=r"'pr' has missing values at some time steps in 1 cell"):
        ccp.create_clusters(
            climate=example.climate, n_clusters=3, output_dir=str(tmp_path / "c"),
            land_mask=None, grid=pd.DataFrame(
                {"lat": np.repeat(40 + 0.5 * np.arange(8), 8), "lon": np.tile(10 + 0.5 * np.arange(8), 8)}
            ),
        )  # fmt: skip
