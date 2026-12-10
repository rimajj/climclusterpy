"""The mistakes a user makes, and what the package says about them.

Each test here is a case that used to finish without complaint and a wrong answer, or stop
with a message from deep inside numpy/xarray/scikit-learn. They pin the behaviour a user
relies on: a wrong input stops the run, and the message says which input, what was
expected, and how to fix it.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import (
    DataRegistry,
    assert_uniform_axes,
    check_inputs,
    cluster_matrix,
    create_clusters,
    load_clusters,
    reconstruct_original_grid,
)

_KW = {"n_jobs": 1}


@pytest.fixture
def data_dir(synthetic_paths, synthetic_dir):
    """The folder holding freshly written synthetic climate + soil NetCDFs."""
    return synthetic_dir


def _rewrite(directory, name, change):
    path = os.path.join(directory, f"{name}.nc")
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    os.remove(path)
    change(ds).to_netcdf(path)


def _model_output(clusters, path, *, lat="lat", lon="lon", flip=False):
    """Stand in for the vegetation model: one value (100 x label) per cluster, NaN elsewhere."""
    with xr.open_dataset(clusters.netcdf_files["temperature"]) as ds:
        grid = ds["cluster_label"].load()
    values = np.where(grid.values >= 0, grid.values * 100.0, np.nan).astype("float32")
    lats = grid["latitude"].values
    if flip:
        values, lats = values[::-1], lats[::-1]
    xr.Dataset(
        {"vegc": (("time", lat, lon), np.broadcast_to(values, (2, *values.shape)).copy())},
        coords={"time": [0, 1], lat: lats, lon: grid["longitude"].values},
    ).to_netcdf(path)
    return path


def _own_cluster_fraction(result, clusters):
    with xr.open_dataset(result.path) as ds:
        rec = ds["vegc"].load().values
    pos = np.argwhere(clusters.registry.get_valid_mask())
    got = np.array([rec[0, i, j] for i, j in pos])
    return float(np.mean(np.isclose(got, clusters.labels["cluster_label"].to_numpy() * 100.0)))


@pytest.fixture
def runs(data_dir, tmp_path):
    """Two runs on the same input with different cluster counts."""
    c6 = create_clusters(data_dir, 6, output_dir=str(tmp_path / "c6"), **_KW)
    c4 = create_clusters(data_dir, 4, output_dir=str(tmp_path / "c4"), **_KW)
    return c6, c4


# --- reconstruction: output and mapping must belong together -------------------------------


class TestReconstructionConsistency:
    def test_output_of_another_run_is_refused(self, runs, tmp_path):
        c6, c4 = runs
        out = _model_output(c4, str(tmp_path / "k4.nc"))
        with pytest.raises(
            ValueError,
            match=r"not produced on the reduced grid|produced on a different reduced grid",
        ):
            reconstruct_original_grid(out, clusters=c6, output_dir=str(tmp_path / "r"))

    def test_mapping_files_of_another_run_are_refused(self, runs, tmp_path):
        c6, c4 = runs
        out = _model_output(c6, str(tmp_path / "k6.nc"))
        with pytest.raises(ValueError, match=r"no cluster|not produced on the reduced grid"):
            reconstruct_original_grid(
                out,
                registry=c6.registry,
                id_mapping_csv=c4.id_mapping_csv,
                compact_map_csv=c4.compact_map_csv,
                output_dir=str(tmp_path / "r"),
            )

    def test_mixed_mapping_pair_is_refused(self, runs, tmp_path):
        c6, c4 = runs
        out = _model_output(c6, str(tmp_path / "k6.nc"))
        with pytest.raises(ValueError, match="do not belong to the same reduced grid"):
            reconstruct_original_grid(
                out,
                registry=c6.registry,
                id_mapping_csv=c6.id_mapping_csv,
                compact_map_csv=c4.compact_map_csv,
                output_dir=str(tmp_path / "r"),
            )

    def test_package_dimension_names_are_accepted(self, runs, tmp_path):
        c6, _ = runs
        out = _model_output(c6, str(tmp_path / "ll.nc"), lat="latitude", lon="longitude")
        result = reconstruct_original_grid(out, clusters=c6, output_dir=str(tmp_path / "r"))
        assert _own_cluster_fraction(result, c6) == 1.0

    def test_flipped_latitude_axis_is_still_placed_correctly(self, runs, tmp_path):
        c6, _ = runs
        out = _model_output(c6, str(tmp_path / "flip.nc"), flip=True)
        result = reconstruct_original_grid(out, clusters=c6, output_dir=str(tmp_path / "r"))
        assert _own_cluster_fraction(result, c6) == 1.0

    def test_unknown_dimension_names_say_what_is_accepted(self, runs, tmp_path):
        c6, _ = runs
        out = _model_output(c6, str(tmp_path / "y.nc"), lat="y")
        with pytest.raises(ValueError, match="'lat'/'lon'"):
            reconstruct_original_grid(out, clusters=c6, output_dir=str(tmp_path / "r"))

    def test_rerun_into_the_same_folder_replaces_the_position_table(self, data_dir, tmp_path):
        """A second run with another layout must not keep the first run's position table."""
        out_dir = str(tmp_path / "same")
        create_clusters(data_dir, 6, output_dir=out_dir, **_KW)
        second = create_clusters(data_dir, 6, output_dir=out_dir, linkage_method="single", **_KW)
        out = _model_output(second, str(tmp_path / "second.nc"))
        result = reconstruct_original_grid(out, clusters=second, output_dir=str(tmp_path / "r"))
        assert _own_cluster_fraction(result, second) == 1.0


# --- picking a run back up in a later session -----------------------------------------------


class TestResume:
    def test_load_clusters_round_trip(self, runs, tmp_path):
        c6, _ = runs
        again = load_clusters(c6.output_dir)
        assert again.n_clusters == c6.n_clusters
        pd.testing.assert_frame_equal(
            again.labels.reset_index(drop=True), c6.labels.reset_index(drop=True), check_dtype=False
        )
        out = _model_output(c6, str(tmp_path / "k6.nc"))
        result = reconstruct_original_grid(
            out, clusters=c6.output_dir, output_dir=str(tmp_path / "r")
        )
        assert _own_cluster_fraction(result, c6) == 1.0

    def test_moved_folder_still_loads(self, runs, tmp_path):
        import shutil

        c6, _ = runs
        moved = shutil.copytree(c6.output_dir, str(tmp_path / "moved"))
        again = load_clusters(moved)
        assert again.id_mapping_csv.startswith(moved)

    def test_folder_without_record_explains_the_alternative(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="from_soil_code"):
            load_clusters(str(tmp_path))

    def test_registry_save_load_and_from_soil_code_agree(self, runs, data_dir, tmp_path):
        c6, _ = runs
        path = c6.registry.save(str(tmp_path / "grid.nc"))
        for other in (
            DataRegistry.load(path),
            DataRegistry.from_soil_code(os.path.join(data_dir, "soil_code.nc")),
        ):
            np.testing.assert_array_equal(
                other.get_original_grid().cell_ids, c6.registry.get_original_grid().cell_ids
            )
            np.testing.assert_array_equal(other.get_valid_mask(), c6.registry.get_valid_mask())


# --- inputs ----------------------------------------------------------------------------------


class TestInputChecks:
    def test_clean_input_is_ok(self, data_dir):
        report = check_inputs(data_dir, n_clusters=6)
        assert report.ok, str(report)
        assert report.facts["grid"]["n_land_cells"] == 64
        assert "64 land cells" in str(report)

    def test_missing_directory_is_a_problem_not_a_crash(self, tmp_path):
        report = check_inputs(str(tmp_path / "nowhere"))
        assert not report.ok

    def test_precipitation_flux_is_caught(self, data_dir):
        def to_flux(ds):
            ds["precipitation"] = ds["precipitation"] / 86400.0 / 30.0
            ds["precipitation"].attrs["units"] = "kg m-2 s-1"
            return ds

        _rewrite(data_dir, "precipitation", to_flux)
        report = check_inputs(data_dir)
        assert any("kg m-2 s-1" in p for p in report.problems), str(report)
        with pytest.raises(ValueError, match="mm per time step"):
            create_clusters(data_dir, 6, output_dir=data_dir + "_o", **_KW)

    def test_mixed_time_axes_are_caught_before_clustering(self, data_dir):
        _rewrite(data_dir, "temperature", lambda ds: ds.isel(time=slice(0, 12)))
        with pytest.raises(ValueError, match="do not share one time axis"):
            create_clusters(data_dir, 6, output_dir=data_dir + "_o", **_KW)

    def test_missing_value_on_land_names_the_input_and_the_cell(self, data_dir):
        def punch(ds):
            return ds.where(~((ds.latitude == 40.0) & (ds.longitude == 10.0)))

        _rewrite(data_dir, "temperature", punch)
        assert any("temperature" in p for p in check_inputs(data_dir).problems)
        with pytest.raises(ValueError, match=r"temperature.*\(40, 10\)"):
            create_clusters(data_dir, 6, output_dir=data_dir + "_o", **_KW)

    def test_gap_in_a_chosen_cell_is_not_written_into_the_model_input(self, data_dir):
        """A cell missing a few months is refused before its summaries are computed."""

        def punch_five_months(ds):
            cell = (ds.latitude == 40.0) & (ds.longitude == 10.0)
            return ds.where(~(cell & (ds.time < ds.time[5])))

        _rewrite(data_dir, "temperature", punch_five_months)
        assert any("temperature" in p for p in check_inputs(data_dir).problems)
        with pytest.raises(ValueError, match=r"missing values at some time steps in 1 cell"):
            create_clusters(data_dir, 64, output_dir=data_dir + "_o", **_KW)

    def test_kelvin_gives_the_same_climate_summary_as_celsius(self, data_dir, tmp_path):
        from climclusterpy.data.loader import load_climate_and_soil_data, resolve_data_paths
        from climclusterpy.features import summarize_climate_features

        def summary(directory):
            data, reg = load_climate_and_soil_data(resolve_data_paths(directory))
            return summarize_climate_features(data, reg, variables=["tas", "pr"])

        celsius = summary(data_dir)
        _rewrite(data_dir, "temperature", lambda ds: ds + 273.15)
        kelvin = summary(data_dir)
        cols = [c for c in celsius.columns if c.startswith("tas_month") or c.startswith("kg_")]
        assert cols
        np.testing.assert_allclose(kelvin[cols], celsius[cols], atol=1e-3)

    def test_daily_data_with_standard_dates_keeps_monthly_features(self, data_dir):
        from climclusterpy.data.loader import load_climate_and_soil_data, resolve_data_paths
        from climclusterpy.features import summarize_climate_features

        def to_daily(ds):
            name = next(iter(ds.data_vars))
            days = pd.date_range("2001-01-01", periods=730, freq="D")
            values = ds[name].values[days.month.to_numpy() - 1]
            return xr.Dataset(
                {name: (("time", "latitude", "longitude"), values)},
                coords={"time": days, "latitude": ds.latitude, "longitude": ds.longitude},
            )

        for name in ("temperature", "precipitation", "short_wave_radiation", "long_wave_radiation"):
            _rewrite(data_dir, name, to_daily)
        data, reg = load_climate_and_soil_data(resolve_data_paths(data_dir))
        out = summarize_climate_features(data, reg, variables=["tas", "pr"])
        assert "tas_month_01" in out.columns and "pr_month_12" in out.columns

    def test_constant_input_warns_instead_of_crashing(self, data_dir):
        _rewrite(data_dir, "temperature", lambda ds: ds * 0 + 5)
        with pytest.warns(UserWarning, match="same value"):
            create_clusters(data_dir, 4, output_dir=data_dir + "_o", **_KW)

    def test_trait_grid_somewhere_else_is_refused(self, runs):
        c6, _ = runs
        orig = c6.registry.get_original_grid()
        far = xr.Dataset(
            {"sla": (("latitude", "longitude"), np.ones(orig.cell_ids.shape))},
            coords={"latitude": orig.latitudes + 20.0, "longitude": orig.longitudes},
        )
        with pytest.raises(ValueError, match="more than half a grid cell"):
            c6.registry.align_to_original(far)

    def test_coarser_trait_grid_is_still_mapped(self, runs):
        c6, _ = runs
        orig = c6.registry.get_original_grid()
        coarse = xr.Dataset(
            {"sla": (("latitude", "longitude"), np.ones((4, 4)))},
            coords={"latitude": orig.latitudes[::2], "longitude": orig.longitudes[::2]},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mapped = c6.registry.align_to_original(coarse)
        assert mapped.sizes["latitude"] == orig.latitudes.size


# --- arguments -------------------------------------------------------------------------------


class TestArguments:
    @pytest.mark.parametrize(
        "k, error", [(0, ValueError), (100, ValueError), (2.7, TypeError), ("5", TypeError)]
    )
    def test_cluster_matrix_refuses_impossible_cluster_counts(self, k, error):
        X = np.random.default_rng(0).normal(size=(30, 4))
        with pytest.raises(error, match="n_clusters"):
            cluster_matrix(X, n_clusters=k)

    @pytest.mark.parametrize("k, error", [(5.5, TypeError), ("5", TypeError), (True, TypeError)])
    def test_create_clusters_refuses_non_integer_counts(self, data_dir, k, error):
        with pytest.raises(error, match="whole number"):
            create_clusters(data_dir, k, output_dir=data_dir + "_o", **_KW)

    def test_supervision_data_without_learning_is_refused(self, data_dir):
        with pytest.raises(ValueError, match="supervision_data require locally_weighted"):
            create_clusters(
                data_dir, 4, supervision_data="traits/", output_dir=data_dir + "_o", **_KW
            )

    def test_unknown_climate_variable_is_refused(self, data_dir):
        with pytest.raises(ValueError, match="Unknown climate_variables"):
            create_clusters(
                data_dir, 4, climate_variables=["tass"], output_dir=data_dir + "_o", **_KW
            )

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"n_repeat": 0}, "n_repeat"),
            ({"correlation_threshold": 5}, "correlation_threshold"),
            ({"min_grid_spacing": -1}, "min_grid_spacing"),
        ],
    )
    def test_out_of_range_settings_are_refused(self, data_dir, kwargs, match):
        kw = {**_KW, **kwargs}
        with pytest.raises(ValueError, match=match):
            create_clusters(data_dir, 4, output_dir=data_dir + "_o", **kw)

    def test_uniform_axis_check_never_passes_a_file_it_could_not_check(self, tmp_path):
        path = str(tmp_path / "xy.nc")
        xr.Dataset(
            {"v": (("y", "x"), np.zeros((3, 3)))}, coords={"y": [0, 1, 2], "x": [0, 1, 2]}
        ).to_netcdf(path)
        with pytest.raises(ValueError, match="no latitude axis"):
            assert_uniform_axes(path)


def test_create_regions_checks_its_arguments_like_create_clusters(data_dir):
    from climclusterpy import create_regions

    with pytest.raises(ValueError, match="Unknown climate_variables"):
        create_regions(
            data_dir, "koppen_geiger", climate_variables=["tass"], output_dir=data_dir + "_o", **_KW
        )


def test_registry_from_an_open_dataset_accepts_older_soil_names(data_dir):
    with xr.open_dataset(os.path.join(data_dir, "soil_code.nc")) as ds:
        renamed = ds.load().rename({"soil_code": "soilcode"})
    registry = DataRegistry.from_soil_code(renamed)
    assert registry.get_valid_mask().sum() == 64


def test_progress_messages_are_shown_and_can_be_silenced(data_dir, capsys):
    import climclusterpy

    try:
        create_clusters(data_dir, 4, output_dir=data_dir + "_a", **_KW)
        assert "Input: " in capsys.readouterr().out
        climclusterpy.set_verbosity("quiet")
        create_clusters(data_dir, 4, output_dir=data_dir + "_b", **_KW)
        assert capsys.readouterr().out.strip() == ""
    finally:
        climclusterpy.set_verbosity("info")
    with pytest.raises(ValueError, match="Unknown verbosity"):
        climclusterpy.set_verbosity("loud")
