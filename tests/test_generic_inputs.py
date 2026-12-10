"""Tests for the model-agnostic input path (PLAN_THREE_MODELS.md §9).

Builds a synthetic input shaped like a non-LPJmL model's: a few named climate fields
(not the full LPJmL set), one continuous static field under a non-LPJmL name, and a
land mask that is not a soil-code raster. Runs entirely on light-core dependencies.

A second case with aDGVM2's variable set is not included until that set is confirmed
with the aDGVM2 developers.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import check_inputs, create_clusters
from climclusterpy.data.generic_input import GenericInputs, StaticField
from climclusterpy.data.generic_input import load_generic_inputs as _load_generic_inputs


def _write_lpj_guess_like_input(
    dirpath, nlat=6, nlon=6, ndays=365 * 2, spacing=0.5, origin=(40.0, 10.0)
):
    """A LPJ-GUESS-shaped input: temperature + precipitation + short-wave radiation only,
    a continuous soil-texture field (not "soil_code"/"soil_depth"), and a plain cell list
    (not every raster cell is a model cell) rather than a soil-code-derived mask.

    Returns ``(GenericInputs, grid_csv_path)``.
    """
    os.makedirs(dirpath, exist_ok=True)
    lat = np.arange(nlat) * spacing + origin[0]
    lon = np.arange(nlon) * spacing + origin[1]
    time = pd.date_range("2001-01-01", periods=ndays, freq="D")
    rng = np.random.default_rng(0)
    season = np.sin(2 * np.pi * (np.arange(ndays) % 365) / 365.0)[:, None, None]
    grad = np.linspace(-1, 1, nlat)[None, :, None] + np.linspace(-1, 1, nlon)[None, None, :]

    def write(name, base, amp):
        data = (base + 5 * grad + amp * season + rng.normal(0, 0.2, (ndays, nlat, nlon))).astype(
            "float32"
        )
        ds = xr.Dataset(
            {name: (("time", "latitude", "longitude"), data)},
            coords={"time": time, "latitude": lat, "longitude": lon},
        )
        path = os.path.join(dirpath, f"{name}.nc")
        ds.to_netcdf(path)
        return path

    temp_path = write("temperature", 15.0, 10.0)
    prec_path = write("precipitation", 50.0, 20.0)
    swr_path = write("short_wave_radiation", 200.0, 50.0)

    soil_path = os.path.join(dirpath, "soil_texture.nc")
    xr.Dataset(
        {
            "soil_texture": (
                ("latitude", "longitude"),
                rng.integers(1, 5, (nlat, nlon)).astype("float32"),
            )
        },
        coords={"latitude": lat, "longitude": lon},
    ).to_netcdf(soil_path)

    # A LPJ-GUESS-style gridlist: only a subset of the raster's cells are the model's own
    # cells -- a plain coordinate list, not "every cell in the raster".
    rng2 = np.random.default_rng(1)
    chosen = rng2.choice(nlat * nlon, size=(nlat * nlon) - 4, replace=False)
    lat_idx, lon_idx = np.unravel_index(chosen, (nlat, nlon))
    grid_csv = os.path.join(dirpath, "gridlist.csv")
    pd.DataFrame({"lat": lat[lat_idx], "lon": lon[lon_idx]}).to_csv(grid_csv, index=False)

    spec = GenericInputs(
        climate={
            "temperature": temp_path,
            "precipitation": prec_path,
            "short_wave_radiation": swr_path,
        },
        static={"soil_texture": StaticField(path=soil_path, kind="continuous")},
        grid=grid_csv,
    )
    return spec, grid_csv


class TestLpjGuessLikeInput:
    def test_load_generic_inputs_uses_the_cell_list_as_the_mask(self, tmp_path):
        spec, grid_csv = _write_lpj_guess_like_input(tmp_path)
        datasets, registry = _load_generic_inputs(spec)

        assert set(datasets) == {
            "temperature",
            "precipitation",
            "short_wave_radiation",
            "soil_texture",
        }
        n_cells_expected = len(pd.read_csv(grid_csv))
        assert registry.get_valid_mask().sum() == n_cells_expected

    def test_check_inputs_is_ok_and_plain_language(self, tmp_path):
        spec, _ = _write_lpj_guess_like_input(tmp_path)
        report = check_inputs(spec)
        assert report.ok, report
        text = str(report)
        # Names the input's own variables, not an LPJmL-specific vocabulary.
        assert "temperature" in text
        assert "precipitation" in text
        assert "soil_code" not in text

    def test_create_clusters_runs_end_to_end_without_long_wave_or_humidity(self, tmp_path):
        spec, _ = _write_lpj_guess_like_input(tmp_path)
        result = create_clusters(
            spec, n_clusters=4, output_dir=str(tmp_path / "out"), cell_selection="auto"
        )
        assert sorted(result.labels["cluster_label"].unique()) == [1, 2, 3, 4]

    def test_static_field_under_its_own_name_is_used_as_a_feature(self, tmp_path):
        """The continuous "soil_texture" field is actually used, not silently dropped."""
        from climclusterpy.features.assemble import build_feature_table

        spec, _ = _write_lpj_guess_like_input(tmp_path)
        datasets, registry = _load_generic_inputs(spec)
        _, feature_columns, _ = build_feature_table(
            datasets,
            registry,
            climate_variables=["tas", "pr", "rsds"],
            correlation_threshold=0.9,
            pca_variance_threshold=0.95,
            pca_contrib_threshold=0.01,
            static_variables=["soil_texture"],
            categorical_vars=frozenset(),
        )
        assert "soil_texture" in feature_columns

    def test_missing_humidity_asked_for_by_name_is_an_error(self, tmp_path):
        """No humidity in this input (only tas/pr/rsds): asking for 'hurs' by name raises
        and names the field (0.7.0; before, a partial table came back with a log line)."""
        spec, _ = _write_lpj_guess_like_input(tmp_path)
        datasets, registry = _load_generic_inputs(spec)
        from climclusterpy.features import summarize_climate_features

        with pytest.raises(ValueError, match="'hurs' was requested"):
            summarize_climate_features(datasets, registry, variables=["tas", "pr", "rsds", "hurs"])


class TestGenericStaticOutput:
    """A generic input's static fields reach the reduced grid under their own names."""

    @pytest.mark.parametrize("cell_selection", ["auto", "random", "distributed"])
    def test_static_field_is_written_with_each_cells_source_value(self, tmp_path, cell_selection):
        spec, _ = _write_lpj_guess_like_input(tmp_path)
        kwargs = {
            "auto": {},
            "random": {"seed": 3},
            "distributed": {"seed": 3, "npatch": 4, "cells_per_cluster": 2},
        }[cell_selection]
        result = create_clusters(
            spec,
            n_clusters=4,
            output_dir=str(tmp_path / "out"),
            cell_selection=cell_selection,
            **kwargs,
        )
        assert "soil_texture" in result.netcdf_files
        written = xr.open_dataset(result.netcdf_files["soil_texture"])["soil_texture"]
        source = xr.open_dataset(spec.static["soil_texture"].path)["soil_texture"]
        slots = result.slot_sources
        got = [
            float(written.sel(latitude=a, longitude=b))
            for a, b in zip(slots["grid_latitude"], slots["grid_longitude"], strict=True)
        ]
        expected = [
            float(source.sel(latitude=a, longitude=b))
            for a, b in zip(slots["source_latitude"], slots["source_longitude"], strict=True)
        ]
        assert got == expected
        climate = xr.open_dataset(result.netcdf_files["temperature"])
        np.testing.assert_array_equal(climate["latitude"], written["latitude"])
        np.testing.assert_array_equal(climate["longitude"], written["longitude"])

    def test_no_soil_files_for_an_input_without_soil(self, tmp_path):
        """No soil_code/soil_depth in the input -> none written (they used to be fill values)."""
        spec, _ = _write_lpj_guess_like_input(tmp_path)
        result = create_clusters(spec, n_clusters=4, output_dir=str(tmp_path / "out"))
        assert "soil_code" not in result.netcdf_files
        assert "soil_depth" not in result.netcdf_files

    def test_cluster_center_refuses_static_fields_unless_left_out(self, tmp_path):
        spec, _ = _write_lpj_guess_like_input(tmp_path)
        with pytest.raises(ValueError, match="cannot write the static field"):
            create_clusters(
                spec, n_clusters=4, output_dir=str(tmp_path / "a"), placement="cluster_center"
            )
        result = create_clusters(
            spec,
            n_clusters=4,
            output_dir=str(tmp_path / "b"),
            placement="cluster_center",
            write_fields=("temperature",),
        )
        assert "soil_texture" not in result.netcdf_files


class TestGenericInputsValidation:
    def test_climate_needs_at_least_one_entry(self):
        with pytest.raises(ValueError, match="at least one"):
            _load_generic_inputs(GenericInputs(climate={}))

    def test_unknown_climate_variable_name_is_reported(self, tmp_path):
        spec, _ = _write_lpj_guess_like_input(tmp_path)
        report = check_inputs(spec, climate_variables=["not_a_real_field"])
        assert any("Unknown climate_variables" in p for p in report.problems)


class TestInputGivenDirectly:
    """climate=/static=/land_mask=/grid= on the public calls are the same as a GenericInputs."""

    def test_create_clusters_with_arguments_matches_a_prebuilt_spec(self, tmp_path):
        spec, grid_csv = _write_lpj_guess_like_input(tmp_path)
        from_spec = create_clusters(spec, n_clusters=4, output_dir=str(tmp_path / "spec"))
        direct = create_clusters(
            climate=spec.climate,
            static={"soil_texture": (spec.static["soil_texture"].path, "continuous")},
            grid=grid_csv,
            n_clusters=4,
            output_dir=str(tmp_path / "direct"),
        )
        pd.testing.assert_frame_equal(from_spec.labels, direct.labels)
        assert sorted(direct.netcdf_files) == sorted(from_spec.netcdf_files)
        assert "soil_texture" in direct.netcdf_files

    def test_check_inputs_and_create_regions_accept_the_arguments(self, tmp_path):
        from climclusterpy import create_regions

        spec, grid_csv = _write_lpj_guess_like_input(tmp_path)
        kwargs = {"climate": spec.climate, "grid": grid_csv}
        assert check_inputs(**kwargs).ok
        n = len(pd.read_csv(grid_csv))
        labels = np.arange(n) % 3
        regions = create_regions(partition=labels, output_dir=str(tmp_path / "r"), **kwargs)
        assert regions.n_clusters == 3

    def test_static_without_climate_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match=r"climate=.*missing"):
            create_clusters(static={"soil": ("soil.nc", "categorical")}, n_clusters=2)

    def test_both_forms_at_once_are_refused(self, tmp_path):
        spec, _ = _write_lpj_guess_like_input(tmp_path)
        with pytest.raises(ValueError, match="not both"):
            create_clusters(spec, climate=spec.climate, n_clusters=2)

    def test_no_input_at_all_is_refused(self):
        with pytest.raises(TypeError, match="needs an input"):
            create_clusters(n_clusters=2)

    @pytest.mark.parametrize(
        "static, match",
        [
            ({"soil": "soil.nc"}, "no default kind"),
            ({"soil": ("soil.nc", "categorial")}, "categorical' or 'continuous"),
        ],
    )
    def test_static_field_must_declare_its_kind(self, static, match):
        with pytest.raises((TypeError, ValueError), match=match):
            GenericInputs(climate={"temperature": "t.nc"}, static=static)

    def test_short_form_becomes_a_static_field(self):
        spec = GenericInputs(
            climate={"temperature": "t.nc"}, static={"soil": ("soil.nc", "categorical")}
        )
        assert spec.static["soil"] == StaticField(path="soil.nc", kind="categorical")


class TestLandMaskVariable:
    def _mask_file(self, tmp_path, grid_csv):
        cells = pd.read_csv(grid_csv)
        lat, lon = np.unique(cells["lat"]), np.unique(cells["lon"])
        keep = np.zeros((lat.size, lon.size), "float32")
        keep[np.searchsorted(lat, cells["lat"]), np.searchsorted(lon, cells["lon"])] = 1
        path = tmp_path / "two_vars.nc"
        xr.Dataset(
            {
                "landfrac": (("latitude", "longitude"), keep),
                "cell_number": (
                    ("latitude", "longitude"),
                    np.arange(keep.size, dtype="f4").reshape(keep.shape),
                ),
            },
            coords={"latitude": lat, "longitude": lon},
        ).to_netcdf(path)
        return str(path)

    def test_a_named_variable_marks_the_cells(self, tmp_path):
        spec, grid_csv = _write_lpj_guess_like_input(tmp_path)
        mask = self._mask_file(tmp_path, grid_csv)
        datasets, registry = _load_generic_inputs(
            GenericInputs(climate=spec.climate, land_mask=(mask, "landfrac"))
        )
        assert registry.get_valid_mask().sum() == len(pd.read_csv(grid_csv))

    def test_an_ambiguous_mask_file_says_how_to_choose(self, tmp_path):
        spec, grid_csv = _write_lpj_guess_like_input(tmp_path)
        mask = self._mask_file(tmp_path, grid_csv)
        with pytest.raises(ValueError, match=r"name the one that marks the cells"):
            _load_generic_inputs(GenericInputs(climate=spec.climate, land_mask=mask))
        with pytest.raises(ValueError, match="no variable 'nope'"):
            _load_generic_inputs(GenericInputs(climate=spec.climate, land_mask=(mask, "nope")))


class TestGenericRoundTripWithoutAnyLpjmlFile:
    """The general path end to end: input described directly, clusters, reduced grid, and
    the full grid rebuilt from a model's output, with no soil code and no LPJmL layout."""

    @pytest.mark.roundtrip
    @pytest.mark.parametrize("cell_selection", ["random", "distributed"])
    def test_cluster_run_model_reconstruct(self, tmp_path, cell_selection):
        from climclusterpy import reconstruct_original_grid

        spec, _ = _write_lpj_guess_like_input(str(tmp_path / "in"), ndays=730)
        extra = {"cells_per_cluster": 2} if cell_selection == "distributed" else {}
        clusters = create_clusters(
            climate=dict(spec.climate),
            static=dict(spec.static),
            grid=spec.grid,
            n_clusters=5,
            cell_selection=cell_selection,
            output_dir=str(tmp_path / f"out_{cell_selection}"),
            n_jobs=1,
            **extra,
        )
        assert clusters.n_clusters == 5
        assert "soil_code" not in clusters.netcdf_files
        if cell_selection == "distributed":
            assert len(clusters.slot_sources) == 10  # 5 clusters x 2 drawn cells
            return

        with xr.open_dataset(clusters.netcdf_files["temperature"]) as ds:
            labels = ds["cluster_label"].load()
        ok = np.isfinite(labels.values) & (labels.values >= 0)
        values = np.where(ok, labels.values * 10.0, np.nan)
        model_out = str(tmp_path / "model_out.nc")
        xr.Dataset(
            {"npp": (("time", "lat", "lon"), values[None].astype("float32"))},
            coords={
                "time": [0],
                "lat": labels["latitude"].values,
                "lon": labels["longitude"].values,
            },
        ).to_netcdf(model_out)

        full = reconstruct_original_grid(model_out, clusters=clusters)
        with xr.open_dataset(full.path) as ds:
            grid = ds["npp"].isel(time=0).load()
        mask = clusters.registry.get_valid_mask()
        expected = clusters.labels["cluster_label"].to_numpy() * 10.0
        got = np.array([grid.values[i, j] for i, j in np.argwhere(mask)])
        assert np.allclose(got, expected)

    def test_learned_metric_with_koppen_supervision_on_generic_input(self, tmp_path):
        pytest.importorskip("torch")
        spec, _ = _write_lpj_guess_like_input(str(tmp_path / "in"), nlat=8, nlon=8, ndays=730)
        result = create_clusters(
            climate=dict(spec.climate),
            static=dict(spec.static),
            n_clusters=4,
            locally_weighted=True,
            lmnn_mode="diagonal",
            output_dir=str(tmp_path / "lmnn"),
            n_jobs=1,
            lmnn_kwargs={"max_epochs": 3, "patience": 2, "verbose": False},
        )
        assert result.mode == "lmnn"
        assert result.supervision is not None
        assert result.cluster_files
