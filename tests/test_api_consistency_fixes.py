"""The consistency fixes: one name per argument, cells at their own latitude, and caches
that are reused only for the inputs that made them.

The old argument names were removed in 0.4.0; passing one is an ordinary ``TypeError``.
"""

from __future__ import annotations

import inspect
import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import climclusterpy as ccp
from climclusterpy import (
    DataRegistry,
    cluster_matrix,
    compute_supervision,
    create_clusters,
    load_clusters,
    reconstruct_original_grid,
)
from climclusterpy.preprocessing import build_features
from climclusterpy.timeseries import compute_mean_timeseries

# ------------------------------------------------------------------ old argument names ---


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.3, (20, 4)) for c in (0.0, 3.0, 6.0)])
    y = np.repeat([1, 2, 3], 20)
    return X, y


class TestRemovedArgumentNames:
    """The names replaced before 0.4.0 are gone: no silent alias, no warning, a TypeError."""

    def test_cluster_matrix(self, toy):
        X, y = toy
        with pytest.raises(TypeError, match="mode"):
            cluster_matrix(X, 3, mode="euclidean")
        with pytest.raises(TypeError, match="output_dim"):
            cluster_matrix(X, 3, locally_weighted=True, supervision=y, output_dim=2)

    def test_compute_mean_timeseries(self):
        ds = xr.Dataset(
            {"t": (("time", "latitude", "longitude"), np.zeros((2, 2, 2)))},
            coords={"time": [0, 1], "latitude": [0.0, 1.0], "longitude": [0.0, 1.0]},
        )
        labels = xr.Dataset(
            {
                "latitude": ("point", [0.0, 1.0]),
                "longitude": ("point", [0.0, 1.0]),
                "cluster_label": ("point", [1, 1]),
            }
        )
        with pytest.raises(TypeError, match="random_seed"):
            compute_mean_timeseries(ds, "t", labels, n_samples=1, random_seed=7)

    def test_reconstruct_original_grid(self, tmp_path):
        with pytest.raises(TypeError, match="distributed_mapping_file"):
            reconstruct_original_grid(
                str(tmp_path), registry=object(), distributed_mapping_file="map.csv"
            )
        with pytest.raises(ValueError, match="Unknown reconstruction kind"):
            reconstruct_original_grid(str(tmp_path), registry=object(), kind="cluster")

    @pytest.mark.parametrize(
        "kwargs", [{"supervision_traits": ("biomass",)}, {"scenario": "ssp370"}]
    )
    def test_create_clusters(self, tmp_path, kwargs):
        with pytest.raises(TypeError, match=next(iter(kwargs))):
            create_clusters(str(tmp_path), n_clusters=2, **kwargs)

    def test_the_single_file_reconstruct_is_not_public(self):
        import climclusterpy.api as api

        assert not hasattr(ccp, "reconstruct")
        assert "reconstruct" not in api.__all__


class TestDefaults:
    def test_identical_calls_give_identical_results(self):
        from climclusterpy import create_regions, draw_cells

        for function in (create_clusters, create_regions, cluster_matrix, draw_cells):
            assert inspect.signature(function).parameters["seed"].default == 0, function

    def test_metric_learning_defaults_are_the_published_configuration(self):
        for function in (create_clusters, cluster_matrix):
            params = inspect.signature(function).parameters
            assert params["lmnn_mode"].default == "lowrank"
            # lowrank: 16, at most the number of features; global: full rank
            assert params["rank"].default is None
        assert inspect.signature(create_clusters).parameters["supervision_linkage"].default == (
            "complete"
        )


# ------------------------------------------------------------ the supervision choice -----


class TestSupervisionChoice:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"supervision": "biomass"}, "supervision_data="),
            ({"supervision": "koppen_geiger", "supervision_data": "x"}, "only read for trait"),
            ({"supervision": "ecoregions"}, "ecoregions_shapefile="),
            ({"supervision": ("biomass", "koppen_geiger")}, "mixes 'koppen_geiger'"),
            ({"ecoregions_shapefile": "x.shp"}, "only used with supervision='ecoregions'"),
        ],
    )
    def test_inconsistent_choices_are_refused_before_any_work(self, tmp_path, kwargs, match):
        with pytest.raises(ValueError, match=match):
            create_clusters(
                str(tmp_path / "missing"), n_clusters=2, locally_weighted=True, **kwargs
            )

    def test_supervision_needs_locally_weighted(self, tmp_path):
        with pytest.raises(ValueError, match="supervision require locally_weighted=True"):
            create_clusters(str(tmp_path), n_clusters=2, supervision="koppen_geiger")


# ------------------------------------------------------------------ cell placement -------


class TestPlacement:
    def test_centroid_cells_sit_at_their_own_latitude_by_default(
        self, synthetic_paths, synthetic_dir, tmp_path
    ):
        result = create_clusters(
            synthetic_dir, n_clusters=6, output_dir=str(tmp_path / "native"), n_jobs=1
        )
        assert result.cell_selection == "centroid"
        assert result.placement == "native"
        placed = pd.read_csv(result.netcdf_files["__placement__"])
        # Every cluster is written on the latitude its climate came from.
        np.testing.assert_allclose(placed["grid_lat"], placed["source_lat"], atol=1e-5)
        chosen = result.selected_cells.set_index("cluster_label")
        np.testing.assert_allclose(
            placed.set_index("cluster_label").loc[chosen.index, "source_lat"],
            chosen["latitude"],
            atol=1e-5,
        )
        # The record says so, and survives a reload.
        with open(os.path.join(result.output_dir, "climclusterpy_run.json")) as fh:
            assert json.load(fh)["placement"] == "native"
        assert load_clusters(result.output_dir).placement == "native"

    def test_cluster_center_keeps_the_old_layout(self, synthetic_paths, synthetic_dir, tmp_path):
        result = create_clusters(
            synthetic_dir,
            n_clusters=6,
            placement="cluster_center",
            min_grid_spacing=0.5,
            output_dir=str(tmp_path / "old"),
            n_jobs=1,
        )
        assert result.placement == "cluster_center"
        assert "__placement__" not in result.netcdf_files
        assert load_clusters(result.output_dir).placement == "cluster_center"

    def test_record_without_placement_is_read_as_the_old_layout(
        self, synthetic_paths, synthetic_dir, tmp_path
    ):
        result = create_clusters(
            synthetic_dir,
            n_clusters=4,
            placement="cluster_center",
            output_dir=str(tmp_path / "pre030"),
            n_jobs=1,
        )
        record_path = os.path.join(result.output_dir, "climclusterpy_run.json")
        with open(record_path) as fh:
            record = json.load(fh)
        del record["placement"]
        with open(record_path, "w") as fh:
            json.dump(record, fh)
        assert load_clusters(result.output_dir).placement == "cluster_center"

    def test_min_grid_spacing_is_refused_under_native(
        self, synthetic_paths, synthetic_dir, tmp_path
    ):
        with pytest.raises(ValueError, match="min_grid_spacing has no effect"):
            create_clusters(
                synthetic_dir,
                n_clusters=4,
                min_grid_spacing=0.5,
                output_dir=str(tmp_path / "w"),
                n_jobs=1,
            )

    @pytest.mark.parametrize("bad", [{"placement": "banana"}, {"min_grid_spacing": -1}])
    def test_bad_values_are_refused(self, tmp_path, bad):
        with pytest.raises(ValueError):
            create_clusters(str(tmp_path), n_clusters=2, **bad)

    def test_cluster_center_is_for_medoid_and_centroid_only(self, tmp_path):
        with pytest.raises(ValueError, match="medoid and centroid cell choices only"):
            create_clusters(
                str(tmp_path), n_clusters=2, cell_selection="random", placement="cluster_center"
            )


# ------------------------------------------------------------------------- caches --------


class TestCachesFollowTheirInputs:
    def _traits(self, n=40, seed=0):
        rng = np.random.default_rng(seed)
        return pd.DataFrame(
            {
                "cell_id": np.arange(n),
                "latitude": np.linspace(-10, 10, n),
                "longitude": np.zeros(n),
                "a": rng.normal(size=n),
                "b": rng.normal(size=n),
            }
        )

    def _sup(self, df, out, cols, **kw):
        return compute_supervision(
            "output",
            features=df,
            cell_ids=df["cell_id"],
            latitudes=df["latitude"],
            longitudes=df["longitude"],
            continuous_cols=cols,
            supervision_granularity=4,
            output_dir=str(out),
            **kw,
        )

    def test_trait_dendrogram_is_not_served_to_other_traits(self, tmp_path):
        df = self._traits()
        alone_a = self._sup(df, tmp_path / "a", ["a"])
        first = self._sup(df, tmp_path / "shared", ["b"])
        second = self._sup(df, tmp_path / "shared", ["a"])  # same folder, other trait
        np.testing.assert_array_equal(
            second.labels["cluster_label"], alone_a.labels["cluster_label"]
        )
        assert not np.array_equal(first.labels["cluster_label"], second.labels["cluster_label"])
        assert len(list((tmp_path / "shared").glob("dendrogram_output_complete_*.npy"))) == 2

    def test_trait_dendrogram_is_reused_for_the_same_inputs(self, tmp_path):
        df = self._traits()
        self._sup(df, tmp_path, ["a", "b"])
        (cached,) = tmp_path.glob("dendrogram_output_complete_*.npy")
        stamp = cached.stat().st_mtime_ns
        self._sup(df, tmp_path, ["a", "b"])
        assert cached.stat().st_mtime_ns == stamp
        self._sup(df, tmp_path, ["a", "b"], overwrite=True)
        assert cached.stat().st_mtime_ns != stamp

    def test_a_pinned_dendrogram_under_the_plain_name_is_left_alone(self, tmp_path):
        pinned = tmp_path / "dendrogram_output_complete.npy"
        np.save(pinned, np.zeros((3, 4)))
        before = pinned.read_bytes()
        self._sup(self._traits(), tmp_path, ["a"])
        assert pinned.read_bytes() == before

    @pytest.mark.geo
    def test_ecoregion_labels_follow_the_shapefile(self, synthetic_data, tmp_path):
        gpd = pytest.importorskip("geopandas")
        box = pytest.importorskip("shapely.geometry").box
        _datasets, registry = synthetic_data
        lats, lons = registry.get_valid_lat_lon()
        lo, hi = float(min(lats)) - 5, float(max(lats)) + 5
        west, east = float(min(lons)) - 5, float(max(lons)) + 5
        mid = float(np.median(lons))

        def shapefile(name, ids):
            gdf = gpd.GeoDataFrame(
                {"ECO_ID": ids},
                geometry=[box(west, lo, mid, hi), box(mid, lo, east, hi)],
                crs="EPSG:4326",
            )
            path = tmp_path / f"{name}.shp"
            gdf.to_file(path)
            return str(path)

        out = tmp_path / "sup"
        one = compute_supervision(
            "ecoregions",
            registry=registry,
            ecoregions_shapefile=shapefile("one", [1, 2]),
            output_dir=str(out),
        )
        two = compute_supervision(
            "ecoregions",
            registry=registry,
            ecoregions_shapefile=shapefile("two", [7, 7]),
            output_dir=str(out),
        )
        assert one.n_classes == 2
        assert two.n_classes == 1  # not the first shapefile's labels read back


# -------------------------------------------------------- normalisation, ids, soil -------


def test_build_features_normalizes_along_time_not_longitude():
    rng = np.random.default_rng(0)
    data = rng.normal(5, 2, (12, 3, 4)) + np.arange(4)[None, None, :] * 10
    ds = xr.Dataset(
        {"t": (("time", "latitude", "longitude"), data)},
        coords={
            "time": pd.date_range("2000-01-01", periods=12, freq="MS"),
            "latitude": [0.0, 1.0, 2.0],
            "longitude": [0.0, 1.0, 2.0, 3.0],
        },
    )
    out = build_features(ds, {"name": "t", "normalize": True})["t"]
    assert out.dims == ("time", "latitude", "longitude")
    np.testing.assert_allclose(out.mean("time").values, 0.0, atol=1e-12)
    np.testing.assert_allclose(out.std("time").values, 1.0, atol=1e-12)


def test_build_features_monthly_normalization_unchanged():
    rng = np.random.default_rng(1)
    ds = xr.Dataset(
        {"t": (("time", "latitude", "longitude"), rng.normal(size=(24, 2, 3)))},
        coords={
            "time": pd.date_range("2000-01-01", periods=24, freq="MS"),
            "latitude": [0.0, 1.0],
            "longitude": [0.0, 1.0, 2.0],
        },
    )
    out = build_features(ds, {"name": "t", "temporal_agg": "monthly", "normalize": True})
    np.testing.assert_allclose(out["t_monthly"].mean("month").values, 0.0, atol=1e-12)


def test_compute_mean_timeseries_matches_by_cell_id():
    lat, lon = np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])
    values = np.arange(6, dtype=float).reshape(1, 2, 3)
    ds = xr.Dataset(
        {
            "v": (("time", "latitude", "longitude"), values),
            "original_cell_id": (("latitude", "longitude"), np.array([[0, 1, 2], [3, 4, -1]])),
        },
        coords={"time": [0], "latitude": lat, "longitude": lon},
    )
    # Coordinates deliberately point at the wrong cells; the ids are right.
    labels = xr.Dataset(
        {
            "cell_id": ("point", [4, 0]),
            "latitude": ("point", [0.0, 0.0]),
            "longitude": ("point", [0.0, 0.0]),
            "cluster_label": ("point", [1, 2]),
        }
    )
    out = compute_mean_timeseries(ds, "v", labels)["v_mean"].values[0]
    np.testing.assert_array_equal(out, [4.0, 0.0])

    bad = labels.assign(cell_id=("point", [4, 99]))
    with pytest.raises(ValueError, match="not on the grid"):
        compute_mean_timeseries(ds, "v", bad)


def test_soil_code_zero_is_not_land():
    soil = xr.Dataset(
        {"soil_code": (("latitude", "longitude"), np.array([[1.0, 0.0], [np.nan, 7.0]]))},
        coords={"latitude": [0.0, 0.5], "longitude": [0.0, 0.5]},
    )
    reg = DataRegistry.from_soil_code(soil)
    mask = reg.get_valid_mask()
    np.testing.assert_array_equal(mask, [[True, False], [False, True]])
    assert ccp.__version__


# ---------------------------------------------------------------------------- CLI --------


def test_cli_old_flags_are_gone(tmp_path):
    from typer.testing import CliRunner

    from climclusterpy.cli import app

    rng = np.random.default_rng(0)
    csv = tmp_path / "features.csv"
    pd.DataFrame(rng.normal(size=(30, 3)), columns=["a", "b", "c"]).to_csv(csv, index=False)
    runner = CliRunner()

    new = runner.invoke(
        app,
        ["cluster", "hierarchical", "--features-csv", str(csv), "-k", "3", "--euclidean"],
    )
    assert new.exit_code == 0, new.output
    for argv in (
        ["cluster", "hierarchical", "--features-csv", str(csv), "-k", "3", "--mode", "euclidean"],
        ["reconstruct", "output", "--model-output", "m.nc"],
        ["create-clusters", str(tmp_path), "-k", "3", "--scenario", "x"],
        ["create-clusters", str(tmp_path), "-k", "3", "--supervision-traits", "sla"],
    ):
        res = runner.invoke(app, argv)
        assert res.exit_code == 2, (argv, res.output)


def test_native_placement_on_a_float32_9km_grid(tmp_path):
    """The German input: 0.0703125° spacing stored as float32. The smallest neighbour gap reads
    0.070297° there and the old 1e-6° lattice check refused every cell, so the new default
    could not build it (nor could cell_selection="random" before 0.3.0)."""
    from _synthetic import write_synthetic_inputs

    src = tmp_path / "de"
    src.mkdir()
    write_synthetic_inputs(str(src), nlat=12, nlon=10, spacing=0.0703125, origin=(47.27, 5.87))
    for name in os.listdir(src):  # store every coordinate as float32, as the real file does
        path = src / name
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        ds = ds.assign_coords(
            latitude=ds["latitude"].astype("float32"), longitude=ds["longitude"].astype("float32")
        )
        ds.to_netcdf(path)
    for cell_selection in ("centroid", "random"):
        result = create_clusters(
            str(src),
            n_clusters=6,
            cell_selection=cell_selection,
            seed=1 if cell_selection == "random" else None,
            output_dir=str(tmp_path / cell_selection),
            n_jobs=1,
        )
        placed = pd.read_csv(result.netcdf_files["__placement__"])
        assert np.max(np.abs(placed["grid_lat"] - placed["source_lat"])) < 1e-4
