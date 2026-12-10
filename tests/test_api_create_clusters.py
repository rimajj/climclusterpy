"""End-to-end tests for the headline API: create_clusters + reconstruct_original_grid.

Everything here runs on the synthetic grid built by ``tests/conftest.py`` with only
the light-core dependencies, except the LMNN cases (marked ``lmnn``).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import create_clusters, reconstruct_original_grid
from climclusterpy.clustering.medoid import select_medoids
from climclusterpy.features import build_trait_features_df

# The synthetic grid is 0.5°, so a finer reduced grid than that just burns memory.
_GRID_SPACING = 0.5


def _make_trait_netcdfs(dirpath, registry, seed=0):
    """Write per-trait NetCDFs on the synthetic grid, the way model output arrives."""
    os.makedirs(dirpath, exist_ok=True)
    orig = registry.get_original_grid()
    lats, lons = orig.latitudes, orig.longitudes
    rng = np.random.default_rng(seed)
    n_time = 3

    for trait, base in (("sla", 12.0), ("wooddens", 500.0), ("height", 20.0), ("vegc", 8.0)):
        gradient = np.linspace(0.5, 1.5, len(lats))[None, :, None] * np.ones((n_time, 1, len(lons)))
        data = base * gradient + rng.normal(0, base * 0.01, (n_time, len(lats), len(lons)))
        xr.Dataset(
            {trait: (("time", "latitude", "longitude"), data.astype("float32"))},
            coords={"time": np.arange(n_time), "latitude": lats, "longitude": lons},
        ).to_netcdf(os.path.join(dirpath, f"{trait}_2000_2019.nc"))

    # A categorical trait: two types split by latitude, constant in time, so the
    # temporal mode is unambiguous.
    codes = np.where(np.arange(len(lats))[:, None] < len(lats) // 2, 1.0, 2.0)
    codes = np.broadcast_to(codes, (n_time, len(lats), len(lons))).astype("float32")
    xr.Dataset(
        {"dominant_type": (("time", "latitude", "longitude"), codes)},
        coords={"time": np.arange(n_time), "latitude": lats, "longitude": lons},
    ).to_netcdf(os.path.join(dirpath, "dominant_type_2000_2019.nc"))
    return dirpath


def test_result_carries_the_feature_table_it_clustered(synthetic_paths, synthetic_dir, tmp_path):
    """``result.features`` is the clustered table: ids + feature_columns, rows as in ``labels``."""
    from climclusterpy import cluster_matrix

    result = create_clusters(synthetic_dir, n_clusters=6, output_dir=str(tmp_path / "c"), n_jobs=1)
    f = result.features
    assert f is not None
    assert list(f.columns) == ["cell_id", "latitude", "longitude", *result.feature_columns]
    assert np.array_equal(f["cell_id"].to_numpy(), result.labels["cell_id"].to_numpy())
    assert np.isfinite(f[result.feature_columns].to_numpy(dtype=float)).all()
    # Clustering the returned table again gives the same partition.
    again = cluster_matrix(
        f, n_clusters=6, locally_weighted=False, feature_columns=result.feature_columns
    )
    from sklearn.metrics import adjusted_rand_score

    assert adjusted_rand_score(result.labels["cluster_label"], again.labels) == 1.0


class TestCreateClustersEuclidean:
    """The no-extras path: one call from input directory to model-ready NetCDFs."""

    def test_writes_netcdfs_labels_and_mappings(self, synthetic_paths, synthetic_dir, tmp_path):
        out = str(tmp_path / "clusters")
        result = create_clusters(
            synthetic_dir,
            n_clusters=6,
            output_dir=out,
            n_jobs=1,
        )

        assert result.mode == "euclidean"
        # No learned metric exists without supervision, so "auto" must fall back.
        assert result.cell_selection == "centroid"
        assert result.n_clusters == 6

        # The model-ready outputs: one NetCDF per climate/soil variable.
        assert result.cluster_files, "no cluster NetCDFs were written"
        for path in result.cluster_files:
            assert os.path.getsize(path) > 0
        for var in ("temperature", "precipitation", "soil_code"):
            assert var in result.netcdf_files

        # The two mapping CSVs reconstruction needs.
        assert os.path.exists(result.id_mapping_csv)
        assert result.compact_map_csv is not None and os.path.exists(result.compact_map_csv)

        # Labels cover every valid original cell exactly once.
        expected_ids = registry_ids = np.asarray(result.registry.get_valid_original_ids())
        assert list(result.labels.columns) == [
            "cell_id",
            "latitude",
            "longitude",
            "cluster_label",
        ]
        assert np.array_equal(result.labels["cell_id"].to_numpy(), expected_ids)
        assert len(result.labels) == len(registry_ids)
        assert result.labels["cluster_label"].nunique() == 6
        assert os.path.exists(result.labels_csv)

    def test_centroid_cell_is_nearest_the_cluster_mean_of_the_features_only(
        self, synthetic_paths, tmp_path, monkeypatch
    ):
        """The centroid choice must not depend on how cells are numbered.

        Both the label table and the feature table carry ``cell_id``; a merge of the two
        once turned it into ``cell_id_x``/``cell_id_y``, which were then used as features.
        Renumbering the cells (here: ids x 1000 in the feature table) must change nothing,
        and the chosen cell must be the member nearest the cluster mean of exactly the
        clustered feature columns.
        """
        from climclusterpy.timeseries import representative

        real = representative.select_representative_by_features
        seen = {}

        def renumbered(cluster_cells, features_df, grid_lats, grid_lons):
            seen.setdefault("features", features_df)
            features_df = features_df.assign(cell_id=features_df["cell_id"] * 1000)
            return real(cluster_cells, features_df, grid_lats, grid_lons)

        monkeypatch.setattr(representative, "select_representative_by_features", renumbered)
        result = create_clusters(
            synthetic_paths, n_clusters=6, output_dir=str(tmp_path / "c"), n_jobs=1
        )
        assert result.cell_selection == "centroid"

        features = seen["features"].merge(result.labels[["cell_id", "cluster_label"]])
        expected = {}
        for label, members in features.groupby("cluster_label"):
            X = members[result.feature_columns].to_numpy(dtype=float)
            nearest = int(np.argmin(np.linalg.norm(X - X.mean(axis=0), axis=1)))
            expected[int(label)] = int(members["cell_id"].iloc[nearest])
        chosen = dict(
            zip(
                result.selected_cells["cluster_label"].astype(int),
                result.selected_cells["cell_id"].astype(int),
            )
        )
        assert chosen == expected

    def test_accepts_datapaths_and_mapping_input(self, synthetic_paths, tmp_path):
        from dataclasses import asdict

        by_object = create_clusters(
            synthetic_paths,
            n_clusters=4,
            output_dir=str(tmp_path / "a"),
            n_jobs=1,
        )
        by_mapping = create_clusters(
            {k: v for k, v in asdict(synthetic_paths).items() if v},
            n_clusters=4,
            output_dir=str(tmp_path / "b"),
            n_jobs=1,
        )
        # Same input by two routes must give the same assignment.
        assert np.array_equal(
            by_object.labels["cluster_label"].to_numpy(),
            by_mapping.labels["cluster_label"].to_numpy(),
        )

    def test_rejects_more_clusters_than_cells(self, synthetic_paths, synthetic_dir, tmp_path):
        with pytest.raises(ValueError, match="exceeds the number of valid grid cells"):
            create_clusters(
                synthetic_dir,
                n_clusters=10_000,
                output_dir=str(tmp_path / "too_many"),
                n_jobs=1,
            )

    def test_medoid_requires_a_learned_metric(self, synthetic_paths, synthetic_dir, tmp_path):
        with pytest.raises(ValueError, match="needs a learned distance matrix"):
            create_clusters(
                synthetic_dir,
                n_clusters=4,
                cell_selection="medoid",
                output_dir=str(tmp_path / "medoid"),
                n_jobs=1,
            )

    def test_rejects_unknown_cell_selection(self, synthetic_paths, synthetic_dir, tmp_path):
        with pytest.raises(ValueError, match="cell_selection must be"):
            create_clusters(
                synthetic_dir,
                n_clusters=4,
                cell_selection="banana",
                output_dir=str(tmp_path / "bad"),
                n_jobs=1,
            )

    def test_input_directory_missing_a_file_names_it(self, tmp_path):
        incomplete = tmp_path / "partial"
        incomplete.mkdir()
        (incomplete / "temperature.nc").write_bytes(b"")
        with pytest.raises(FileNotFoundError, match=r"soil_code\.nc"):
            create_clusters(str(incomplete), n_clusters=2, output_dir=str(tmp_path / "o"))


@pytest.mark.roundtrip
@pytest.mark.parametrize("placement", ["native", "cluster_center"])
def test_create_clusters_reconstruct_roundtrip(lake_dir, tmp_path, placement):
    """The correctness gate: every original cell gets its own cluster's value back.

    ``create_clusters`` writes a reduced grid; a model run on it would produce one
    value per cluster. Reconstruction must place each of those values on exactly the
    cells that cluster represents — otherwise the whole reduce-and-rebuild premise
    fails silently. Where the cells are placed changes the science, never this.
    """
    out = str(tmp_path / "clusters")
    clusters = create_clusters(
        lake_dir,
        n_clusters=5,
        output_dir=out,
        placement=placement,
        min_grid_spacing=_GRID_SPACING if placement == "cluster_center" else None,
        n_jobs=1,
    )
    assert clusters.placement == placement

    # Stand in for the vegetation model: read the reduced grid it would have run on
    # and emit one distinct value per cluster, in the lat/lon layout LPJmL writes.
    source = clusters.netcdf_files["temperature"]
    with xr.open_dataset(source) as ds:
        reduced = ds.load()
    label_grid = reduced["cluster_label"]

    values = np.full(label_grid.shape, np.nan, dtype="float32")
    finite = np.isfinite(label_grid.values) & (label_grid.values >= 0)  # -1 = no cluster
    values[finite] = label_grid.values[finite] * 100.0

    n_time = 2
    model_output = xr.Dataset(
        {"vegc": (("time", "lat", "lon"), np.broadcast_to(values, (n_time, *values.shape)))},
        coords={
            "time": np.arange(n_time),
            "lat": label_grid["latitude"].values,
            "lon": label_grid["longitude"].values,
        },
    )
    run_output = str(tmp_path / "vegc_model_run.nc")
    model_output.to_netcdf(run_output)

    result = reconstruct_original_grid(run_output, clusters=clusters)
    assert result.kind == "output"

    with xr.open_dataset(result.path) as ds:
        recon = ds["vegc"].load()

    mask = clusters.registry.get_valid_mask()
    positions = np.argwhere(mask)  # row-major — same order as the label table
    assert len(positions) == len(clusters.labels)

    labels = clusters.labels["cluster_label"].to_numpy()
    for k, (i, j) in enumerate(positions):
        expected = float(labels[k]) * 100.0
        got = recon.values[:, i, j] if "time" in recon.dims else recon.values[i, j]
        assert np.allclose(got, expected), (
            f"cell {clusters.labels['cell_id'].iloc[k]} (cluster {labels[k]}) "
            f"reconstructed as {got}, expected {expected}"
        )

    # Cells outside the valid mask must stay NaN, not inherit a neighbour's cluster.
    invalid = ~mask
    assert invalid.any()
    assert np.isnan(recon.values[..., invalid]).all()


class TestTraitIngest:
    """Trait supervision must accept model output as it actually arrives."""

    def test_reads_netcdf_directory_and_reduces_time(self, synthetic_data, tmp_path):
        _datasets, registry = synthetic_data
        trait_dir = _make_trait_netcdfs(str(tmp_path / "traits"), registry)

        table = build_trait_features_df(
            trait_dir, registry, traits=["sla", "wooddens", "height", "biomass"]
        )

        assert len(table) == len(registry.get_valid_original_ids())
        assert np.array_equal(
            table["cell_id"].to_numpy(), np.asarray(registry.get_valid_original_ids())
        )
        for trait in ("sla", "wooddens", "height", "biomass"):
            assert trait in table.columns
            assert np.isfinite(table[trait]).all()
        # "biomass" is an alias resolved against the vegc file.
        assert table["biomass"].mean() == pytest.approx(8.0, rel=0.5)
        # The categorical trait is reduced by mode, so it keeps its integer codes.
        assert set(np.unique(table["dominant_type"])) <= {1.0, 2.0}

    def test_reads_prepared_csv(self, synthetic_data, tmp_path):
        _datasets, registry = synthetic_data
        ids = registry.get_valid_original_ids()
        csv = tmp_path / "traits.csv"
        pd.DataFrame(
            {
                "cell_id": ids,
                "sla": np.linspace(5, 15, len(ids)),
                "wooddens": np.linspace(400, 600, len(ids)),
            }
        ).to_csv(csv, index=False)

        table = build_trait_features_df(str(csv), registry, traits=["sla", "wooddens"])
        assert len(table) == len(ids)
        assert np.isfinite(table["sla"]).all()

    def test_csv_not_covering_the_grid_fails_loudly(self, synthetic_data, tmp_path):
        _datasets, registry = synthetic_data
        ids = registry.get_valid_original_ids()
        csv = tmp_path / "short.csv"
        pd.DataFrame({"cell_id": ids[:3], "sla": [1.0, 2.0, 3.0]}).to_csv(csv, index=False)

        with pytest.raises(ValueError, match="covers only"):
            build_trait_features_df(str(csv), registry, traits=["sla"])

    def test_missing_trait_file_names_what_was_available(self, synthetic_data, tmp_path):
        _datasets, registry = synthetic_data
        trait_dir = _make_trait_netcdfs(str(tmp_path / "traits"), registry)
        with pytest.raises(FileNotFoundError, match="No NetCDF for trait 'lai'"):
            build_trait_features_df(trait_dir, registry, traits=["lai"])

    def test_missing_csv_column_names_the_trait(self, synthetic_data, tmp_path):
        _datasets, registry = synthetic_data
        csv = tmp_path / "traits.csv"
        pd.DataFrame({"cell_id": registry.get_valid_original_ids(), "sla": 1.0}).to_csv(
            csv, index=False
        )
        with pytest.raises(ValueError, match="no column for trait 'height'"):
            build_trait_features_df(str(csv), registry, traits=["sla", "height"])


class TestSelectMedoids:
    """The medoid rule: the member closest to all the others, in the learned metric."""

    def test_picks_the_most_central_member(self):
        # Cell 1 sits between 0 and 2, so it is the medoid of cluster 1.
        D = np.array(
            [
                [0.0, 1.0, 2.0, 9.0],
                [1.0, 0.0, 1.0, 9.0],
                [2.0, 1.0, 0.0, 9.0],
                [9.0, 9.0, 9.0, 0.0],
            ]
        )
        medoids = select_medoids(D, np.array([1, 1, 1, 2]))
        assert medoids == {1: 1, 2: 3}

    def test_singleton_cluster_is_its_own_medoid(self):
        D = np.zeros((2, 2))
        assert select_medoids(D, np.array([7, 8])) == {7: 0, 8: 1}

    def test_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError, match="same cell order"):
            select_medoids(np.zeros((3, 3)), np.array([1, 1]))

    def test_rejects_non_square_matrix(self):
        with pytest.raises(ValueError, match="must be square"):
            select_medoids(np.zeros((2, 3)), np.array([1, 1]))


@pytest.mark.lmnn
class TestCreateClustersLocallyWeighted:
    """The supervised path: learn a metric first, then cluster under it."""

    def test_trait_supervision_from_netcdf_dir_uses_medoids(
        self, synthetic_paths, synthetic_dir, tmp_path
    ):
        from climclusterpy.data.loader import load_climate_and_soil_data, resolve_data_paths
        from climclusterpy.features.trait_ingest import build_trait_features_df as _ingest

        _datasets, registry = load_climate_and_soil_data(resolve_data_paths(synthetic_dir))
        trait_dir = _make_trait_netcdfs(str(tmp_path / "traits"), registry)
        assert not _ingest(trait_dir, registry, traits=["sla"]).empty

        result = create_clusters(
            synthetic_dir,
            n_clusters=5,
            locally_weighted=True,
            supervision_data=trait_dir,
            supervision=["sla", "wooddens", "height", "biomass"],
            supervision_granularity=4,
            lmnn_mode="diagonal",
            output_dir=str(tmp_path / "lmnn"),
            n_jobs=1,
            lmnn_kwargs={"max_epochs": 3, "patience": 2, "verbose": False},
        )

        assert result.mode == "lmnn"
        # A learned metric exists, so "auto" must choose the paper-faithful medoid.
        assert result.cell_selection == "medoid"
        assert result.supervision is not None
        assert result.supervision.kind == "output"
        assert result.diagnostics["n_supervision_classes"] >= 2
        assert result.cluster_files

    def test_without_supervision_data_falls_back_to_koppen_geiger(
        self, synthetic_paths, synthetic_dir, tmp_path
    ):
        result = create_clusters(
            synthetic_dir,
            n_clusters=4,
            locally_weighted=True,
            lmnn_mode="diagonal",
            output_dir=str(tmp_path / "kg"),
            n_jobs=1,
            lmnn_kwargs={"max_epochs": 3, "patience": 2, "verbose": False},
        )
        assert result.mode == "lmnn"
        assert result.supervision is not None
        assert result.supervision.kind == "koppen_geiger"

    @pytest.mark.geo
    def test_ecoregion_supervision_in_one_call(self, synthetic_paths, synthetic_dir, tmp_path):
        gpd = pytest.importorskip("geopandas")
        box = pytest.importorskip("shapely.geometry").box
        from climclusterpy import DataRegistry

        registry = DataRegistry.from_soil_code(os.path.join(synthetic_dir, "soil_code.nc"))
        lats, lons = registry.get_valid_lat_lon()
        lo, hi = float(min(lats)) - 5, float(max(lats)) + 5
        west, east, mid = float(min(lons)) - 5, float(max(lons)) + 5, float(np.median(lons))
        shp = str(tmp_path / "eco.shp")
        gpd.GeoDataFrame(
            {"ECO_ID": [1, 2]},
            geometry=[box(west, lo, mid, hi), box(mid, lo, east, hi)],
            crs="EPSG:4326",
        ).to_file(shp)

        result = create_clusters(
            synthetic_dir,
            n_clusters=4,
            locally_weighted=True,
            supervision="ecoregions",
            ecoregions_shapefile=shp,
            lmnn_mode="diagonal",
            output_dir=str(tmp_path / "eco"),
            n_jobs=1,
            lmnn_kwargs={"max_epochs": 3, "patience": 2, "verbose": False},
        )
        assert result.supervision.kind == "ecoregions"
        assert result.supervision.n_classes == 2

    @pytest.mark.parametrize("form", ["result", "csv", "array"])
    def test_ready_made_labels_are_used_as_given(
        self, synthetic_paths, synthetic_dir, tmp_path, form
    ):
        """Cached labels (e.g. a climate-zone map that must not be re-derived) go straight in."""
        from climclusterpy import DataRegistry

        registry = DataRegistry.from_soil_code(os.path.join(synthetic_dir, "soil_code.nc"))
        ids = np.asarray(registry.get_valid_original_ids())
        labels = pd.DataFrame({"cell_id": ids, "cluster_label": (ids % 3) + 1})
        csv = str(tmp_path / "labels.csv")
        labels.to_csv(csv, index=False)
        given = {
            "result": __import__("climclusterpy").SupervisionResult(
                labels=labels, kind="koppen_geiger", n_classes=3
            ),
            "csv": csv,
            "array": labels["cluster_label"].to_numpy(),
        }[form]
        result = create_clusters(
            synthetic_dir,
            n_clusters=4,
            locally_weighted=True,
            supervision=given,
            lmnn_mode="diagonal",
            output_dir=str(tmp_path / form),
            n_jobs=1,
            lmnn_kwargs={"max_epochs": 3, "patience": 2, "verbose": False},
        )
        assert result.supervision.n_classes == 3
        assert result.supervision.kind == ("koppen_geiger" if form == "result" else "given")
        # Nothing is computed; a table from outside the folder is copied in, so the run
        # record still finds it after the folder is moved (0.7.0).
        sup_dir = os.path.join(result.output_dir, "supervision")
        assert not os.path.exists(sup_dir) or os.listdir(sup_dir) == ["labels.csv"]
