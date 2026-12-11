"""``create_regions`` — an existing map used directly, with no distance learned and no clustering.

Everything here runs on the synthetic grid from ``tests/conftest.py`` with the light core only.
The route it covers is the cheapest one the package offers, so a test that quietly pulled in a
distance matrix or a metric learner would defeat the point; ``test_no_global_distance_matrix``
asserts that directly rather than trusting the call graph.
"""

from __future__ import annotations

import inspect
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import compute_supervision, create_regions, reconstruct_original_grid

_GRID_SPACING = 0.5


def _valid_cell_ids(registry):
    """The cell ids `create_regions` aligns a partition on, straight from the public registry."""
    return np.asarray(registry.get_valid_original_ids())


def _labels_frame(registry, n_regions=4):
    """A synthetic partition: valid cells dealt round-robin into ``n_regions`` classes."""
    ids = _valid_cell_ids(registry)
    return pd.DataFrame({"cell_id": ids, "cluster_label": np.arange(len(ids)) % n_regions})


class TestPartitionInputForms:
    """Five ways to hand in a map, one meaning."""

    def test_labels_dataframe(self, synthetic_dir, synthetic_data, tmp_path):
        _datasets, registry = synthetic_data
        result = create_regions(
            synthetic_dir,
            _labels_frame(registry, 4),
            output_dir=str(tmp_path / "regions"),
        )
        assert result.mode == "regions"
        assert result.n_clusters == 4
        assert result.cell_selection == "centroid"
        assert os.path.exists(result.labels_csv)
        assert os.path.exists(result.id_mapping_csv)
        assert result.diagnostics["n_regions"] == 4
        # The size distribution, not only the count: a published map is unbalanced by nature and
        # the smallest region changes what a reconstruction score means.
        assert result.diagnostics["region_size_min"] >= 1
        assert result.diagnostics["region_size_max"] >= result.diagnostics["region_size_min"]

    def test_labels_csv(self, synthetic_dir, synthetic_data, tmp_path):
        _datasets, registry = synthetic_data
        csv = str(tmp_path / "map.csv")
        _labels_frame(registry, 3).to_csv(csv, index=False)
        result = create_regions(synthetic_dir, csv, output_dir=str(tmp_path / "r"))
        assert result.n_clusters == 3

    def test_bare_array_is_positional(self, synthetic_dir, synthetic_data, tmp_path):
        _datasets, registry = synthetic_data
        n = len(_valid_cell_ids(registry))
        result = create_regions(
            synthetic_dir,
            np.arange(n) % 5,
            output_dir=str(tmp_path / "r"),
        )
        assert result.n_clusters == 5

    def test_supervision_result(self, synthetic_dir, synthetic_monthly_climatology, tmp_path):
        supervision = compute_supervision(
            "koppen_geiger",
            features=synthetic_monthly_climatology,
            output_dir=str(tmp_path / "sup"),
        )
        result = create_regions(
            synthetic_dir,
            supervision,
            output_dir=str(tmp_path / "r"),
        )
        assert result.supervision is supervision
        assert result.n_clusters == supervision.n_classes
        assert "koppen_geiger" in result.diagnostics["partition_source"]

    def test_koppen_geiger_literal_needs_no_external_data(
        self, synthetic_dir, synthetic_data, tmp_path
    ):
        """The whole point of the climate-classification route: nothing but the climate input."""
        result = create_regions(
            synthetic_dir,
            "koppen_geiger",
            output_dir=str(tmp_path / "r"),
        )
        assert result.mode == "regions"
        assert result.supervision is not None
        assert result.supervision.kind == "koppen_geiger"
        assert result.n_clusters == result.supervision.n_classes


class TestTheNumberOfRegionsIsCountedNotRequested:
    def test_no_n_clusters_parameter(self):
        assert "n_clusters" not in inspect.signature(create_regions).parameters

    def test_absent_classes_are_simply_absent(self, synthetic_dir, synthetic_data, tmp_path):
        """A map whose classes do not all occur on the grid has fewer regions, and says so."""
        _datasets, registry = synthetic_data
        frame = _labels_frame(registry, 4)
        frame.loc[frame.cluster_label == 3, "cluster_label"] = 2  # class 3 never occurs
        result = create_regions(synthetic_dir, frame, output_dir=str(tmp_path / "r"))
        assert result.n_clusters == 3


class TestRepresentativeRules:
    def test_medoid_needs_no_learned_metric(self, synthetic_dir, synthetic_data, tmp_path):
        """``create_clusters`` REFUSES medoid without a learned distance; here it is available.

        That asymmetry is deliberate and is the reason this test exists: on a categorical
        partition a feature-space medoid is perfectly well defined, and refusing it would have
        left the cheapest route with only one representative rule.
        """
        _datasets, registry = synthetic_data
        result = create_regions(
            synthetic_dir,
            _labels_frame(registry, 4),
            cell_selection="medoid",
            output_dir=str(tmp_path / "r"),
        )
        assert result.cell_selection == "medoid"
        assert result.diagnostics["cell_selection"] == "medoid"

    def test_auto_is_not_a_rule_here(self, synthetic_dir):
        # Raises on the argument, before any data is touched -- no fixture needed.
        with pytest.raises(ValueError, match=r"centroid.*medoid"):
            create_regions(synthetic_dir, [0], cell_selection="auto")

    def test_the_medoid_is_the_medoid(self):
        """Against the DEFINITION, brute-forced, not against another implementation of it.

        A medoid is the member with the smallest total distance to the other members of its
        region. Checking the region route against the package's own ``select_medoids`` would only
        prove the two agree; this proves the answer is right.
        """
        from climclusterpy.api import _feature_space_medoids

        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 3))
        labels = np.arange(40) % 4
        got = _feature_space_medoids(X, labels)

        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            sums = [np.linalg.norm(X[members] - X[i], axis=1).sum() for i in members]
            assert got[int(label)] == int(members[int(np.argmin(sums))])


class TestItReallySkipsTheExpensivePart:
    def test_no_global_distance_matrix(self, synthetic_dir, synthetic_data, tmp_path, monkeypatch):
        """No ``n x n`` matrix over the whole grid is ever formed, at either representative rule.

        The route exists because that matrix is 18 GB on the global half-degree land grid. A
        regression that reintroduced it would still pass every accuracy test, so the absence is
        asserted on the shape of what ``pdist`` is actually asked for.
        """
        import scipy.spatial.distance as ssd

        _datasets, registry = synthetic_data
        n_cells = len(_valid_cell_ids(registry))
        seen: list[int] = []
        real_pdist = ssd.pdist

        def spy(X, *a, **kw):
            seen.append(int(np.asarray(X).shape[0]))
            return real_pdist(X, *a, **kw)

        monkeypatch.setattr(ssd, "pdist", spy)
        create_regions(
            synthetic_dir,
            _labels_frame(registry, 4),
            cell_selection="medoid",
            output_dir=str(tmp_path / "r"),
        )
        assert seen, "the medoid rule should have measured distances at all"
        assert max(seen) < n_cells, (
            f"a distance block over {max(seen)} of {n_cells} cells was built; the region route "
            "must never form a matrix over the whole grid"
        )

    def test_no_rank_or_supervision_arguments(self):
        params = set(inspect.signature(create_regions).parameters)
        assert not params & {"rank", "lmnn_mode", "lmnn_k", "locally_weighted"}

    def test_seed_draws_the_same_cells_by_default(self):
        # The draw of 'random'/'distributed' is reproducible unless asked otherwise; with a
        # computed representative nothing here is random and the seed changes nothing.
        assert inspect.signature(create_regions).parameters["seed"].default == 0


class TestRoundTrip:
    @pytest.mark.roundtrip
    def test_every_cell_gets_its_own_region_value_back(
        self, synthetic_dir, synthetic_data, tmp_path
    ):
        """The correctness gate, and the reason the return type is ``CreateClustersResult``.

        A partition that was never clustered has to survive the same round trip a clustering
        does: reduced grid out, one model value per region, every original cell given back its
        own region's value. ``reconstruct_original_grid`` is called with no extra arguments, so
        this also asserts the two doors return something interchangeable.
        """
        _datasets, registry = synthetic_data
        regions = create_regions(
            synthetic_dir,
            _labels_frame(registry, 4),
            output_dir=str(tmp_path / "regions"),
            n_jobs=1,
        )

        # Stand in for the vegetation model: read the reduced grid it would have run on and emit
        # one distinct value per region, in the lat/lon layout LPJmL writes.
        with xr.open_dataset(regions.netcdf_files["temperature"]) as ds:
            reduced = ds.load()
        label_grid = reduced["cluster_label"]
        values = np.full(label_grid.shape, np.nan, dtype="float32")
        finite = np.isfinite(label_grid.values) & (label_grid.values >= 0)  # -1 = no cluster
        values[finite] = label_grid.values[finite] * 100.0

        n_time = 2
        run_output = str(tmp_path / "vegc_model_run.nc")
        xr.Dataset(
            {"vegc": (("time", "lat", "lon"), np.broadcast_to(values, (n_time, *values.shape)))},
            coords={
                "time": np.arange(n_time),
                "lat": label_grid["latitude"].values,
                "lon": label_grid["longitude"].values,
            },
        ).to_netcdf(run_output)

        result = reconstruct_original_grid(run_output, clusters=regions)
        assert result.kind == "output"

        with xr.open_dataset(result.path) as ds:
            recon = ds["vegc"].load()

        positions = np.argwhere(regions.registry.get_valid_mask())
        labels = regions.labels["cluster_label"].to_numpy()
        assert len(positions) == len(labels)
        for k, (i, j) in enumerate(positions):
            got = recon.values[:, i, j] if "time" in recon.dims else recon.values[i, j]
            assert np.allclose(got, float(labels[k]) * 100.0), (
                f"cell {regions.labels['cell_id'].iloc[k]} (region {labels[k]}) "
                f"reconstructed as {got}"
            )


class TestPartialCoverageIsRefused:
    def test_a_cell_without_a_region_raises(self, synthetic_dir, synthetic_data, tmp_path):
        _datasets, registry = synthetic_data
        frame = _labels_frame(registry, 4).iloc[:-3]
        with pytest.raises(ValueError, match="without a label"):
            create_regions(synthetic_dir, frame, output_dir=str(tmp_path / "r"))

    def test_a_wrong_length_array_raises(self, synthetic_dir, synthetic_data, tmp_path):
        with pytest.raises(ValueError, match="POSITIONALLY"):
            create_regions(synthetic_dir, np.arange(7), output_dir=str(tmp_path / "r"))

    def test_a_table_without_cluster_label_raises(self, synthetic_dir, synthetic_data, tmp_path):
        with pytest.raises(ValueError, match="cluster_label"):
            create_regions(
                synthetic_dir,
                pd.DataFrame({"cell_id": [0, 1], "zone": [1, 2]}),
                output_dir=str(tmp_path / "r"),
            )

    # Without geopandas the missing extra is reported first (ImportError).
    @pytest.mark.geo
    def test_ecoregions_without_a_shapefile_says_so(self, synthetic_dir, synthetic_data, tmp_path):
        with pytest.raises(ValueError, match="ecoregions_shapefile"):
            create_regions(synthetic_dir, "ecoregions", output_dir=str(tmp_path / "r"))

    def test_an_unknown_string_is_not_silently_a_literal(
        self, synthetic_dir, synthetic_data, tmp_path
    ):
        with pytest.raises(ValueError, match="neither 'koppen_geiger'"):
            create_regions(synthetic_dir, "biomes", output_dir=str(tmp_path / "r"))
