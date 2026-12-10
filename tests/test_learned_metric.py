"""A trained distance metric saved, loaded and applied again -- without training again.

Pinned here, through the public API:

* a metric saved with :meth:`LearnedMetric.save` loads back to the identical distance matrix, for
  every kind the package trains (low-rank, diagonal, global);
* applied to the features it was trained on, it reproduces the labels of the run that trained it,
  at the same and at another number of clusters -- the guarantee ``learned_metric=`` documents;
* ``create_clusters`` saves every metric it trains, and a later ``create_clusters(learned_metric=)``
  reuses it;
* features the metric was not trained on (other width, other names, other order) are refused, and
  so are training arguments that would have no effect;
* a ``model.pth`` pickled before 0.2.0 renamed the model's module still loads.
"""

from __future__ import annotations

import os
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

import climclusterpy as ccp
from climclusterpy.clustering.lmnn.saved import from_model, from_transform

torch = pytest.importorskip("torch", reason="the per-cell LMNN modes need the [lmnn] extra")

pytestmark = pytest.mark.lmnn

_EPOCHS = {"max_epochs": 3}


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 6))
    y = rng.integers(0, 4, 150)
    return X, y


def _trained(X, y, lmnn_mode, **kw):
    return ccp.cluster_matrix(
        X,
        6,
        locally_weighted=True,
        supervision=y,
        lmnn_mode=lmnn_mode,
        seed=3,
        return_model=True,
        return_distance_matrix=True,
        lmnn_kwargs=dict(_EPOCHS),
        **kw,
    )


@pytest.mark.parametrize("lmnn_mode", ["lowrank", "diagonal"])
def test_save_load_apply_reproduces_the_trained_labels(toy, tmp_path, lmnn_mode):
    X, y = toy
    trained = _trained(X, y, lmnn_mode, **({"rank": 3} if lmnn_mode == "lowrank" else {}))
    folder = from_model(trained.model).save(str(tmp_path / "m"))

    metric = ccp.load_metric(folder)
    assert metric.kind == ("lowrank" if lmnn_mode == "lowrank" else "diagonal")
    reused = ccp.cluster_matrix(X, 6, learned_metric=metric, return_distance_matrix=True)
    np.testing.assert_array_equal(reused.distance_matrix, trained.distance_matrix)
    np.testing.assert_array_equal(reused.labels, trained.labels)
    np.testing.assert_array_equal(reused.linkage, trained.linkage)
    # Another number of clusters is just another cut of the same dendrogram.
    from scipy.cluster.hierarchy import fcluster

    other = ccp.cluster_matrix(X, 3, learned_metric=folder)
    np.testing.assert_array_equal(other.labels, fcluster(trained.linkage, 3, "maxclust"))


def test_global_metric_round_trip(toy, tmp_path):
    X, _ = toy
    L = np.random.default_rng(1).normal(size=(4, X.shape[1]))
    metric = ccp.load_metric(from_transform(L).save(str(tmp_path / "g")))
    assert metric.kind == "global"
    np.testing.assert_array_equal(metric.transform, L)
    np.testing.assert_allclose(metric.transformed(X), X @ L.T)


class TestRefusesWhatTheMetricWasNotTrainedOn:
    @pytest.fixture
    def named(self, toy, tmp_path):
        X, y = toy
        trained = _trained(X, y, "lowrank", rank=2)
        names = [f"f{i}" for i in range(X.shape[1])]
        folder = from_model(trained.model, feature_names=names).save(str(tmp_path / "m"))
        return pd.DataFrame(X, columns=names), folder

    def test_other_width(self, toy, named):
        X, _ = toy
        _, folder = named
        with pytest.raises(ValueError, match="applies to 6 features; the feature matrix has 5"):
            ccp.cluster_matrix(X[:, :5], 4, learned_metric=folder)

    def test_same_names_other_order(self, named):
        frame, folder = named
        with pytest.raises(ValueError, match="the same names in another order"):
            ccp.cluster_matrix(frame[frame.columns[::-1]], 4, learned_metric=folder)

    def test_other_names(self, named):
        frame, folder = named
        with pytest.raises(ValueError, match="missing \\['f0'\\]"):
            ccp.cluster_matrix(frame.rename(columns={"f0": "g0"}), 4, learned_metric=folder)

    def test_matching_frame_is_accepted(self, named):
        frame, folder = named
        assert ccp.cluster_matrix(frame, 4, learned_metric=folder).n_clusters == 4

    @pytest.mark.parametrize(
        "kw",
        [{"rank": 4}, {"lmnn_mode": "diagonal"}, {"standardize": True}],
        ids=["rank", "lmnn_mode", "standardize"],
    )
    def test_training_arguments(self, named, kw):
        frame, folder = named
        with pytest.raises(ValueError):
            ccp.cluster_matrix(frame, 4, learned_metric=folder, **kw)

    def test_seed_is_ignored(self, named):
        """Nothing is trained, so the seed (default 0) cannot change the result."""
        frame, folder = named
        a = ccp.cluster_matrix(frame, 4, learned_metric=folder, seed=1)
        b = ccp.cluster_matrix(frame, 4, learned_metric=folder)
        np.testing.assert_array_equal(a.labels, b.labels)


def test_a_model_pickled_before_the_module_rename_still_loads(toy, tmp_path, monkeypatch):
    X, y = toy
    trained = _trained(X, y, "lowrank", rank=2)
    current = tmp_path / "current.pth"
    torch.save(trained.model, current)
    # Rewrite the pickle to name the module path every pre-0.2.0 artifact names. Same length,
    # so the pickle's length-prefixed strings stay valid.
    old, new = b"climclusterpy.clustering.lmnn.local", b"climclusterpy.clustering.lmnn_local"
    legacy = tmp_path / "model.pth"
    with zipfile.ZipFile(current) as src, zipfile.ZipFile(legacy, "w") as dst:
        for item in src.infolist():
            data = src.read(item)
            if item.filename.endswith("data.pkl"):
                assert old in data
                data = data.replace(old, new)
            dst.writestr(item, data)
    monkeypatch.delitem(sys.modules, "climclusterpy.clustering.lmnn_local", raising=False)

    metric = ccp.load_metric(str(tmp_path))
    assert metric.provenance["renamed_modules_needed"] == ["climclusterpy.clustering.lmnn_local"]
    np.testing.assert_array_equal(
        metric.distance_matrix(X, device="cpu"),
        from_model(trained.model).distance_matrix(X, device="cpu"),
    )


def test_nothing_to_load(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"neither metric\.json"):
        ccp.load_metric(str(tmp_path))


class TestCreateClusters:
    def _train(self, synthetic_dir, out, **kw):
        return ccp.create_clusters(
            synthetic_dir,
            n_clusters=4,
            locally_weighted=True,
            lmnn_mode="lowrank",
            rank=2,
            seed=1,
            output_dir=str(out),
            n_jobs=1,
            lmnn_kwargs={"max_epochs": 3, "patience": 2, "verbose": False},
            **kw,
        )

    def test_saves_the_metric_and_reuses_it(self, synthetic_paths, synthetic_dir, tmp_path):
        first = self._train(synthetic_dir, tmp_path / "train")
        assert first.learned_metric_dir == str(tmp_path / "train" / "learned_metric")
        saved = ccp.load_metric(first.learned_metric_dir)
        assert list(saved.feature_names) == list(first.feature_columns)
        assert ccp.load_clusters(first.output_dir).learned_metric_dir == first.learned_metric_dir

        again = ccp.create_clusters(
            synthetic_dir,
            n_clusters=4,
            learned_metric=first.learned_metric_dir,
            output_dir=str(tmp_path / "reuse"),
            n_jobs=1,
        )
        assert again.mode == "lmnn"
        assert again.learned_metric_dir is None
        assert again.diagnostics["learned_metric"]["trained_here"] is False
        pd.testing.assert_frame_equal(again.labels, first.labels)
        assert again.cell_selection == first.cell_selection == "medoid"

    def test_training_arguments_are_refused(self, synthetic_paths, synthetic_dir, tmp_path):
        with pytest.raises(ValueError, match="rank configure training a metric"):
            ccp.create_clusters(
                synthetic_dir,
                n_clusters=4,
                learned_metric=str(tmp_path / "nowhere"),
                rank=4,
                output_dir=str(tmp_path / "x"),
            )
        assert not os.path.exists(tmp_path / "x")


def test_bare_pickle_with_no_names_warns_in_create_clusters(
    synthetic_paths, synthetic_dir, tmp_path
):
    first = TestCreateClusters()._train(synthetic_dir, tmp_path / "train")
    metric = ccp.load_metric(first.learned_metric_dir)
    metric.feature_names = None
    with pytest.warns(UserWarning, match="records no feature names"):
        ccp.create_clusters(
            synthetic_dir,
            n_clusters=4,
            learned_metric=metric,
            output_dir=str(tmp_path / "reuse"),
            n_jobs=1,
        )
