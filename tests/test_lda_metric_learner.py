"""
Tests for LDAMetricLearner and soil one-hot encoding.

Covers:
  - LDAMetricLearner.fit / transform / feature_importance_
  - Cache save/load round-trip
  - supervision parameter validation
  - encode_soil_code correctness (NaN handling, column names, encoder cache)
  - summarize_soil_features produces OHE columns instead of raw soil_code
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from climclusterpy.clustering.lmnn import LDAMetricLearner
from climclusterpy.features import encode_soil_code
from climclusterpy.features.soil import summarize_soil_features

# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture
def simple_data():
    """80 samples, 10 features, 4 balanced classes."""
    rng = np.random.default_rng(42)
    n_per_class = 20
    n_classes = 4
    # Give classes clearly different means so LDA has something to separate
    X = np.vstack([rng.standard_normal((n_per_class, 10)) + i * 3 for i in range(n_classes)])
    y = np.repeat(np.arange(n_classes), n_per_class)
    return X, y


# ===========================================================================
# LDAMetricLearner tests
# ===========================================================================


class TestLDAMetricLearner:
    def test_fit_and_transform_shape(self, simple_data):
        X, y = simple_data
        learner = LDAMetricLearner(supervision="kg")
        learner.fit(X, y)
        X_t = learner.transform(X)
        # n_components = n_classes - 1 = 3 (capped at n_features=10)
        assert X_t.shape == (len(X), 3), f"Expected (80, 3), got {X_t.shape}"

    def test_transform_requires_fit(self, simple_data):
        X, _ = simple_data
        learner = LDAMetricLearner(supervision="kg")
        with pytest.raises(RuntimeError, match="fit"):
            learner.transform(X)

    def test_feature_importance_sums_to_one(self, simple_data):
        X, y = simple_data
        learner = LDAMetricLearner(supervision="kg").fit(X, y)
        imp = learner.feature_importance_
        assert imp.shape == (X.shape[1],)
        assert abs(imp.sum() - 1.0) < 1e-6, f"importance sum = {imp.sum()}"
        assert np.all(imp >= 0), "importance values must be non-negative"

    def test_feature_importance_requires_fit(self):
        learner = LDAMetricLearner(supervision="kg")
        with pytest.raises(RuntimeError, match="fit"):
            _ = learner.feature_importance_

    def test_feature_importance_df(self, simple_data):
        X, y = simple_data
        feature_names = [f"feat_{i}" for i in range(X.shape[1])]
        learner = LDAMetricLearner(supervision="kg").fit(X, y)
        df = learner.feature_importance_df(feature_names)
        assert list(df.columns) == ["feature", "importance"]
        assert len(df) == X.shape[1]
        # Should be sorted descending
        assert df["importance"].is_monotonic_decreasing

    def test_supervision_validation(self):
        with pytest.raises(ValueError, match="supervision"):
            LDAMetricLearner(supervision="bad_value")

    def test_both_supervision_values(self, simple_data):
        X, y = simple_data
        for sup in ("kg", "ecoregion"):
            learner = LDAMetricLearner(supervision=sup)
            learner.fit(X, y)
            assert learner.n_components_ == 3

    def test_n_components_capped_at_n_features(self):
        """When n_classes - 1 > n_features, n_components is capped."""
        rng = np.random.default_rng(0)
        # 30 classes, only 5 features → n_components = 5
        X = rng.standard_normal((60, 5))
        y = np.arange(60) % 30  # 30 classes, 2 samples each
        learner = LDAMetricLearner(supervision="kg").fit(X, y)
        assert learner.n_components_ == 5
        assert learner.transform(X).shape == (60, 5)

    def test_n_components_capped_at_n_classes_minus_one(self):
        """Standard case: 3 classes, 20 features → n_components = 2."""
        rng = np.random.default_rng(0)
        X = rng.standard_normal((60, 20))
        y = np.repeat([0, 1, 2], 20)
        learner = LDAMetricLearner(supervision="kg").fit(X, y)
        assert learner.n_components_ == 2
        assert learner.transform(X).shape[1] == 2

    def test_cache_save_and_load(self, simple_data, tmp_path):
        X, y = simple_data
        learner = LDAMetricLearner(
            supervision="kg",
            cache_dir=str(tmp_path),
        )
        learner.fit(X, y)

        # Check pickle file was created, named by the data it was fitted on
        cache_files = list(tmp_path.glob("lda_kg_*.pkl"))
        assert len(cache_files) == 1, "Cache file was not created"

        # Load from cache — should not refit
        learner2 = LDAMetricLearner(
            supervision="kg",
            cache_dir=str(tmp_path),
        )
        learner2.fit(X, y)  # should load from cache

        # Results must be identical
        np.testing.assert_array_equal(
            learner.scalings_,
            learner2.scalings_,
            err_msg="Scalings differ after cache reload",
        )
        np.testing.assert_array_almost_equal(
            learner.feature_importance_,
            learner2.feature_importance_,
        )

    def test_cache_is_not_served_to_other_data(self, simple_data, tmp_path):
        # The cache used to be keyed on the supervision name alone, so a second fit on
        # different cells in the same folder got the first fit's metric back.
        X, y = simple_data
        first = LDAMetricLearner(supervision="kg", cache_dir=str(tmp_path)).fit(X, y)
        other = LDAMetricLearner(supervision="kg", cache_dir=str(tmp_path)).fit(
            X[::-1] * 2.0, y[::-1]
        )
        assert len(list(tmp_path.glob("lda_kg_*.pkl"))) == 2
        assert not np.allclose(first.scalings_, other.scalings_)

    def test_force_recompute_ignores_cache(self, simple_data, tmp_path):
        X, y = simple_data
        # First fit
        learner = LDAMetricLearner(supervision="kg", cache_dir=str(tmp_path))
        learner.fit(X, y)

        # Corrupt the cache file
        (cache_file,) = tmp_path.glob("lda_kg_*.pkl")
        cache_file.write_bytes(b"garbage")

        # force_recompute=True should ignore the corrupt cache and refit
        learner2 = LDAMetricLearner(
            supervision="kg",
            cache_dir=str(tmp_path),
            force_recompute=True,
        )
        learner2.fit(X, y)  # should not raise
        assert learner2.n_components_ == 3

    def test_no_cache_dir(self, simple_data):
        """Works fine with cache_dir=None."""
        X, y = simple_data
        learner = LDAMetricLearner(supervision="ecoregion", cache_dir=None)
        learner.fit(X, y)
        X_t = learner.transform(X)
        assert X_t.shape[0] == len(X)

    def test_discriminant_separation(self, simple_data):
        """LDA-transformed features should be more class-separable."""
        from sklearn.metrics import silhouette_score

        X, y = simple_data
        learner = LDAMetricLearner(supervision="kg").fit(X, y)
        X_t = learner.transform(X)
        sil_original = silhouette_score(X, y)
        sil_transformed = silhouette_score(X_t, y)
        # LDA should improve (or at least not collapse) silhouette
        assert sil_transformed >= sil_original - 0.05, (
            f"LDA silhouette ({sil_transformed:.3f}) much worse than original ({sil_original:.3f})"
        )


# ===========================================================================
# encode_soil_code tests
# ===========================================================================


class TestEncodeSoilCode:
    def test_basic_column_names(self):
        codes = np.array([1.0, 3.0, 7.0, 1.0, 3.0])
        df, enc = encode_soil_code(codes)
        assert set(df.columns) == {"soil_code_1", "soil_code_3", "soil_code_7"}
        assert df.shape == (5, 3)

    def test_binary_values(self):
        codes = np.array([1.0, 3.0, 7.0])
        df, _ = encode_soil_code(codes)
        # All values must be exactly 0 or 1
        assert set(df.values.ravel().tolist()).issubset({0.0, 1.0})

    def test_nan_becomes_all_zeros(self):
        """A NaN cell should produce all-zero OHE row (no sentinel column)."""
        codes = np.array([1.0, np.nan, 3.0])
        df, _ = encode_soil_code(codes)
        assert "soil_code_nan" not in df.columns
        # Row 1 (NaN) should sum to 0
        assert df.iloc[1].sum() == 0.0

    def test_encoder_cache_round_trip(self, tmp_path):
        codes = np.array([2.0, 5.0, 8.0, 2.0])
        cache = str(tmp_path / "enc.pkl")
        df1, enc1 = encode_soil_code(codes, encoder_cache_path=cache)

        # Load from cache
        df2, enc2 = encode_soil_code(codes, encoder_cache_path=cache)

        pd.testing.assert_frame_equal(df1, df2)
        assert list(enc1.categories_[0]) == list(enc2.categories_[0])

    def test_encoder_cache_unknown_category(self, tmp_path):
        """Encoder fitted on codes [1,3,7] should silently drop unknown code 9
        (handle_unknown='ignore' → all zeros)."""
        cache = str(tmp_path / "enc.pkl")
        train_codes = np.array([1.0, 3.0, 7.0])
        encode_soil_code(train_codes, encoder_cache_path=cache)

        # Now encode data with a new unseen code
        new_codes = np.array([1.0, 9.0, 3.0])
        df, _ = encode_soil_code(new_codes, encoder_cache_path=cache)
        # Row 1 (code=9, unseen) should produce all zeros
        assert df.iloc[1].sum() == 0.0

    def test_dtype_float32(self):
        codes = np.array([1.0, 2.0, 3.0])
        df, _ = encode_soil_code(codes)
        assert df.dtypes[0] == np.float32

    def test_single_category(self):
        """Edge case: all cells have the same soil code."""
        codes = np.array([5.0, 5.0, 5.0])
        df, _ = encode_soil_code(codes)
        assert df.shape == (3, 1)
        assert list(df.columns) == ["soil_code_5"]
        assert (df["soil_code_5"] == 1.0).all()


# ===========================================================================
# summarize_soil_features integration test (lightweight mock registry)
# ===========================================================================


class _MockRegistry:
    """Minimal stand-in for DataRegistry that returns a fixed array."""

    def __init__(self, n_cells: int, lats, lons, flat_vals):
        self._lats = lats
        self._lons = lons
        self._flat_vals = flat_vals  # dict var_name → 1-D array

    def get_valid_lat_lon(self):
        return self._lats, self._lons

    def flatten_on_valid(self, da):
        # da here is actually the key string in our mock
        return self._flat_vals[da]


def _make_mock_datasets(n_cells: int, soil_codes: np.ndarray, soil_depths: np.ndarray):
    """Return fake dataset dicts compatible with summarize_soil_features."""

    class _MockDS:
        def __init__(self, varname, values):
            self._varname = varname
            self._values = values
            self.data_vars = {varname: self}

        def __getitem__(self, key):
            return self

        @property
        def dims(self):
            return {}

    # We'll monkey-patch flatten_on_valid in the registry instead
    soil_code_ds = _MockDS("soil_code", soil_codes)
    soil_depth_ds = _MockDS("soil_depth", soil_depths)
    return {"soil_code": soil_code_ds, "soil_depth": soil_depth_ds}


class TestSummarizeSoilFeaturesOHE:
    def test_ohe_columns_present_no_soil_code_column(self, tmp_path):
        """summarize_soil_features must produce soil_code_* columns, not soil_code."""
        n_cells = 10
        rng = np.random.default_rng(7)
        lats = np.linspace(0, 9, n_cells)
        lons = np.linspace(10, 19, n_cells)
        soil_codes = rng.choice([3, 5, 9], n_cells).astype(float)
        soil_depths = rng.uniform(0.5, 2.0, n_cells)

        datasets = _make_mock_datasets(n_cells, soil_codes, soil_depths)

        flat_map = {
            datasets["soil_code"]["soil_code"]: soil_codes,
            datasets["soil_depth"]["soil_depth"]: soil_depths,
        }

        class PatchedRegistry(_MockRegistry):
            def flatten_on_valid(self, da):
                return flat_map[da]

        registry = PatchedRegistry(n_cells, lats, lons, flat_map)

        enc_path = str(tmp_path / "soil_enc.pkl")
        df = summarize_soil_features(datasets, registry, encoder_cache_path=enc_path)

        # raw 'soil_code' column must NOT be present
        assert "soil_code" not in df.columns, (
            "soil_code integer column should be replaced by OHE columns"
        )

        # OHE columns must be present
        ohe_cols = [c for c in df.columns if c.startswith("soil_code_")]
        assert len(ohe_cols) > 0, "No soil_code_* OHE columns found"
        assert len(ohe_cols) == len(np.unique(soil_codes)), (
            f"Expected {len(np.unique(soil_codes))} OHE columns, got {len(ohe_cols)}"
        )

        # soil_depth must still be present
        assert "soil_depth" in df.columns

        # All OHE values must be 0 or 1
        assert set(df[ohe_cols].values.ravel().tolist()).issubset({0.0, 1.0})

        # Encoder cache was saved
        assert Path(enc_path).exists()
