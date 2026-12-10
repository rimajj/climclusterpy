"""
Tests for the restructured feature-filtering pipeline:
- compute_kg_diagnostic_features
- remove_correlated_features with protected_cols
- diagnostic_pca_filter with protected_cols
- apply_block_pca_compression (round-trip and cache)
"""

from __future__ import annotations

import tempfile

import numpy as np
import pandas as pd
import pytest

from climclusterpy.features import (
    apply_block_pca_compression,
    compute_kg_diagnostic_features,
    diagnostic_pca_filter,
    remove_correlated_features,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_monthly_arrays(n_cells: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return synthetic (n_cells, 12) temperature and precipitation arrays."""
    rng = np.random.default_rng(seed)
    # Temperature: realistic seasonal cycle centred on 10 °C
    base_T = rng.uniform(-5, 25, size=n_cells)[:, None]
    amp_T = rng.uniform(5, 20, size=n_cells)[:, None]
    months = np.arange(12)
    monthly_T = (base_T + amp_T * np.cos((months - 6) * np.pi / 6)).astype(np.float32)

    # Precipitation: seasonal cycle with positive values
    base_P = rng.uniform(10, 80, size=n_cells)[:, None]
    amp_P = rng.uniform(5, 40, size=n_cells)[:, None]
    monthly_P = np.clip(base_P + amp_P * np.cos((months - 3) * np.pi / 6), 1.0, None).astype(
        np.float32
    )

    return monthly_T, monthly_P


def _make_latitudes(n_cells: int = 50, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-90, 90, size=n_cells).astype(np.float32)


# ---------------------------------------------------------------------------
# compute_kg_diagnostic_features
# ---------------------------------------------------------------------------


class TestComputeKgDiagnosticFeatures:
    def test_output_keys(self):
        T, P = _make_monthly_arrays(30)
        lats = _make_latitudes(30)
        result = compute_kg_diagnostic_features(T, P, lats)
        expected = {
            "kg_diag_T_cold",
            "kg_diag_T_warm",
            "kg_diag_P_dry_min",
            "kg_diag_P_wet_max",
            "kg_diag_P_dry_summer",
            "kg_diag_P_dry_winter",
            "kg_diag_P_seasonality_ratio",
            "kg_diag_aridity_index",
        }
        assert set(result.keys()) == expected

    def test_output_shapes(self):
        n = 40
        T, P = _make_monthly_arrays(n)
        lats = _make_latitudes(n)
        result = compute_kg_diagnostic_features(T, P, lats)
        for key, arr in result.items():
            assert arr.shape == (n,), f"{key} has wrong shape {arr.shape}"

    def test_T_cold_leq_T_warm(self):
        T, P = _make_monthly_arrays(50)
        lats = _make_latitudes(50)
        result = compute_kg_diagnostic_features(T, P, lats)
        assert np.all(result["kg_diag_T_cold"] <= result["kg_diag_T_warm"])

    def test_P_dry_min_leq_P_wet_max(self):
        T, P = _make_monthly_arrays(50)
        lats = _make_latitudes(50)
        result = compute_kg_diagnostic_features(T, P, lats)
        assert np.all(result["kg_diag_P_dry_min"] <= result["kg_diag_P_wet_max"])

    def test_seasonality_ratio_clipped(self):
        T, P = _make_monthly_arrays(50)
        lats = _make_latitudes(50)
        result = compute_kg_diagnostic_features(T, P, lats)
        ratio = result["kg_diag_P_seasonality_ratio"]
        assert np.all(ratio >= 1.0)
        assert np.all(ratio <= 100.0)

    def test_hemisphere_logic_nh(self):
        """NH cell: summer dry-season months are Apr–Sep (indices 3–8)."""
        T = np.ones((1, 12), dtype=np.float32) * 10.0
        # Make only winter months (Oct–Mar, idx 9-11, 0-2) very wet; summer dry
        P = np.ones((1, 12), dtype=np.float32) * 100.0
        P[0, 3:9] = 1.0  # NH summer: very dry
        lats = np.array([50.0], dtype=np.float32)  # Northern Hemisphere
        result = compute_kg_diagnostic_features(T, P, lats)
        assert result["kg_diag_P_dry_summer"][0] == pytest.approx(1.0)
        # NH winter months (Oct–Mar) were all set to 100 mm → dry-winter min = 100
        assert result["kg_diag_P_dry_winter"][0] == pytest.approx(100.0)

    def test_hemisphere_logic_sh(self):
        """SH cell: summer months are Oct–Mar (indices 9–11, 0–2)."""
        T = np.ones((1, 12), dtype=np.float32) * 10.0
        P = np.ones((1, 12), dtype=np.float32) * 100.0
        # SH summer = Oct-Mar: indices 9,10,11,0,1,2 → make them dry
        P[0, [9, 10, 11, 0, 1, 2]] = 2.0
        lats = np.array([-45.0], dtype=np.float32)  # Southern Hemisphere
        result = compute_kg_diagnostic_features(T, P, lats)
        assert result["kg_diag_P_dry_summer"][0] == pytest.approx(2.0)
        assert result["kg_diag_P_dry_winter"][0] == pytest.approx(100.0)

    def test_aridity_index_formula(self):
        """Default: sum(P_monthly) - 10 * Pth; the formula of 0.7.0 and earlier on request."""
        T = np.full((1, 12), 15.0, dtype=np.float32)  # T_annual = 15
        P = np.full((1, 12), 10.0, dtype=np.float32)  # P_annual = 120, evenly spread
        lats = np.array([0.0], dtype=np.float32)
        result = compute_kg_diagnostic_features(T, P, lats)
        expected = 120.0 - 10.0 * (2.0 * 15.0 + 14.0)  # 120 - 440 = -320: arid
        assert result["kg_diag_aridity_index"][0] == pytest.approx(expected, abs=1e-3)
        old = compute_kg_diagnostic_features(T, P, lats, aridity_index="climclusterpy-0.6")
        expected = 120.0 - (2.0 * 15.0 + 28.0)  # 120 - 58 = 62
        assert old["kg_diag_aridity_index"][0] == pytest.approx(expected, abs=1e-3)


# ---------------------------------------------------------------------------
# remove_correlated_features — protected_cols
# ---------------------------------------------------------------------------


class TestRemoveCorrelatedFeaturesProtected:
    def _make_df(self, n: int = 100) -> tuple[pd.DataFrame, list[str]]:
        rng = np.random.default_rng(42)
        # Three summary cols + 12 monthly T + 12 monthly P + 2 kg_diag cols
        tas_months = [f"tas_month_{m:02d}" for m in range(1, 13)]
        pr_months = [f"pr_month_{m:02d}" for m in range(1, 13)]
        kg_cols = ["kg_diag_T_cold", "kg_diag_aridity_index"]
        summary = ["tas_mean_annual", "pr_mean_annual", "rsds_mean"]

        data = {c: rng.standard_normal(n) for c in summary + tas_months + pr_months + kg_cols}
        # Make two summary cols perfectly correlated to ensure removal
        data["pr_mean_annual"] = data["tas_mean_annual"] * 2.0 + 1.0
        df = pd.DataFrame(data)
        feature_cols = summary + tas_months + pr_months + kg_cols
        return df, feature_cols

    def test_protected_cols_never_removed(self):
        df, feature_cols = self._make_df()
        tas_months = [c for c in feature_cols if c.startswith("tas_month_")]
        pr_months = [c for c in feature_cols if c.startswith("pr_month_")]
        kg_cols = [c for c in feature_cols if c.startswith("kg_diag_")]

        df_out, removed, _ = remove_correlated_features(df, feature_cols, threshold=0.5)

        # None of the protected cols should be in removed list
        protected = set(tas_months + pr_months + kg_cols)
        removed_set = set(removed)
        assert not (protected & removed_set), (
            f"Protected cols were removed: {protected & removed_set}"
        )

    def test_explicit_protected_cols(self):
        df, feature_cols = self._make_df()
        protected = ["tas_mean_annual", "pr_mean_annual"]
        df_out, removed, _ = remove_correlated_features(
            df, feature_cols, threshold=0.5, protected_cols=protected
        )
        for col in protected:
            assert col in df_out.columns, f"Protected col '{col}' was dropped"

    def test_correlated_summaries_removed_when_not_protected(self):
        df, feature_cols = self._make_df()
        # Use only summary + kg_diag; no auto-protected monthly cols
        small_cols = [
            "tas_mean_annual",
            "pr_mean_annual",
            "rsds_mean",
            "kg_diag_T_cold",
            "kg_diag_aridity_index",
        ]
        df_out, removed, _ = remove_correlated_features(
            df,
            small_cols,
            threshold=0.5,
            protected_cols=["kg_diag_T_cold", "kg_diag_aridity_index"],
        )
        # pr_mean_annual should be removed (perfectly correlated with tas_mean_annual)
        assert "pr_mean_annual" in removed or "tas_mean_annual" in removed
        # kg_diag cols must survive
        assert "kg_diag_T_cold" in df_out.columns
        assert "kg_diag_aridity_index" in df_out.columns


# ---------------------------------------------------------------------------
# diagnostic_pca_filter — protected_cols
# ---------------------------------------------------------------------------


class TestDiagnosticPcaFilterProtected:
    def _make_df(self, n: int = 150) -> tuple[pd.DataFrame, list[str]]:
        rng = np.random.default_rng(7)
        tas_months = [f"tas_month_{m:02d}" for m in range(1, 13)]
        pr_months = [f"pr_month_{m:02d}" for m in range(1, 13)]
        kg_cols = ["kg_diag_T_cold", "kg_diag_T_warm", "kg_diag_P_dry_min", "kg_diag_aridity_index"]
        summary = [f"climate_feat_{i}" for i in range(5)]

        data: dict = {}
        for c in summary:
            data[c] = rng.standard_normal(n)
        for c in tas_months + pr_months:
            data[c] = rng.standard_normal(n)
        for c in kg_cols:
            data[c] = rng.standard_normal(n)
        df = pd.DataFrame(data)
        feature_cols = summary + tas_months + pr_months + kg_cols
        return df, feature_cols

    def test_protected_cols_never_removed(self):
        df, feature_cols = self._make_df()
        tas_months = [c for c in feature_cols if c.startswith("tas_month_")]
        pr_months = [c for c in feature_cols if c.startswith("pr_month_")]
        kg_cols = [c for c in feature_cols if c.startswith("kg_diag_")]
        protected = tas_months + pr_months + kg_cols

        df_out, diag = diagnostic_pca_filter(
            df, feature_cols, variance_threshold=0.90, contrib_threshold=0.05
        )

        removed_set = set(diag["removed_features"])
        protected_set = set(protected)
        assert not (protected_set & removed_set), (
            f"Protected cols were removed: {protected_set & removed_set}"
        )

    def test_auto_protection_for_pc_cols(self):
        """Columns named tas_month_PC* are also auto-protected."""
        rng = np.random.default_rng(9)
        n = 100
        pc_cols = [f"tas_month_PC{i}" for i in range(1, 4)]
        other = [f"feat_{i}" for i in range(5)]
        data = {c: rng.standard_normal(n) for c in pc_cols + other}
        df = pd.DataFrame(data)
        feature_cols = pc_cols + other

        df_out, diag = diagnostic_pca_filter(
            df, feature_cols, variance_threshold=0.80, contrib_threshold=0.10
        )
        removed_set = set(diag["removed_features"])
        for col in pc_cols:
            assert col not in removed_set, f"PC col '{col}' was incorrectly removed"


# ---------------------------------------------------------------------------
# apply_block_pca_compression
# ---------------------------------------------------------------------------


class TestApplyBlockPcaCompression:
    def _make_df_with_monthly(self, n: int = 80) -> tuple[pd.DataFrame, list[str], list[str]]:
        rng = np.random.default_rng(3)
        T, P = _make_monthly_arrays(n, seed=3)
        tas_cols = [f"tas_month_{m:02d}" for m in range(1, 13)]
        pr_cols = [f"pr_month_{m:02d}" for m in range(1, 13)]
        extra = {
            "tas_mean_annual": rng.standard_normal(n),
            "kg_diag_aridity_index": rng.standard_normal(n),
        }
        data = {
            **{c: T[:, i] for i, c in enumerate(tas_cols)},
            **{c: P[:, i] for i, c in enumerate(pr_cols)},
            **extra,
        }
        df = pd.DataFrame(data)
        return df, tas_cols, pr_cols

    def test_raw_monthly_cols_dropped(self):
        df, tas_cols, pr_cols = self._make_df_with_monthly()
        with tempfile.TemporaryDirectory() as tmp:
            df_out, info = apply_block_pca_compression(df, tas_cols, pr_cols, tmp)
        for col in tas_cols + pr_cols:
            assert col not in df_out.columns, f"Raw monthly col '{col}' not dropped"

    def test_pc_cols_created(self):
        df, tas_cols, pr_cols = self._make_df_with_monthly()
        with tempfile.TemporaryDirectory() as tmp:
            df_out, info = apply_block_pca_compression(df, tas_cols, pr_cols, tmp)
        for col in info["tas_pc_cols"] + info["pr_pc_cols"]:
            assert col in df_out.columns, f"PC col '{col}' missing"

    def test_variance_threshold_respected(self):
        """Number of PCs should match requested 99% variance."""
        df, tas_cols, pr_cols = self._make_df_with_monthly(200)
        with tempfile.TemporaryDirectory() as tmp:
            df_out, info = apply_block_pca_compression(
                df, tas_cols, pr_cols, tmp, variance_threshold=0.99
            )
        pca_tas = info["pca_tas"]
        n_tas = info["n_tas_pcs"]
        cumvar = np.cumsum(pca_tas.explained_variance_ratio_)
        assert cumvar[n_tas - 1] >= 0.99

    def test_extra_cols_preserved(self):
        df, tas_cols, pr_cols = self._make_df_with_monthly()
        with tempfile.TemporaryDirectory() as tmp:
            df_out, info = apply_block_pca_compression(df, tas_cols, pr_cols, tmp)
        assert "tas_mean_annual" in df_out.columns
        assert "kg_diag_aridity_index" in df_out.columns

    def test_cache_round_trip(self):
        """Second call should load PCA from cache and produce identical scores."""
        df, tas_cols, pr_cols = self._make_df_with_monthly()
        with tempfile.TemporaryDirectory() as tmp:
            df_out1, info1 = apply_block_pca_compression(df, tas_cols, pr_cols, tmp)
            df_out2, info2 = apply_block_pca_compression(df, tas_cols, pr_cols, tmp)

        pc_cols = info1["tas_pc_cols"] + info1["pr_pc_cols"]
        np.testing.assert_allclose(
            df_out1[pc_cols].values,
            df_out2[pc_cols].values,
            rtol=1e-5,
        )
        # Same number of components on both calls
        assert info1["n_tas_pcs"] == info2["n_tas_pcs"]
        assert info1["n_pr_pcs"] == info2["n_pr_pcs"]

    def test_force_recompute(self):
        """force_recompute=True should ignore cache and produce same result."""
        df, tas_cols, pr_cols = self._make_df_with_monthly()
        with tempfile.TemporaryDirectory() as tmp:
            df_out1, _ = apply_block_pca_compression(df, tas_cols, pr_cols, tmp)
            df_out2, _ = apply_block_pca_compression(
                df, tas_cols, pr_cols, tmp, force_recompute=True
            )
        pc_cols = [
            c
            for c in df_out1.columns
            if c.startswith("tas_month_PC") or c.startswith("pr_month_PC")
        ]
        np.testing.assert_allclose(
            df_out1[pc_cols].values,
            df_out2[pc_cols].values,
            rtol=1e-4,
        )
