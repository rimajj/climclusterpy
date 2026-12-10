"""
Unit tests for Köppen-Geiger climate classification module.

Tests cover:
1. Classification algorithm correctness for all major climate types
2. Integration with ecological features (monthly climatologies)
3. Edge cases and boundary conditions
4. Output format compatibility with LMNN pipeline
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from climclusterpy.supervision import (
    KG_LABELS,
    LABEL_TO_CODE,
    assign_cells_to_koppen_geiger,
    classify_koppen_from_features,
    get_koppen_geiger_label,
    perform_koppen_geiger_assignment,
)

# =============================================================================
# Test Data Generators
# =============================================================================


def create_test_features(
    n_cells: int = 1,
    latitudes: list = None,
    temp_profiles: list = None,
    precip_profiles: list = None,
) -> pd.DataFrame:
    """
    Create test features DataFrame with monthly climatologies.

    Args:
        n_cells: Number of cells to create
        latitudes: List of latitudes (default: [0.0] * n_cells)
        temp_profiles: List of 12-element arrays for monthly temps (°C)
        precip_profiles: List of 12-element arrays for monthly precip (mm/month)

    Returns:
        DataFrame with cell_id, latitude, longitude, tas_month_01..12, pr_month_01..12
    """
    if latitudes is None:
        latitudes = [0.0] * n_cells
    if temp_profiles is None:
        temp_profiles = [[25.0] * 12] * n_cells
    if precip_profiles is None:
        precip_profiles = [[100.0] * 12] * n_cells

    data = {
        "cell_id": list(range(n_cells)),
        "latitude": latitudes,
        "longitude": [0.0] * n_cells,
    }

    for m in range(1, 13):
        data[f"tas_month_{m:02d}"] = [temp_profiles[i][m - 1] for i in range(n_cells)]
        data[f"pr_month_{m:02d}"] = [precip_profiles[i][m - 1] for i in range(n_cells)]

    return pd.DataFrame(data)


def create_climate_profile(
    climate_type: str,
    latitude: float = None,
) -> tuple:
    """
    Create temperature and precipitation profiles for known climate types.

    Returns:
        (latitude, temp_profile, precip_profile)
    """
    profiles = {
        # Tropical climates (A)
        "Af": (0.0, [27.0] * 12, [200.0] * 12),  # Tropical rainforest
        "Am": (
            5.0,
            [27.0] * 12,
            [300, 250, 200, 150, 100, 50, 40, 50, 100, 150, 200, 250],
        ),  # Tropical monsoon
        "Aw": (
            10.0,
            [28.0] * 12,
            [200, 180, 150, 80, 30, 10, 5, 10, 30, 80, 150, 200],
        ),  # Tropical savanna
        # Arid climates (B)
        "BWh": (25.0, [30.0] * 12, [5.0] * 12),  # Hot desert
        "BWk": (40.0, [15.0] * 12, [5.0] * 12),  # Cold desert
        "BSh": (20.0, [28.0] * 12, [30.0] * 12),  # Hot steppe
        "BSk": (45.0, [12.0] * 12, [25.0] * 12),  # Cold steppe
        # Temperate climates (C) - coldest month > 0°C, warmest > 10°C
        "Cfa": (
            35.0,
            [5, 6, 10, 15, 20, 25, 28, 27, 23, 17, 11, 6],
            [80] * 12,
        ),  # Humid subtropical
        "Cfb": (50.0, [3, 4, 7, 10, 14, 17, 19, 18, 15, 11, 7, 4], [70] * 12),  # Oceanic
        "Cfc": (60.0, [1, 2, 4, 7, 10, 12, 14, 13, 10, 7, 4, 2], [60] * 12),  # Subpolar oceanic
        "Csa": (
            35.0,
            [8, 9, 12, 15, 20, 25, 28, 27, 23, 17, 12, 9],
            [80, 70, 60, 40, 20, 5, 2, 5, 20, 50, 70, 80],
        ),  # Hot-summer Mediterranean
        "Csb": (
            40.0,
            [5, 6, 8, 11, 14, 17, 20, 19, 16, 12, 8, 5],
            [100, 90, 70, 50, 30, 10, 5, 10, 30, 60, 90, 100],
        ),  # Warm-summer Mediterranean
        "Cwa": (
            25.0,
            [15, 16, 19, 22, 25, 27, 28, 28, 26, 23, 19, 16],
            [5, 10, 20, 50, 150, 250, 300, 280, 200, 100, 30, 10],
        ),  # Monsoon-influenced humid subtropical
        # Continental climates (D) - coldest month < 0°C (with threshold=0), warmest > 10°C
        "Dfa": (
            42.0,
            [-5, -3, 3, 10, 17, 22, 25, 24, 19, 12, 5, -2],
            [50] * 12,
        ),  # Hot-summer humid continental
        "Dfb": (
            55.0,
            [-10, -8, -2, 5, 12, 17, 20, 18, 13, 6, -1, -7],
            [40] * 12,
        ),  # Warm-summer humid continental
        "Dfc": (62.0, [-20, -18, -10, -2, 5, 12, 15, 13, 7, -1, -10, -17], [30] * 12),  # Subarctic
        "Dfd": (
            67.0,
            [-40, -38, -25, -10, 2, 12, 16, 13, 5, -8, -25, -38],
            [20] * 12,
        ),  # Extremely cold subarctic
        # Polar climates (E) - warmest month < 10°C
        "ET": (75.0, [-25, -23, -18, -10, -2, 4, 8, 6, 1, -8, -18, -23], [15] * 12),  # Tundra
        "EF": (
            85.0,
            [-35, -33, -30, -25, -18, -10, -5, -8, -15, -25, -32, -35],
            [10] * 12,
        ),  # Ice cap
    }

    if climate_type not in profiles:
        raise ValueError(f"Unknown climate type: {climate_type}")

    lat, temp, precip = profiles[climate_type]
    if latitude is not None:
        lat = latitude

    return lat, temp, precip


# =============================================================================
# Test: KG_LABELS and LABEL_TO_CODE mappings
# =============================================================================


class TestKGLabels:
    """Test the label constants."""

    def test_kg_labels_count(self):
        """Should have exactly 30 climate zones."""
        assert len(KG_LABELS) == 30

    def test_kg_labels_codes(self):
        """Codes should be 1-30."""
        assert set(KG_LABELS.keys()) == set(range(1, 31))

    def test_label_to_code_inverse(self):
        """LABEL_TO_CODE should be inverse of KG_LABELS."""
        for code, label in KG_LABELS.items():
            assert LABEL_TO_CODE[label] == code

    def test_all_major_types_present(self):
        """All major climate type prefixes should be represented."""
        labels = set(KG_LABELS.values())
        # Check A types
        assert any(l.startswith("A") for l in labels)
        # Check B types
        assert any(l.startswith("B") for l in labels)
        # Check C types
        assert any(l.startswith("C") for l in labels)
        # Check D types
        assert any(l.startswith("D") for l in labels)
        # Check E types
        assert any(l.startswith("E") for l in labels)


class TestGetKoppenGeigerLabel:
    """Test the label lookup function."""

    def test_valid_codes(self):
        """Should return correct labels for valid codes."""
        assert get_koppen_geiger_label(1) == "Af"
        assert get_koppen_geiger_label(4) == "BWh"
        assert get_koppen_geiger_label(12) == "Cfb"
        assert get_koppen_geiger_label(29) == "ET"
        assert get_koppen_geiger_label(30) == "EF"

    def test_invalid_code(self):
        """Should return 'Unknown' for invalid codes."""
        assert get_koppen_geiger_label(0) == "Unknown"
        assert get_koppen_geiger_label(31) == "Unknown"
        assert get_koppen_geiger_label(-1) == "Unknown"


# =============================================================================
# Test: Classification Algorithm
# =============================================================================


class TestClassifyKoppenFromFeatures:
    """Test the core classification function."""

    def test_missing_temp_columns(self):
        """Should raise ValueError if temperature columns missing."""
        df = pd.DataFrame(
            {
                "cell_id": [0],
                "latitude": [0.0],
                "longitude": [0.0],
                # Missing tas_month_* columns
            }
        )
        for m in range(1, 13):
            df[f"pr_month_{m:02d}"] = [100.0]

        with pytest.raises(ValueError, match="Missing temperature"):
            classify_koppen_from_features(df)

    def test_missing_precip_columns(self):
        """Should raise ValueError if precipitation columns missing."""
        df = pd.DataFrame(
            {
                "cell_id": [0],
                "latitude": [0.0],
                "longitude": [0.0],
            }
        )
        for m in range(1, 13):
            df[f"tas_month_{m:02d}"] = [25.0]
        # Missing pr_month_* columns

        with pytest.raises(ValueError, match="Missing precipitation"):
            classify_koppen_from_features(df)

    def test_missing_latitude(self):
        """Should raise ValueError if latitude column missing."""
        df = create_test_features(n_cells=1)
        del df["latitude"]

        with pytest.raises(ValueError, match="latitude"):
            classify_koppen_from_features(df)

    def test_output_shape(self):
        """Output should be 1D array with same length as input."""
        df = create_test_features(n_cells=5)
        result = classify_koppen_from_features(df)

        assert isinstance(result, np.ndarray)
        assert result.shape == (5,)
        assert result.dtype == np.int16

    def test_valid_output_codes(self):
        """All output codes should be valid (0-30)."""
        df = create_test_features(n_cells=10)
        result = classify_koppen_from_features(df)

        assert all(0 <= code <= 30 for code in result)


class TestTropicalClimates:
    """Test classification of tropical (A) climates."""

    def test_tropical_rainforest_af(self):
        """Af: Coldest month >= 18°C, driest month >= 60mm."""
        lat, temp, precip = create_climate_profile("Af")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["Af"]

    def test_tropical_monsoon_am(self):
        """Am: Coldest >= 18°C, driest < 60mm but >= 100 - P_ann/25."""
        lat, temp, precip = create_climate_profile("Am")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["Am"]

    def test_tropical_savanna_aw(self):
        """Aw: Coldest >= 18°C, driest < 60mm and < 100 - P_ann/25."""
        lat, temp, precip = create_climate_profile("Aw")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["Aw"]


class TestAridClimates:
    """Test classification of arid (B) climates."""

    def test_hot_desert_bwh(self):
        """BWh: P_ann < 0.5 * P_th, T_ann >= 18°C."""
        lat, temp, precip = create_climate_profile("BWh")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["BWh"]

    def test_cold_desert_bwk(self):
        """BWk: P_ann < 0.5 * P_th, T_ann < 18°C."""
        lat, temp, precip = create_climate_profile("BWk")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["BWk"]

    def test_hot_steppe_bsh(self):
        """BSh: 0.5 * P_th <= P_ann < P_th, T_ann >= 18°C."""
        lat, temp, precip = create_climate_profile("BSh")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["BSh"]


class TestTemperateClimates:
    """Test classification of temperate (C) climates."""

    def test_oceanic_cfb(self):
        """Cfb: Coldest > 0°C, warmest < 22°C, no dry season, >=4 months >10°C."""
        lat, temp, precip = create_climate_profile("Cfb")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["Cfb"]

    def test_humid_subtropical_cfa(self):
        """Cfa: Coldest > 0°C, warmest >= 22°C, no dry season."""
        lat, temp, precip = create_climate_profile("Cfa")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["Cfa"]

    def test_mediterranean_csa(self):
        """Csa: Coldest > 0°C, warmest >= 22°C, dry summer."""
        lat, temp, precip = create_climate_profile("Csa")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["Csa"]


class TestContinentalClimates:
    """Test classification of continental (D) climates."""

    def test_humid_continental_dfb(self):
        """Dfb: Coldest < 0°C, warmest < 22°C, >=4 months >10°C."""
        lat, temp, precip = create_climate_profile("Dfb")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["Dfb"]

    def test_subarctic_dfc(self):
        """Dfc: Coldest < 0°C, 1-3 months >10°C."""
        lat, temp, precip = create_climate_profile("Dfc")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["Dfc"]


class TestPolarClimates:
    """Test classification of polar (E) climates."""

    def test_tundra_et(self):
        """ET: Warmest month 0-10°C."""
        lat, temp, precip = create_climate_profile("ET")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["ET"]

    def test_ice_cap_ef(self):
        """EF: Warmest month < 0°C."""
        lat, temp, precip = create_climate_profile("EF")
        df = create_test_features(
            n_cells=1,
            latitudes=[lat],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        assert result[0] == LABEL_TO_CODE["EF"]


class TestColdThreshold:
    """Test the cold_threshold parameter for C/D boundary."""

    def test_threshold_zero_c_climate(self):
        """With threshold=0, coldest > 0°C should be C."""
        # Create climate with coldest month = 1°C
        temp = [1, 3, 7, 12, 17, 20, 22, 21, 17, 12, 6, 2]
        precip = [60] * 12

        df = create_test_features(
            n_cells=1,
            latitudes=[45.0],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df, cold_threshold=0.0)
        label = KG_LABELS.get(result[0], "")
        assert label.startswith("C"), f"Expected C climate, got {label}"

    def test_threshold_zero_d_climate(self):
        """With threshold=0, coldest < 0°C should be D."""
        # Create climate with coldest month = -1°C
        temp = [-1, 1, 5, 12, 17, 20, 22, 21, 17, 12, 5, 0]
        precip = [60] * 12

        df = create_test_features(
            n_cells=1,
            latitudes=[50.0],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df, cold_threshold=0.0)
        label = KG_LABELS.get(result[0], "")
        assert label.startswith("D"), f"Expected D climate, got {label}"

    def test_threshold_minus3_boundary(self):
        """With threshold=-3, coldest between -3 and 0 should be C."""
        # Create climate with coldest month = -2°C
        temp = [-2, 0, 4, 10, 15, 18, 20, 19, 15, 10, 4, 0]
        precip = [60] * 12

        df = create_test_features(
            n_cells=1,
            latitudes=[50.0],
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df, cold_threshold=-3.0)
        label = KG_LABELS.get(result[0], "")
        assert label.startswith("C"), f"Expected C climate with -3 threshold, got {label}"


class TestHemisphereHandling:
    """Test handling of Northern vs Southern hemisphere."""

    def test_northern_hemisphere_seasons(self):
        """Northern hemisphere should use Apr-Sep as warm half."""
        # Northern hemisphere mid-latitude with summer-dry pattern
        temp = [5, 6, 10, 14, 18, 22, 25, 24, 20, 15, 10, 6]  # Csa pattern
        precip = [100, 90, 70, 50, 30, 10, 5, 10, 30, 60, 90, 100]  # Dry in months 6-8

        df = create_test_features(
            n_cells=1,
            latitudes=[40.0],  # Northern hemisphere
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        label = KG_LABELS.get(result[0], "")
        # Should detect summer-dry pattern (Cs*)
        assert "s" in label.lower() or label.startswith("B"), f"Expected summer-dry, got {label}"

    def test_southern_hemisphere_seasons(self):
        """Southern hemisphere should use Oct-Mar as warm half."""
        # Southern hemisphere with summer in Dec-Feb
        temp = [25, 24, 22, 18, 14, 10, 8, 10, 14, 18, 22, 24]  # Hot Dec-Feb
        precip = [100, 90, 70, 50, 30, 10, 5, 10, 30, 60, 90, 100]  # Dry Jun-Aug

        df = create_test_features(
            n_cells=1,
            latitudes=[-35.0],  # Southern hemisphere
            temp_profiles=[temp],
            precip_profiles=[precip],
        )

        result = classify_koppen_from_features(df)
        # Warm and dry-winter seasons are swapped in the south: a temperate climate with a dry
        # austral winter (Jun-Aug) and a hot summer (Dec-Feb) is Cwa.
        assert result[0] == LABEL_TO_CODE["Cwa"]


# =============================================================================
# Test: assign_cells_to_koppen_geiger
# =============================================================================


class TestAssignCellsToKoppenGeiger:
    """Test the DataFrame output function."""

    def test_output_columns(self):
        """Output should have required columns."""
        df = create_test_features(n_cells=3)
        result = assign_cells_to_koppen_geiger(df)

        assert "cell_id" in result.columns
        assert "latitude" in result.columns
        assert "longitude" in result.columns
        assert "cluster_label" in result.columns

    def test_output_types(self):
        """Output columns should have correct types."""
        df = create_test_features(n_cells=3)
        result = assign_cells_to_koppen_geiger(df)

        assert result["cluster_label"].dtype in [np.int16, np.int32, np.int64, int]

    def test_excludes_unclassified(self):
        """Output should exclude cells with code 0 (unclassified)."""
        # Create DataFrame with NaN values that can't be classified
        df = create_test_features(n_cells=2)
        for m in range(1, 13):
            df.loc[0, f"tas_month_{m:02d}"] = np.nan  # this cell cannot be classified

        result = assign_cells_to_koppen_geiger(df)

        # Cell 0 is left out; cell 1 stays
        assert result["cell_id"].tolist() == [1]
        assert (result["cluster_label"] > 0).all()

    def test_preserves_cell_ids(self):
        """Cell IDs should be preserved from input."""
        df = create_test_features(n_cells=5)
        result = assign_cells_to_koppen_geiger(df)

        # All original cell_ids should be in result (assuming all valid)
        assert set(result["cell_id"]).issubset(set(df["cell_id"]))


# =============================================================================
# Test: perform_koppen_geiger_assignment
# =============================================================================


class TestPerformKoppenGeigerAssignment:
    """Test the full assignment pipeline with file output."""

    def test_creates_output_file(self):
        """Should create labels CSV file in output directory."""
        df = create_test_features(n_cells=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = perform_koppen_geiger_assignment(
                features_df=df,
                output_dir=tmpdir,
                aggregation="test",
            )

            assert "labels_csv" in result
            assert os.path.exists(result["labels_csv"])

    def test_output_file_readable(self):
        """Output CSV should be readable as DataFrame."""
        df = create_test_features(n_cells=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = perform_koppen_geiger_assignment(
                features_df=df,
                output_dir=tmpdir,
            )

            loaded = pd.read_csv(result["labels_csv"])
            assert "cell_id" in loaded.columns
            assert "cluster_label" in loaded.columns

    def test_returns_n_clusters(self):
        """Should return number of unique zones found."""
        # Create diverse climates
        profiles = ["Af", "BWh", "Cfb", "Dfb", "ET"]
        lats, temps, precips = [], [], []
        for p in profiles:
            lat, temp, precip = create_climate_profile(p)
            lats.append(lat)
            temps.append(temp)
            precips.append(precip)

        df = create_test_features(
            n_cells=5,
            latitudes=lats,
            temp_profiles=temps,
            precip_profiles=precips,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            result = perform_koppen_geiger_assignment(
                features_df=df,
                output_dir=tmpdir,
            )

            assert "n_clusters" in result
            assert result["n_clusters"] >= 1

    def test_returns_zone_counts(self):
        """Should return zone counts dictionary."""
        df = create_test_features(n_cells=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = perform_koppen_geiger_assignment(
                features_df=df,
                output_dir=tmpdir,
            )

            assert "zone_counts" in result
            assert isinstance(result["zone_counts"], dict)

    def test_returns_zone_labels(self):
        """Should return zone labels mapping."""
        df = create_test_features(n_cells=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = perform_koppen_geiger_assignment(
                features_df=df,
                output_dir=tmpdir,
            )

            assert "zone_labels" in result
            assert result["zone_labels"] == KG_LABELS


# =============================================================================
# Test: Integration with Ecological Features
# =============================================================================


class TestEcologicalFeaturesIntegration:
    """Test that KG classification works with summarize_climate_features output format."""

    def test_feature_column_names(self):
        """Should work with tas_month_XX and pr_month_XX naming convention."""
        df = create_test_features(n_cells=3)

        # Verify column names match expected format
        temp_cols = [f"tas_month_{m:02d}" for m in range(1, 13)]
        precip_cols = [f"pr_month_{m:02d}" for m in range(1, 13)]

        assert all(col in df.columns for col in temp_cols)
        assert all(col in df.columns for col in precip_cols)

        # Classification should work
        result = classify_koppen_from_features(df)
        assert len(result) == 3

    def test_with_extra_columns(self):
        """Should work even with extra feature columns present."""
        df = create_test_features(n_cells=3)

        # Add extra columns like summarize_climate_features would
        df["tas_mean_annual"] = 25.0
        df["tas_std"] = 2.0
        df["pr_mean_annual"] = 1200.0
        df["soil_code"] = 1
        df["soil_depth"] = 100.0

        # Should still work
        result = classify_koppen_from_features(df)
        assert len(result) == 3


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_cell(self):
        """Should work with single cell."""
        df = create_test_features(n_cells=1)
        result = classify_koppen_from_features(df)

        assert len(result) == 1
        assert result[0] > 0

    def test_large_dataset(self):
        """Should handle larger datasets efficiently."""
        n = 1000
        df = create_test_features(n_cells=n)
        result = classify_koppen_from_features(df)

        assert len(result) == n

    def test_nan_handling(self):
        """Should handle cells with some NaN values gracefully.

        The classify function uses np.nanmean/nansum/nanmax/nanmin which
        ignore NaN values, so a cell with a single NaN month can still be
        classified based on the remaining 11 months.
        """
        df = create_test_features(n_cells=3)
        df.loc[1, "tas_month_06"] = np.nan

        result = classify_koppen_from_features(df)

        # Cell 1 should still be classified (code > 0) since
        # nan-aware functions can still compute statistics from 11 months
        assert result[1] > 0

    def test_all_nan_produces_zero(self):
        """Should produce code 0 when annual mean cannot be computed."""
        df = create_test_features(n_cells=2)
        # Set all temperature months to NaN for cell 1
        for m in range(1, 13):
            df.loc[1, f"tas_month_{m:02d}"] = np.nan

        result = classify_koppen_from_features(df)

        # Cell 1 should be unclassified (code 0) due to NaN annual mean
        assert result[1] == 0
        # Cell 0 should still be classified
        assert result[0] > 0

    def test_extreme_temperatures(self):
        """Should handle extreme temperature values."""
        temp_extreme_hot = [45.0] * 12  # Very hot
        temp_extreme_cold = [-50.0] * 12  # Very cold

        df = create_test_features(
            n_cells=2,
            latitudes=[25.0, 80.0],
            temp_profiles=[temp_extreme_hot, temp_extreme_cold],
            precip_profiles=[[5.0] * 12, [10.0] * 12],
        )

        result = classify_koppen_from_features(df)

        # Should classify without error
        assert len(result) == 2
        assert result[0] == LABEL_TO_CODE["BWh"]
        assert result[1] == LABEL_TO_CODE["EF"]

    def test_zero_precipitation(self):
        """Should handle zero precipitation."""
        df = create_test_features(
            n_cells=1,
            latitudes=[25.0],
            temp_profiles=[[30.0] * 12],
            precip_profiles=[[0.0] * 12],
        )

        result = classify_koppen_from_features(df)

        # Should classify as desert (BW*)
        label = KG_LABELS.get(result[0], "")
        assert label.startswith("BW"), f"Expected desert, got {label}"

    def test_equator_latitude(self):
        """Should handle latitude = 0 (equator)."""
        df = create_test_features(
            n_cells=1,
            latitudes=[0.0],
            temp_profiles=[[27.0] * 12],
            precip_profiles=[[200.0] * 12],
        )

        result = classify_koppen_from_features(df)

        # Should classify as tropical
        label = KG_LABELS.get(result[0], "")
        assert label.startswith("A"), f"Expected tropical at equator, got {label}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
