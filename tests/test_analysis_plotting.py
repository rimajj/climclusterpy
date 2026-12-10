"""Unit tests for climclusterpy.analysis.plotting module."""

import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Use non-interactive backend for testing
import matplotlib.pyplot as plt

from climclusterpy.viz import create_aggregated_visualizations

# ============================================================================
# Test Fixtures & Helper Functions
# ============================================================================


def _create_synthetic_results(
    method_types=("ecoregions", "clusters"),
    cluster_numbers=(5, 10),
    features=("Height", "Age", "vegc"),
    n_samples=50,
    seed=42,
):
    """Create synthetic results dictionary for testing."""
    rng = np.random.RandomState(seed)
    results_dict = {}

    for method_type in method_types:
        for n_clust in cluster_numbers:
            rows = []
            for _ in range(n_samples):
                row = {}
                for feat in features:
                    # Add some variation based on method_type and cluster count
                    base_value = 0.1 + (0.05 if method_type == "ecoregions" else 0.08)
                    variation = 0.01 * (15 - n_clust) / 10  # Fewer clusters = higher divergence

                    row[f"{feat}_wasserstein"] = rng.uniform(
                        base_value - variation, base_value + variation
                    )
                    row[f"{feat}_ks_statistic"] = rng.uniform(0.05, 0.15)
                    row[f"{feat}_mae"] = rng.uniform(0.08, 0.18)

                rows.append(row)

            df = pd.DataFrame(rows)
            results_dict[(method_type, n_clust)] = df

    return results_dict


# ============================================================================
# Smoke Tests
# ============================================================================


def test_create_aggregated_visualizations_basic():
    """Test basic functionality of create_aggregated_visualizations."""
    results_dict = _create_synthetic_results()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)

        create_aggregated_visualizations(
            results_dict=results_dict,
            feature_columns=["Height", "Age", "vegc"],
            method_types=["ecoregions", "clusters"],
            cluster_numbers=[5, 10],
            output_dir=output_dir,
            metrics=["wasserstein", "ks_statistic", "mae"],
        )

        # Check that all expected files were created
        # Based on actual implementation, files are named:
        # {metric}_vs_clusters_boxplots.png
        # average_metrics_vs_clusters_percentiles.png
        for metric in ["wasserstein", "ks_statistic", "mae"]:
            boxplot_file = output_dir / f"{metric}_vs_clusters_boxplots.png"
            assert boxplot_file.exists()
            assert boxplot_file.stat().st_size > 0

        summary_file = output_dir / "average_metrics_vs_clusters_percentiles.png"
        assert summary_file.exists()
        assert summary_file.stat().st_size > 0


def test_create_aggregated_visualizations_single_metric():
    """Test with a single metric."""
    results_dict = _create_synthetic_results()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)

        create_aggregated_visualizations(
            results_dict=results_dict,
            feature_columns=["Height", "Age"],
            method_types=["ecoregions"],
            cluster_numbers=[5, 10],
            output_dir=output_dir,
            metrics=["wasserstein"],
        )

        # Should only create wasserstein plots
        assert (output_dir / "wasserstein_vs_clusters_boxplots.png").exists()
        assert (output_dir / "average_metrics_vs_clusters_percentiles.png").exists()


def test_create_aggregated_visualizations_empty_results():
    """Test behavior with empty results dictionary."""
    results_dict = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)

        # Should handle empty results gracefully
        create_aggregated_visualizations(
            results_dict=results_dict,
            feature_columns=["Height"],
            method_types=["ecoregions"],
            cluster_numbers=[5],
            output_dir=output_dir,
            metrics=["wasserstein"],
        )

        # No files should be created
        files = list(output_dir.glob("*.png"))
        assert len(files) == 0


def test_create_aggregated_visualizations_creates_directory():
    """Test that output directory is created if it doesn't exist."""
    results_dict = _create_synthetic_results(method_types=["ecoregions"], cluster_numbers=[5])

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "new_subdir"
        assert not output_dir.exists()

        create_aggregated_visualizations(
            results_dict=results_dict,
            feature_columns=["Height"],
            method_types=["ecoregions"],
            cluster_numbers=[5],
            output_dir=output_dir,
            metrics=["wasserstein"],
        )

        assert output_dir.exists()
        assert (output_dir / "wasserstein_vs_clusters_boxplots.png").exists()


def test_full_plotting_pipeline():
    """Integration test for complete plotting workflow."""
    # Create comprehensive synthetic results
    results_dict = _create_synthetic_results(
        method_types=["ecoregions", "clusters"],
        cluster_numbers=[5, 10, 15],
        features=["Height", "Age", "vegc", "LAI", "SLA"],
        n_samples=100,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)

        # Run full visualization suite
        create_aggregated_visualizations(
            results_dict=results_dict,
            feature_columns=["Height", "Age", "vegc", "LAI", "SLA"],
            method_types=["ecoregions", "clusters"],
            cluster_numbers=[5, 10, 15],
            output_dir=output_dir,
            metrics=["wasserstein", "ks_statistic", "mae"],
        )

        # Verify all expected outputs
        expected_files = [
            "wasserstein_vs_clusters_boxplots.png",
            "ks_statistic_vs_clusters_boxplots.png",
            "mae_vs_clusters_boxplots.png",
            "average_metrics_vs_clusters_percentiles.png",
        ]

        for filename in expected_files:
            filepath = output_dir / filename
            assert filepath.exists(), f"Missing expected file: {filename}"
            assert filepath.stat().st_size > 0, f"Empty file: {filename}"


def test_figure_cleanup():
    """Test that matplotlib figures are properly closed to avoid memory leaks."""
    results_dict = _create_synthetic_results()

    initial_figs = len(plt.get_fignums())

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)

        create_aggregated_visualizations(
            results_dict=results_dict,
            feature_columns=["Height", "Age"],
            method_types=["ecoregions"],
            cluster_numbers=[5, 10],
            output_dir=output_dir,
            metrics=["wasserstein"],
        )

    final_figs = len(plt.get_fignums())

    # Should not have left figures open
    assert final_figs == initial_figs
