from __future__ import annotations

"""
Plotting utilities for sampled feature comparison results.

Generates aggregated visualizations across multiple configurations showing:
- Per-feature boxplots for each metric (Wasserstein, KS, MAE)
- Summary plots with percentiles across all features
- Trend lines per aggregation type

Moved from ``climclusterpy.analysis.plotting`` — all public symbols remain
importable from both locations for backward compatibility.

All plotting now uses the **physical-unit layout engine** from
:func:`~climclusterpy.viz.style.create_figure` to produce deterministic,
overlap-free figures.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import (
    apply_style,
    create_figure,
    qualitative_colors,
    save_figure,
)

logger = logging.getLogger(__name__)

# Feature units for axis labels
FEATURE_UNITS = {
    "Height": "m",
    "Age": "years",
    "agb": "kg C/m²",
    "vegc": "gC/m²",
    "SLA": "m²/kg C",
    "Longevity": "years",
    "Wooddens": "gC/m³",
    "LAI": "m²/m²",
    "minwscal": "unitless",
    "D95max": "cm",
    "D95": "cm",
}

METRIC_DESCRIPTIONS = {
    "wasserstein": "Wasserstein Distance",
    "ks_statistic": "KS Statistic (unitless)",
    "mae": "Mean Absolute Error",
}

# Use CVD-safe qualitative palette instead of hand-picked colours
_AGG_PALETTE = qualitative_colors(3)
AGG_COLORS = {
    "ecoregions": _AGG_PALETTE[0],
    "clusters": _AGG_PALETTE[1],
}


def plot_feature_boxplots_by_metric(
    results_dict: dict[tuple, pd.DataFrame],
    feature_columns: Sequence[str],
    method_types: Sequence[str],
    cluster_numbers: Sequence[int],
    metric: str,
    output_path: Path,
) -> None:
    """Create boxplots for a single metric across all features.

    Args:
        results_dict: Dict mapping (method_type, n_clusters) -> results DataFrame
        feature_columns: List of feature names
        method_types: List of aggregation types (monthly, seasonal, yearly)
        cluster_numbers: List of cluster numbers
        metric: Metric name ('wasserstein', 'ks_statistic', 'mae')
        output_path: Path to save the plot
    """
    cfg = apply_style()
    n_features = len(feature_columns)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes_flat = create_figure(
        n_cols,
        n_rows,
        aspect="wide",
        config=cfg,
        panel_labels=False,
    )

    for i, feature in enumerate(feature_columns):
        ax = axes_flat[i]
        box_data = []
        box_colors = []
        box_labels = []
        color_handles = {}
        positions = []
        position_counter = 0

        for _idx, n_clusters in enumerate(cluster_numbers):
            for _agg_idx, method_type in enumerate(method_types):
                key = (method_type, n_clusters)
                color = AGG_COLORS.get(method_type, "gray")
                if key in results_dict:
                    col_name = f"{feature}_{metric}"
                    if col_name in results_dict[key].columns:
                        values = results_dict[key][col_name].dropna()
                        if len(values) > 0:
                            box_data.append(values)
                            box_colors.append(color)
                            box_labels.append(f"{n_clusters}-{method_type}")
                            positions.append(position_counter)
                            if color not in color_handles:
                                color_handles[color] = method_type
                            position_counter += 1

        if box_data:
            bp = ax.boxplot(
                box_data,
                positions=positions,
                widths=0.6,
                patch_artist=True,
                medianprops=dict(linewidth=1.5, color="black"),
            )
            for patch, color in zip(bp["boxes"], box_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            xtick_positions = []
            xtick_labels = []
            for _idx, n_clusters in enumerate(cluster_numbers):
                group_positions = [
                    p for p, lbl in zip(positions, box_labels) if lbl.startswith(f"{n_clusters}-")
                ]
                if group_positions:
                    center = np.mean(group_positions)
                    xtick_positions.append(center)
                    xtick_labels.append(str(n_clusters))
            ax.set_xticks(xtick_positions)
            ax.set_xticklabels(xtick_labels, rotation=0)
            ax.set_xlabel("Number of Clusters")

            if metric in ["ks_statistic"]:
                ylabel = METRIC_DESCRIPTIONS[metric]
            else:
                feature_unit = FEATURE_UNITS.get(feature, "units")
                ylabel = f"{METRIC_DESCRIPTIONS[metric]} ({feature_unit})"
            ax.set_ylabel(ylabel)

            ax.set_title(f"{feature}: {METRIC_DESCRIPTIONS[metric]}")
            ax.grid(True, alpha=0.3, axis="y")

            if positions:
                ax.set_xlim(min(positions) - 1, max(positions) + 1)

            legend_handles = [
                plt.Line2D([0], [0], color=color, lw=8, label=method_type)
                for color, method_type in color_handles.items()
            ]
            if legend_handles:
                ax.legend(
                    handles=legend_handles,
                    title="Aggregation Type",
                    loc="upper right",
                    frameon=True,
                    edgecolor="#CCCCCC",
                )

    # Hide unused axes
    for j in range(n_features, len(axes_flat)):
        axes_flat[j].set_visible(False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(output_path, cfg)
    plt.close()


def plot_general_comparison(
    results_dict_within_cell: dict[tuple, pd.DataFrame],
    results_dict_within_cluster: dict[tuple, pd.DataFrame],
    results_dict_cell_vs_cluster: dict[tuple, pd.DataFrame],
    feature_columns: Sequence[str],
    method_types: Sequence[str],
    cluster_numbers: Sequence[int],
    metric: str,
    output_path: Path,
) -> None:
    """Plot combined comparison: for each cluster number, show within_cell, within_cluster, and cell_vs_cluster boxplots for all aggtypes.

    For each cluster number, boxplots are grouped by comparison type, then by aggtype within each comparison type.
    Different aggtypes get different shades of the comparison type's base color.
    """
    cfg = apply_style()
    n_features = len(feature_columns)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes_flat = create_figure(
        n_cols,
        n_rows,
        aspect="wide",
        config=cfg,
        panel_labels=False,
    )

    # CVD-safe qualitative palette for comparison types
    _comp_palette = qualitative_colors(3)

    # Convert hex to RGB lists for shade generation
    def _hex_to_rgb(h):
        h = h.lstrip("#")
        return [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]

    COMP_BASE_COLORS = {
        "within_cell": _hex_to_rgb(_comp_palette[0]),
        "within_cluster": _hex_to_rgb(_comp_palette[1]),
        "cell_vs_cluster": _hex_to_rgb(_comp_palette[2]),
    }

    def get_color_shade(base_color, n_shades, shade_idx):
        factor = 0.7 + (shade_idx * 0.6 / max(1, n_shades - 1))
        return [min(1.0, c * factor) for c in base_color]

    for i, feature in enumerate(feature_columns):
        ax = axes_flat[i]
        box_data = []
        box_colors = []
        box_labels = []
        positions = []
        position_counter = 0

        for n_clusters in cluster_numbers:
            for agg_idx, method_type in enumerate(method_types):
                key = (method_type, n_clusters)
                col_name = f"{feature}_{metric}"

                if (
                    key in results_dict_within_cell
                    and col_name in results_dict_within_cell[key].columns
                ):
                    values = results_dict_within_cell[key][col_name].dropna()
                    if len(values) > 0:
                        box_data.append(values)
                        box_colors.append(
                            get_color_shade(
                                COMP_BASE_COLORS["within_cell"], len(method_types), agg_idx
                            )
                        )
                        box_labels.append(f"{n_clusters}-WC-{method_type}")
                        positions.append(position_counter)
                        position_counter += 1

            position_counter += 0.5

            for agg_idx, method_type in enumerate(method_types):
                key = (method_type, n_clusters)
                col_name = f"{feature}_{metric}"

                if (
                    key in results_dict_within_cluster
                    and col_name in results_dict_within_cluster[key].columns
                ):
                    values = results_dict_within_cluster[key][col_name].dropna()
                    if len(values) > 0:
                        box_data.append(values)
                        box_colors.append(
                            get_color_shade(
                                COMP_BASE_COLORS["within_cluster"], len(method_types), agg_idx
                            )
                        )
                        box_labels.append(f"{n_clusters}-WCL-{method_type}")
                        positions.append(position_counter)
                        position_counter += 1

            position_counter += 0.5

            for agg_idx, method_type in enumerate(method_types):
                key = (method_type, n_clusters)
                col_name = f"{feature}_{metric}"

                if (
                    key in results_dict_cell_vs_cluster
                    and col_name in results_dict_cell_vs_cluster[key].columns
                ):
                    values = results_dict_cell_vs_cluster[key][col_name].dropna()
                    if len(values) > 0:
                        box_data.append(values)
                        box_colors.append(
                            get_color_shade(
                                COMP_BASE_COLORS["cell_vs_cluster"], len(method_types), agg_idx
                            )
                        )
                        box_labels.append(f"{n_clusters}-CVC-{method_type}")
                        positions.append(position_counter)
                        position_counter += 1

            if n_clusters != cluster_numbers[-1]:
                position_counter += 2

        if box_data:
            bp = ax.boxplot(
                box_data,
                positions=positions,
                widths=0.6,
                patch_artist=True,
                medianprops=dict(linewidth=1.5, color="black"),
            )
            for patch, color in zip(bp["boxes"], box_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            xtick_positions = []
            xtick_labels_list = []
            for n_clusters in cluster_numbers:
                group_positions = [
                    p for p, lbl in zip(positions, box_labels) if lbl.startswith(f"{n_clusters}-")
                ]
                if group_positions:
                    center = np.mean(group_positions)
                    xtick_positions.append(center)
                    xtick_labels_list.append(str(n_clusters))
            ax.set_xticks(xtick_positions)
            ax.set_xticklabels(xtick_labels_list, rotation=0)
            ax.set_xlabel("Number of Clusters")

            if metric in ["ks_statistic"]:
                ylabel = METRIC_DESCRIPTIONS[metric]
            else:
                feature_unit = FEATURE_UNITS.get(feature, "units")
                ylabel = f"{METRIC_DESCRIPTIONS[metric]} ({feature_unit})"
            ax.set_ylabel(ylabel)

            ax.set_title(f"{feature}: Combined Comparison")
            ax.grid(True, alpha=0.3, axis="y")

            if positions:
                ax.set_xlim(min(positions) - 1, max(positions) + 2)

            legend_handles = [
                plt.Line2D(
                    [0], [0], color=COMP_BASE_COLORS["within_cell"], lw=8, label="Within-cell"
                ),
                plt.Line2D(
                    [0], [0], color=COMP_BASE_COLORS["within_cluster"], lw=8, label="Within-cluster"
                ),
                plt.Line2D(
                    [0],
                    [0],
                    color=COMP_BASE_COLORS["cell_vs_cluster"],
                    lw=8,
                    label="Cell vs Cluster",
                ),
            ]
            for agg_idx, method_type in enumerate(method_types):
                shade_color = get_color_shade([0.5, 0.5, 0.5], len(method_types), agg_idx)
                legend_handles.append(
                    plt.Line2D([0], [0], color=shade_color, lw=6, label=f"{method_type} (shade)")
                )
            ax.legend(
                handles=legend_handles,
                title="Comparison Type / Aggregation",
                loc="upper right",
                frameon=True,
                edgecolor="#CCCCCC",
            )

    # Hide unused axes
    for j in range(n_features, len(axes_flat)):
        axes_flat[j].set_visible(False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(output_path, cfg)
    plt.close()


def plot_summary_metrics(
    results_dict: dict[tuple, pd.DataFrame],
    feature_columns: Sequence[str],
    method_types: Sequence[str],
    cluster_numbers: Sequence[int],
    metrics: Sequence[str],
    output_path: Path,
) -> None:
    """Create summary plots with percentiles across all features."""
    cfg = apply_style()

    fig, axes_flat = create_figure(
        len(metrics),
        1,
        aspect="wide",
        config=cfg,
        panel_labels=False,
    )

    for j, metric in enumerate(metrics):
        ax = axes_flat[j]

        for method_type in method_types:
            cluster_numbers_plot = []
            metric_medians = []
            metric_q25 = []
            metric_q75 = []
            metric_mins = []
            metric_maxs = []

            for n_clusters in cluster_numbers:
                key = (method_type, n_clusters)
                if key in results_dict:
                    feature_metrics = []
                    for feature in feature_columns:
                        col_name = f"{feature}_{metric}"
                        if col_name in results_dict[key].columns:
                            values = results_dict[key][col_name].dropna()
                            if len(values) > 0:
                                if metric in ["wasserstein", "mae"]:
                                    cell_std_col = f"{feature}_cell_std"
                                    cluster_std_col = f"{feature}_cluster_std"
                                    cell_std = (
                                        results_dict[key][cell_std_col].mean()
                                        if cell_std_col in results_dict[key].columns
                                        else 1.0
                                    )
                                    cluster_std = (
                                        results_dict[key][cluster_std_col].mean()
                                        if cluster_std_col in results_dict[key].columns
                                        else 1.0
                                    )
                                    norm_factor = (
                                        np.mean([cell_std, cluster_std])
                                        if (cell_std > 0 and cluster_std > 0)
                                        else 1.0
                                    )
                                    norm_values = (
                                        values / norm_factor if norm_factor > 0 else values
                                    )
                                    feature_metrics.append(norm_values.mean())
                                else:
                                    feature_metrics.append(values.mean())

                    if feature_metrics:
                        cluster_numbers_plot.append(n_clusters)
                        metric_medians.append(np.median(feature_metrics))
                        metric_q25.append(np.percentile(feature_metrics, 25))
                        metric_q75.append(np.percentile(feature_metrics, 75))
                        metric_mins.append(np.min(feature_metrics))
                        metric_maxs.append(np.max(feature_metrics))

            if cluster_numbers_plot:
                color = AGG_COLORS.get(method_type, "gray")
                ax.plot(
                    cluster_numbers_plot, metric_medians, color=color, marker="o", label=method_type
                )
                ax.fill_between(
                    cluster_numbers_plot, metric_q25, metric_q75, color=color, alpha=0.3
                )

                for i, n_clust in enumerate(cluster_numbers_plot):
                    ax.plot(
                        [n_clust, n_clust],
                        [metric_mins[i], metric_maxs[i]],
                        color=color,
                        alpha=0.5,
                        linewidth=1,
                    )

        ax.set_xlabel("Number of Clusters")

        if metric in ["ks_statistic"]:
            ylabel = METRIC_DESCRIPTIONS[metric]
        elif metric in ["wasserstein", "mae"]:
            ylabel = f"Average Normalized {METRIC_DESCRIPTIONS[metric]}"
        else:
            ylabel = f"Average {METRIC_DESCRIPTIONS[metric]}"
        ax.set_ylabel(ylabel)

        ax.set_title(
            f"Average {METRIC_DESCRIPTIONS[metric]} Across All Features\n(Median ± IQR with Min/Max)"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True, edgecolor="#CCCCCC")

        if metric in ["mae", "wasserstein", "ks_statistic"]:
            ax.set_ylim(bottom=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(output_path, cfg)
    plt.close()


def create_aggregated_visualizations(
    results_dict: dict[tuple, pd.DataFrame],
    feature_columns: Sequence[str],
    method_types: Sequence[str],
    cluster_numbers: Sequence[int],
    output_dir: Path,
    metrics: Sequence[str] | None = None,
    results_dict_within_cell: dict[tuple, pd.DataFrame] | None = None,
    results_dict_within_cluster: dict[tuple, pd.DataFrame] | None = None,
    results_dict_cell_vs_cluster: dict[tuple, pd.DataFrame] | None = None,
    general_comparison_only: bool = False,
) -> None:
    """Create all aggregated visualizations.

    Args:
        results_dict: Dict mapping (method_type, n_clusters) -> results DataFrame
        feature_columns: List of feature names
        method_types: List of aggregation types
        cluster_numbers: List of cluster numbers
        output_dir: Directory to save plots
        metrics: List of metrics to plot (default: wasserstein, ks_statistic, mae)
        results_dict_within_cell: Optional separate dict for within-cell comparison
        results_dict_within_cluster: Optional separate dict for within-cluster comparison
        results_dict_cell_vs_cluster: Optional separate dict for cell-vs-cluster comparison
        general_comparison_only: If True, only create general comparison plots (no boxplots or summary)
    """
    if metrics is None:
        metrics = ["wasserstein", "ks_statistic", "mae"]

    logger.debug(f"Creating aggregated visualizations in {output_dir}...")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results_dict:
        logger.debug("No results to plot")
        return

    if (
        results_dict_within_cell is not None
        and results_dict_within_cluster is not None
        and results_dict_cell_vs_cluster is not None
    ):
        for metric in metrics:
            output_path = output_dir / f"{metric}_general_comparison.png"
            plot_general_comparison(
                results_dict_within_cell,
                results_dict_within_cluster,
                results_dict_cell_vs_cluster,
                feature_columns,
                method_types,
                cluster_numbers,
                metric,
                output_path,
            )
            logger.debug(f"  -> Saved {metric} general comparison to {output_path}")

    if general_comparison_only:
        logger.debug(f"Aggregated visualizations (general comparison only) saved to {output_dir}")
        return

    for metric in metrics:
        output_path = output_dir / f"{metric}_vs_clusters_boxplots.png"
        plot_feature_boxplots_by_metric(
            results_dict, feature_columns, method_types, cluster_numbers, metric, output_path
        )
        logger.debug(f"  -> Saved {metric} boxplots to {output_path}")

    summary_path = output_dir / "average_metrics_vs_clusters_percentiles.png"
    plot_summary_metrics(
        results_dict, feature_columns, method_types, cluster_numbers, metrics, summary_path
    )
    logger.debug(f"  -> Saved summary plot to {summary_path}")

    logger.debug(f"Aggregated visualizations saved to {output_dir}")
