"""
Non-map plotting helpers for climclusterpy.

Provides styled wrappers for the most common statistical / comparison
chart types used in the paper:

* **boxplot_grid** — side-by-side grouped boxplots (per feature × metric).
* **metric_trend** — line-with-envelope summaries (median ± IQR).
* **bar_chart** — horizontal or vertical bars for categorical comparisons.
* **scatter_correlation** — 1-to-1 scatter with regression line and r².
* **histogram** — single or multi-distribution histograms.
* **eigenvalue_spectrum** — ranked eigenvalue / entropy bar chart.

All functions use the **physical-unit layout engine** from
:func:`~climclusterpy.viz.style.create_figure` so that every figure has
deterministic, overlap-free positioning.  A ``figsize`` fallback is kept
for backward compatibility.

Typical usage::

    from climclusterpy.viz.plots import boxplot_grid, metric_trend
    from climclusterpy.viz.style import apply_style

    cfg = apply_style()
    fig = boxplot_grid(data_dict, features, groups, metric="wasserstein", config=cfg)
    fig = metric_trend(x, medians, q25, q75, labels=["monthly", "yearly"], config=cfg)
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .style import (
    StyleConfig,
    apply_style,
    create_figure,
    legend_below,
    qualitative_colors,
    save_figure,
)

# ═══════════════════════════════════════════════════════════════════════
#  Boxplot grid — per-feature boxplots for a single metric
# ═══════════════════════════════════════════════════════════════════════


def boxplot_grid(
    data: dict[str, Sequence[float]],
    *,
    ylabel: str = "",
    title: str = "",
    colors: Sequence[str] | None = None,
    ncols: int = 3,
    config: StyleConfig | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Create a grid of boxplots, one per key in *data*.

    Parameters
    ----------
    data : dict[str, array-like]
        Keys are group labels, values are 1-D arrays of observations.
    ylabel : str
        Y-axis label (include units in exponential notation per BG).
    title : str
        Figure-level title (use sparingly for journal figures).
    colors : list[str] or None
        Box-fill colours.  Default: Tol-bright palette.
    ncols : int
        Columns in the subplot grid.
    config : StyleConfig or None
    figsize : tuple or None
        If given, falls back to ``plt.subplots`` (legacy).
    save_path : str or None

    Returns
    -------
    Figure
    """
    cfg = config or apply_style()

    labels = list(data.keys())
    n = len(labels)
    if colors is None:
        colors = qualitative_colors(min(n, 7))
        if n > len(colors):
            colors = colors * ((n // len(colors)) + 1)

    nrows = max(1, (n + ncols - 1) // ncols)

    if figsize is not None:
        # Legacy path
        fig, axes_arr = plt.subplots(nrows, ncols, figsize=figsize)
        if nrows == 1 and ncols == 1:
            axes_flat = [axes_arr]
        elif nrows == 1 or ncols == 1:
            axes_flat = list(axes_arr)
        else:
            axes_flat = list(axes_arr.flat)
    else:
        fig, axes_flat = create_figure(
            ncols,
            nrows,
            aspect="wide",
            config=cfg,
            panel_labels=False,
        )

    for i, (label, vals) in enumerate(data.items()):
        ax = axes_flat[i]
        vals_arr = np.asarray(vals)
        vals_arr = vals_arr[np.isfinite(vals_arr)]

        bp = ax.boxplot(
            [vals_arr],
            widths=0.5,
            patch_artist=True,
            medianprops=dict(linewidth=1.5, color="black"),
            flierprops=dict(marker=".", markersize=cfg.marker_size * 0.3, alpha=0.5),
        )
        bp["boxes"][0].set_facecolor(colors[i % len(colors)])
        bp["boxes"][0].set_alpha(0.75)

        ax.set_xticklabels([])
        ax.set_title(label, pad=3)
        if i % ncols == 0:
            ax.set_ylabel(ylabel)

    # Hide unused axes
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    if title:
        fig.suptitle(title, y=1.01)

    if save_path:
        save_figure(save_path, cfg)

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  Grouped boxplot — multiple groups per position (feature × agg type)
# ═══════════════════════════════════════════════════════════════════════


def grouped_boxplot(
    data: dict[str, dict[str, Sequence[float]]],
    *,
    ylabel: str = "",
    title: str = "",
    group_colors: Sequence[str] | None = None,
    config: StyleConfig | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Side-by-side grouped boxplots.

    Parameters
    ----------
    data : dict[str, dict[str, array-like]]
        Outer keys = position labels (e.g. feature names).
        Inner keys = group labels (e.g. aggregation types).
        Values = 1-D arrays.
    ylabel, title, group_colors, config, figsize, save_path : see above.

    Returns
    -------
    Figure
    """
    cfg = config or apply_style()

    positions = list(data.keys())
    groups = list(next(iter(data.values())).keys())
    n_groups = len(groups)

    if group_colors is None:
        group_colors = qualitative_colors(min(n_groups, 7))

    if figsize is not None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig, [ax] = create_figure(
            1,
            1,
            aspect="wide",
            config=cfg,
            panel_labels=False,
        )

    width = 0.7 / n_groups
    x_base = np.arange(len(positions))

    for g_idx, group in enumerate(groups):
        x = x_base + (g_idx - (n_groups - 1) / 2) * width
        vals_list = [np.asarray(data[pos].get(group, [])) for pos in positions]
        vals_list = [v[np.isfinite(v)] if len(v) > 0 else v for v in vals_list]

        bp = ax.boxplot(
            vals_list,
            positions=x,
            widths=width * 0.85,
            patch_artist=True,
            medianprops=dict(linewidth=1.5, color="black"),
            flierprops=dict(marker=".", markersize=cfg.marker_size * 0.3, alpha=0.5),
            manage_ticks=False,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(group_colors[g_idx % len(group_colors)])
            patch.set_alpha(0.75)

    ax.set_xticks(x_base)
    ax.set_xticklabels(positions, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=4)

    # Legend
    handles = [
        mpatches.Patch(facecolor=group_colors[i % len(group_colors)], alpha=0.75, label=g)
        for i, g in enumerate(groups)
    ]
    legend_below(ax, ncol=min(n_groups, 4), handles=handles, config=cfg)

    if save_path:
        save_figure(save_path, cfg)

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  Metric trend — line + envelope (median ± IQR)
# ═══════════════════════════════════════════════════════════════════════


def metric_trend(
    x: Sequence,
    series: dict[str, tuple],
    *,
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    colors: Sequence[str] | None = None,
    markers: Sequence[str] | None = None,
    config: StyleConfig | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Line plot with shaded IQR envelope, one line per series.

    Parameters
    ----------
    x : array-like
        Common x-axis values (e.g. cluster numbers).
    series : dict[str, (median, q25, q75)]
        Each value is a 3-tuple of equal-length arrays:
        median, 25th percentile, 75th percentile.
    xlabel, ylabel, title : str
    colors : list[str] or None
        Line colours.  Default: Tol-bright palette.
    markers : list[str] or None
        Marker styles.  Default: ``["o", "s", "D", "^", "v", "P", "X"]``.
    config, figsize, save_path : see above.

    Returns
    -------
    Figure
    """
    cfg = config or apply_style()

    n = len(series)
    if colors is None:
        colors = qualitative_colors(min(n, 7))
    if markers is None:
        markers = ["o", "s", "D", "^", "v", "P", "X"]

    if figsize is not None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig, [ax] = create_figure(
            1,
            1,
            aspect="wide",
            config=cfg,
            panel_labels=False,
        )

    for i, (label, (med, q25, q75)) in enumerate(series.items()):
        c = colors[i % len(colors)]
        m = markers[i % len(markers)]
        ax.plot(x, med, color=c, marker=m, markersize=cfg.marker_size, label=label, linewidth=1.0)
        ax.fill_between(x, q25, q75, color=c, alpha=0.2)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=4)

    ax.legend(frameon=True, edgecolor="#CCCCCC")

    if save_path:
        save_figure(save_path, cfg)

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  Bar chart — horizontal or vertical
# ═══════════════════════════════════════════════════════════════════════


def bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    errors: Sequence[float] | None = None,
    horizontal: bool = False,
    ylabel: str = "",
    xlabel: str = "",
    title: str = "",
    color: str | Sequence[str] | None = None,
    config: StyleConfig | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Simple bar chart with optional error bars.

    Parameters
    ----------
    labels : list[str]
        Category labels.
    values : array-like
        Bar heights.
    errors : array-like or None
        Error-bar half-widths.
    horizontal : bool
        If *True*, draw horizontal bars.
    color : str or list[str] or None
        Bar colour(s).  Default: first Tol-bright colour.
    config, figsize, save_path : see above.

    Returns
    -------
    Figure
    """
    cfg = config or apply_style()

    if color is None:
        color = qualitative_colors(1)[0]

    if figsize is not None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        aspect_val = "wide"
        if horizontal:
            # For horizontal bars, use a taller aspect
            aspect_val = max(0.5, 0.35 * len(labels) / cfg.col_width)
        fig, [ax] = create_figure(
            1,
            1,
            aspect=aspect_val,
            config=cfg,
            panel_labels=False,
        )

    x = np.arange(len(labels))

    bar_fn = ax.barh if horizontal else ax.bar
    err_key = "xerr" if horizontal else "yerr"
    kw = dict(color=color, edgecolor="none", alpha=0.85)
    if errors is not None:
        kw[err_key] = errors
        kw["capsize"] = 2

    bar_fn(x, values, **kw)

    if horizontal:
        ax.set_yticks(x)
        ax.set_yticklabels(labels)
        ax.set_xlabel(xlabel or ylabel)
        ax.invert_yaxis()
    else:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel(ylabel)
        if xlabel:
            ax.set_xlabel(xlabel)

    if title:
        ax.set_title(title, pad=4)

    if save_path:
        save_figure(save_path, cfg)

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  Scatter / correlation plot
# ═══════════════════════════════════════════════════════════════════════


def scatter_correlation(
    x,
    y,
    *,
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    identity_line: bool = True,
    regression_line: bool = True,
    annotate_r2: bool = True,
    color: str | None = None,
    config: StyleConfig | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """1-to-1 scatter plot with optional regression line and r².

    Parameters
    ----------
    x, y : array-like
    identity_line : bool
        Draw 1:1 reference line.
    regression_line : bool
        Overlay OLS regression.
    annotate_r2 : bool
        Print R² in top-left.
    color : str or None
    config, figsize, save_path : see above.

    Returns
    -------
    Figure
    """
    cfg = config or apply_style()

    if color is None:
        color = qualitative_colors(1)[0]

    if figsize is not None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig, [ax] = create_figure(
            1,
            1,
            aspect="square",
            config=cfg,
            panel_labels=False,
        )

    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]

    ax.scatter(
        xa, ya, s=cfg.marker_size, color=color, alpha=0.5, edgecolors="none", rasterized=True
    )

    lo = min(xa.min(), ya.min())
    hi = max(xa.max(), ya.max())

    if identity_line:
        ax.plot([lo, hi], [lo, hi], ls="--", lw=0.6, color="#555555", label="1:1 line")

    if regression_line and len(xa) > 2:
        coeffs = np.polyfit(xa, ya, 1)
        xfit = np.linspace(lo, hi, 100)
        ax.plot(
            xfit,
            np.polyval(coeffs, xfit),
            lw=1.0,
            color=color,
            label=f"OLS (slope={coeffs[0]:.3f})",
        )

    if annotate_r2 and len(xa) > 2:
        ss_res = np.sum((ya - np.polyval(np.polyfit(xa, ya, 1), xa)) ** 2)
        ss_tot = np.sum((ya - ya.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        ax.text(
            0.05,
            0.95,
            f"R² = {r2:.4f}",
            transform=ax.transAxes,
            fontsize=cfg.base_font,
            va="top",
            ha="left",
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=4)

    if identity_line or regression_line:
        ax.legend(frameon=True, edgecolor="#CCCCCC")

    if save_path:
        save_figure(save_path, cfg)

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  Histogram
# ═══════════════════════════════════════════════════════════════════════


def histogram(
    data: Sequence | dict[str, Sequence],
    *,
    bins: int | str = "auto",
    xlabel: str = "",
    ylabel: str = "Count",
    title: str = "",
    colors: Sequence[str] | None = None,
    alpha: float = 0.7,
    density: bool = False,
    config: StyleConfig | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Single or overlaid histograms.

    Parameters
    ----------
    data : array-like or dict[str, array-like]
        If a dict, each key is plotted as a separate distribution.
    bins : int or str
    xlabel, ylabel, title : str
    colors : list[str] or None
    alpha : float
    density : bool
        Normalize to probability density.
    config, figsize, save_path : see above.

    Returns
    -------
    Figure
    """
    cfg = config or apply_style()

    if figsize is not None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig, [ax] = create_figure(
            1,
            1,
            aspect="wide",
            config=cfg,
            panel_labels=False,
        )

    if isinstance(data, dict):
        n = len(data)
        if colors is None:
            colors = qualitative_colors(min(n, 7))
        for i, (label, vals) in enumerate(data.items()):
            arr = np.asarray(vals, dtype=float)
            arr = arr[np.isfinite(arr)]
            ax.hist(
                arr,
                bins=bins,
                color=colors[i % len(colors)],
                alpha=alpha,
                label=label,
                density=density,
                edgecolor="white",
                linewidth=0.3,
            )
        ax.legend(frameon=True, edgecolor="#CCCCCC")
    else:
        arr = np.asarray(data, dtype=float)
        arr = arr[np.isfinite(arr)]
        c = colors[0] if colors else qualitative_colors(1)[0]
        ax.hist(
            arr, bins=bins, color=c, alpha=alpha, density=density, edgecolor="white", linewidth=0.3
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=4)

    if save_path:
        save_figure(save_path, cfg)

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  Eigenvalue / entropy spectrum bar chart
# ═══════════════════════════════════════════════════════════════════════


def eigenvalue_spectrum(
    eigenvalues: Sequence[float],
    *,
    n_top: int | None = None,
    labels: Sequence[str] | None = None,
    highlight_cumulative: bool = True,
    xlabel: str = "Component",
    ylabel_bars: str = "Eigenvalue",
    ylabel_cum: str = "Cumulative fraction",
    title: str = "",
    bar_color: str | None = None,
    cum_color: str | None = None,
    config: StyleConfig | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Ranked eigenvalue bars with optional cumulative fraction overlay.

    Useful for Mahalanobis feature-weight analysis (LMNN), PCA
    scree plots, etc.

    Parameters
    ----------
    eigenvalues : array-like
        Eigenvalues (will be sorted descending internally).
    n_top : int or None
        Show only the *n_top* largest eigenvalues.
    labels : list[str] or None
        Bar labels.  If *None*, numbered 1…N.
    highlight_cumulative : bool
        Overlay cumulative fraction on secondary y-axis.
    bar_color, cum_color : str or None
        Override colours.
    config, figsize, save_path : see above.

    Returns
    -------
    Figure
    """
    cfg = config or apply_style()

    evals = np.asarray(eigenvalues, dtype=float)
    order = np.argsort(evals)[::-1]
    evals = evals[order]

    if n_top is not None:
        evals = evals[:n_top]
        if labels is not None:
            labels = [labels[i] for i in order[:n_top]]
        else:
            labels = [str(i + 1) for i in range(n_top)]
    else:
        if labels is not None:
            labels = [labels[i] for i in order]
        else:
            labels = [str(i + 1) for i in range(len(evals))]

    if bar_color is None:
        bar_color = qualitative_colors(2)[0]
    if cum_color is None:
        cum_color = qualitative_colors(2)[1]

    if figsize is not None:
        fig, ax1 = plt.subplots(figsize=figsize)
    else:
        # Reserve extra right margin if cumulative overlay is used
        mr = 0.55 if highlight_cumulative else None
        fig, [ax1] = create_figure(
            1,
            1,
            aspect="wide",
            config=cfg,
            panel_labels=False,
            margin_right=mr,
        )

    x = np.arange(len(evals))
    ax1.bar(x, evals, color=bar_color, alpha=0.85, edgecolor="none")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel_bars, color=bar_color)
    ax1.tick_params(axis="y", labelcolor=bar_color)

    if highlight_cumulative and evals.sum() > 0:
        ax2 = ax1.twinx()
        cum = np.cumsum(evals) / evals.sum()
        ax2.plot(
            x, cum, color=cum_color, marker="o", markersize=cfg.marker_size * 0.8, linewidth=1.0
        )
        ax2.set_ylabel(ylabel_cum, color=cum_color)
        ax2.tick_params(axis="y", labelcolor=cum_color)
        ax2.set_ylim(0, 1.05)
        # Restore right spine for twin axis
        ax2.spines["right"].set_visible(True)

    if title:
        ax1.set_title(title, pad=4)

    if save_path:
        save_figure(save_path, cfg)

    return fig
