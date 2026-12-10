"""Centralized plotting and visualization utilities for climclusterpy.

This subpackage provides a **physical-unit layout engine** that replaces
``tight_layout`` / ``constrained_layout`` with deterministic, inch-based
positioning.

* **``style``** — ``create_figure()`` (deterministic layout), ``apply_style()``,
  colorbar/legend helpers, map chrome, colour palettes, ``save_figure()``. Its layout
  constants (margins, gutters, DPI, column widths) are importable from
  ``climclusterpy.viz.style`` for fine tuning.
* **``maps``** — global scatter maps, multi-panel comparison maps.
* **``plots``** — boxplots, line trends, bar charts, scatter, histogram.
* **``plotting``** — feature-comparison boxplots and summary metric plots.
* **``plotting_comparison``** — spatial 3-panel comparison maps.

Only ``matplotlib`` (a core dependency) is needed to import this subpackage;
``cartopy`` is imported lazily inside the map-rendering functions, so map
features require the optional ``climclusterpy[viz]`` extra.

.. note::
   These modules were vendored from ``lpjmlfitpy.viz`` so that
   ``climclusterpy`` is self-contained and installable without that internal
   library.
"""

from .maps import (
    categorical_scatter_map,
    comparison_map,
    global_scatter_map,
    multi_panel_map,
)
from .plots import (
    bar_chart,
    boxplot_grid,
    eigenvalue_spectrum,
    grouped_boxplot,
    histogram,
    metric_trend,
    scatter_correlation,
)
from .plotting import create_aggregated_visualizations
from .plotting_comparison import create_comparison_plot
from .style import (
    OKABE_ITO,
    TOL_BRIGHT,
    TOL_VIBRANT,
    StyleConfig,
    add_colorbar,
    add_panel_label,
    add_panel_labels,
    apply_style,
    categorical_cmap,
    create_figure,
    diverging_cmap,
    figure_size,
    get_cmap,
    legend_below,
    qualitative_colors,
    save_figure,
    scatter_on_map,
    sequential_cmap,
    setup_map_ax,
    style_context,
)

# The layout constants (margins, gutters, colour-bar and legend sizes, DPI, column widths,
# the font size) are tuning knobs of the layout engine, not part of the promise: they stay
# importable from climclusterpy.viz.style but are not listed here.
__all__ = [
    "OKABE_ITO",
    "TOL_BRIGHT",
    "TOL_VIBRANT",
    "StyleConfig",
    "add_colorbar",
    "add_panel_label",
    "add_panel_labels",
    "apply_style",
    "bar_chart",
    "boxplot_grid",
    "categorical_cmap",
    "categorical_scatter_map",
    "comparison_map",
    "create_aggregated_visualizations",
    "create_comparison_plot",
    "create_figure",
    "diverging_cmap",
    "eigenvalue_spectrum",
    "figure_size",
    "get_cmap",
    "global_scatter_map",
    "grouped_boxplot",
    "histogram",
    "legend_below",
    "metric_trend",
    "multi_panel_map",
    "qualitative_colors",
    "save_figure",
    "scatter_correlation",
    "scatter_on_map",
    "sequential_cmap",
    "setup_map_ax",
    "style_context",
]
