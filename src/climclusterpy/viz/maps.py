"""
High-level map-figure helpers for climclusterpy.

This module provides ready-made functions for the most common map layouts
used in the paper (global Robinson scatter maps, multi-panel comparison
maps).  All functions use the **physical-unit layout engine** from
:func:`~climclusterpy.viz.style.create_figure` to produce figures with
deterministic, overlap-free positioning.

Typical usage::

    from climclusterpy.viz.maps import global_scatter_map, multi_panel_map
    fig = global_scatter_map(lons, lats, values, cmap="batlow",
                             label="Vegetation carbon [gC m⁻²]")
    fig, axes = multi_panel_map(2, 1, aspect="robinson")
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np

from .style import (
    StyleConfig,
    _import_cartopy,
    add_colorbar,
    add_panel_label,
    apply_style,
    categorical_cmap,
    create_figure,
    get_cmap,
    legend_below,
    qualitative_colors,
    save_figure,
    scatter_on_map,
    setup_map_ax,
)

# ═══════════════════════════════════════════════════════════════════════
#  Single global map
# ═══════════════════════════════════════════════════════════════════════


def global_scatter_map(
    lons,
    lats,
    values,
    *,
    cmap: str = "batlow",
    vmin: float | None = None,
    vmax: float | None = None,
    label: str = "",
    title: str = "",
    config: StyleConfig | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Create a single-panel global Robinson scatter map.

    Parameters
    ----------
    lons, lats : array-like
        Longitude / latitude of each cell.
    values : array-like
        Scalar values to colour-map.
    cmap : str
        Crameri colourmap name (default ``"batlow"``).
    vmin, vmax : float or None
        Colour limits.  If *None*, computed from data.
    label : str
        Colorbar label (include units).
    title : str
        Axes title.
    config : StyleConfig or None
    figsize : tuple or None
        Override figure size (legacy).  If given, falls back to
        ``plt.subplots`` instead of ``create_figure``.
    save_path : str or None
        If given, save figure immediately.

    Returns
    -------
    Figure
    """
    ccrs = _import_cartopy("crs")

    cfg = config or apply_style()

    if figsize is not None:
        # Legacy path — caller provided explicit figsize
        fig, ax = plt.subplots(
            figsize=figsize,
            subplot_kw={"projection": ccrs.Robinson()},
        )
        add_panel_label(ax, "(a)", config=cfg)
    else:
        fig, [ax] = create_figure(
            1,
            1,
            aspect="robinson",
            projection=ccrs.Robinson(),
            cbar_mode="each",
            config=cfg,
        )

    setup_map_ax(ax, title, config=cfg)

    vals = np.asarray(values)
    if vmin is None:
        vmin = float(np.nanmin(vals))
    if vmax is None:
        vmax = float(np.nanmax(vals))

    sc = scatter_on_map(ax, lons, lats, vals, get_cmap(cmap), vmin, vmax, config=cfg)
    add_colorbar(fig, sc, ax, label=label, config=cfg)

    if save_path:
        save_figure(save_path, cfg)

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  Categorical (dominant-feature) map
# ═══════════════════════════════════════════════════════════════════════


def categorical_scatter_map(
    lons,
    lats,
    labels,
    *,
    palette: str = "auto",
    category_names: Sequence[str] | None = None,
    title: str = "",
    legend_ncol: int = 3,
    config: StyleConfig | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Create a categorical Robinson scatter map with a legend.

    Parameters
    ----------
    lons, lats : array-like
    labels : array-like
        Categorical labels (strings or ints) per cell.
    palette : str
        Qualitative palette name.
    category_names : list[str] or None
        Human-readable names for legend.
    title : str
    legend_ncol : int
    config, figsize, save_path : see :func:`global_scatter_map`.

    Returns
    -------
    Figure
    """
    ccrs = _import_cartopy("crs")

    cfg = config or apply_style()

    if figsize is not None:
        fig, ax = plt.subplots(
            figsize=figsize,
            subplot_kw={"projection": ccrs.Robinson()},
        )
        add_panel_label(ax, "(a)", config=cfg)
    else:
        fig, [ax] = create_figure(
            1,
            1,
            aspect="robinson",
            projection=ccrs.Robinson(),
            legend_mode="bottom",
            config=cfg,
        )

    setup_map_ax(ax, title, config=cfg)

    cmap, norm, label_to_int = categorical_cmap(labels, palette=palette)
    int_vals = np.array([label_to_int[l] for l in labels])

    ax.scatter(
        lons,
        lats,
        c=int_vals,
        cmap=cmap,
        norm=norm,
        s=cfg.marker_size,
        transform=_import_cartopy("crs").PlateCarree(),
        rasterized=True,
    )

    # Build legend patches
    import matplotlib.patches as mpatches

    unique_labels = list(label_to_int.keys())
    if category_names is None:
        category_names = [str(l) for l in unique_labels]
    colors = qualitative_colors(len(unique_labels), palette=palette)

    handles = [
        mpatches.Patch(facecolor=c, edgecolor="none", label=n)
        for c, n in zip(colors, category_names)
    ]
    legend_below(ax, ncol=legend_ncol, handles=handles, config=cfg)

    if save_path:
        save_figure(save_path, cfg)

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  Multi-panel map figure
# ═══════════════════════════════════════════════════════════════════════


def multi_panel_map(
    ncols: int,
    nrows: int = 1,
    *,
    aspect: str | float = "robinson",
    config: StyleConfig | None = None,
    figsize: tuple[float, float] | None = None,
    cbar_mode: str | None = "each",
    panel_labels: bool | Sequence[str] = True,
) -> tuple[plt.Figure, list]:
    """Create a multi-panel figure with Robinson axes.

    Returns the figure and a **flat** list of cartopy GeoAxes.
    Each axes is pre-configured with coastlines / borders / gridlines.

    Parameters
    ----------
    ncols, nrows : int
        Grid layout.
    aspect : str or float
        Panel aspect ratio.
    config : StyleConfig or None
    figsize : tuple or None
        If given, falls back to ``plt.subplots`` (legacy).
    cbar_mode : str or None
        ``"each"`` to reserve colorbar space per row (default).
    panel_labels : bool or list[str]
        Panel labels.

    Returns
    -------
    (fig, axes) : (Figure, list[GeoAxes])
    """
    ccrs = _import_cartopy("crs")

    cfg = config or apply_style()

    if figsize is not None:
        # Legacy path
        fig, axes_grid = plt.subplots(
            nrows,
            ncols,
            figsize=figsize,
            subplot_kw={"projection": ccrs.Robinson()},
        )
        if nrows == 1 and ncols == 1:
            axes_flat = [axes_grid]
        elif nrows == 1 or ncols == 1:
            axes_flat = list(axes_grid)
        else:
            axes_flat = list(axes_grid.flat)
    else:
        fig, axes_flat = create_figure(
            ncols,
            nrows,
            aspect=aspect,
            projection=ccrs.Robinson(),
            cbar_mode=cbar_mode,
            config=cfg,
            panel_labels=panel_labels,
        )

    for ax in axes_flat:
        setup_map_ax(ax, config=cfg)

    return fig, axes_flat


# ═══════════════════════════════════════════════════════════════════════
#  3-panel comparison map (reconstructed / reference / difference)
# ═══════════════════════════════════════════════════════════════════════


def comparison_map(
    ds_reconstructed,
    ds_reference,
    ds_diff,
    *,
    variable_name: str = "VegC",
    diff_label: str = "Difference [%]",
    cmap_abs: str = "batlow",
    cmap_diff: str = "vik",
    outlier_pct: float = 95.0,
    config: StyleConfig | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Three-panel comparison: reconstructed | reference | difference.

    Uses :func:`create_figure` with ``cbar_mode="each"`` for deterministic
    colorbar placement.

    Parameters
    ----------
    ds_reconstructed, ds_reference : DataArray
        Absolute-value fields.
    ds_diff : DataArray
        Difference field (e.g. percentage difference).
    variable_name : str
    diff_label : str
    cmap_abs, cmap_diff : str
    outlier_pct : float
    config : StyleConfig or None
    save_path : str or None
    """
    ccrs = _import_cartopy("crs")

    cfg = config or apply_style()

    fig, axes = create_figure(
        3,
        1,
        aspect="regional",
        projection=ccrs.Robinson(),
        cbar_mode="each",
        config=cfg,
        panel_labels=["(a)", "(b)", "(c)"],
    )

    panels = [
        ("Cluster-based", ds_reconstructed, cmap_abs, False),
        ("Cell-based", ds_reference, cmap_abs, False),
        (diff_label, ds_diff, cmap_diff, True),
    ]

    # Shared limits for absolute panels
    vmin_abs = float(
        min(
            np.nanmin(ds_reconstructed.values),
            np.nanmin(ds_reference.values),
        )
    )
    vmax_abs = float(
        max(
            np.nanmax(ds_reconstructed.values),
            np.nanmax(ds_reference.values),
        )
    )

    for ax, (title, data, cmap_name, is_diff) in zip(axes, panels):
        ax.set_title(title, pad=4)
        setup_map_ax(ax, config=cfg, global_view=False)

        if is_diff:
            raw = data.values.ravel()
            finite = raw[np.isfinite(raw)]
            abs_vals = np.abs(finite)
            abs_vals = abs_vals[abs_vals <= 1e6]
            vmax = float(np.percentile(abs_vals, outlier_pct)) if len(abs_vals) > 0 else 1.0
            vmin = -vmax
        else:
            vmin, vmax = vmin_abs, vmax_abs

        im = data.plot(
            ax=ax,
            transform=ccrs.PlateCarree(),
            cmap=get_cmap(cmap_name),
            add_colorbar=False,
            norm=plt.Normalize(vmin, vmax),
        )

        # Zoom to data extent
        lats_arr = sorted(data.latitude.values)
        lons_arr = sorted(data.longitude.values)
        ax.set_extent(
            [
                float(min(lons_arr)),
                float(max(lons_arr)),
                float(min(lats_arr)),
                float(max(lats_arr)),
            ],
            crs=ccrs.PlateCarree(),
        )

        cbar_label = diff_label if is_diff else f"{variable_name}"
        add_colorbar(fig, im, ax, label=cbar_label, config=cfg)

    if save_path:
        save_figure(save_path, cfg)

    return fig
