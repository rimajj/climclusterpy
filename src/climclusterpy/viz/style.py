"""
Centralized plotting style for **climclusterpy** — physical-unit layout engine.

Every position and spacing value is computed in **inches** and converted to
figure-relative coordinates only at figure-creation time.  This eliminates
the unpredictability of ``tight_layout`` and ``constrained_layout``, which
make heuristic decisions based on rendered text bounding boxes.

Design principles (inspired by ProPlot, implemented with pure matplotlib)
-------------------------------------------------------------------------
1. **Physical units throughout**: margins, gutters, colorbar widths, legend
   padding — all specified in inches, never figure-relative fractions.
2. **Figure size derived from subplot size**: you specify ``refwidth`` (the
   physical width of one subplot) and the engine computes the figure size.
3. **Panel labels that can't overlap**: placed in dedicated padding outside
   axes, not inside the plot area.
4. **Colorbars in physical units**: fixed width in inches, never wider than
   their parent axes.
5. **No tight_layout / constrained_layout**: every coordinate is explicit.

Design targets
--------------
* Primary output: **Copernicus / EGU journals** (Biogeosciences, ACP, …).
* Figures designed at **print size** (≤ 6.93 in width) so text is readable.
* All colormaps are **perceptually uniform and CVD-safe** (Crameri 2020).
* Qualitative palettes limited to **≤ 8 categories** (Okabe-Ito / Tol bright).

Quick start
-----------
::

    from climclusterpy.viz.style import StyleConfig, apply_style, create_figure
    cfg = apply_style()

    # 2×1 panel figure — layout is fully deterministic
    fig, axes = create_figure(ncols=2, nrows=1, aspect="robinson", config=cfg)
    ...
    save_figure("out.pdf", cfg)

Backward compatibility
----------------------
The legacy public API (``FONT_SIZE``, ``apply_style(font_size)``,
``figure_size()``, ``setup_map_ax()``, ``scatter_on_map()``,
``add_colorbar()``, ``legend_below()``, ``save_figure()``) remains
importable and functional.  New code should prefer ``create_figure()``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

# ═══════════════════════════════════════════════════════════════════════
#  Constants — from STYLE_RATIONALE.md §13
# ═══════════════════════════════════════════════════════════════════════

# -- Figure widths (inches) — Copernicus template  [BG] -----------------
SINGLE_COL_WIDTH: float = 3.27  # 8.3 cm
TWO_COL_WIDTH: float = 6.93  # 17.6 cm

# -- DPI  [BG, W27] -----------------------------------------------------
DPI_PUBLICATION: int = 300  # raster output for print
DPI_PREVIEW: int = 150  # screen / iteration

# -- Map chrome  [R14 Rule 8, Tufte] ------------------------------------
COAST_LW: float = 0.3
COAST_COLOR: str = "#333333"
BORDER_LW: float = 0.15
BORDER_COLOR: str = "#999999"
GRID_LW: float = 0.15
GRID_COLOR: str = "#CCCCCC"
GRID_ALPHA: float = 0.3

# -- Colorbar  [BG, R14 Rule 8] -----------------------------------------
CBAR_SHRINK: float = 0.85
CBAR_ASPECT: int = 30
CBAR_PAD: float = 0.04

# ═══════════════════════════════════════════════════════════════════════
#  Physical-unit layout constants (inches)
#  These are the core of the deterministic layout engine.
# ═══════════════════════════════════════════════════════════════════════

# -- Margins: space between figure edge and outermost axes ---------------
MARGIN_LEFT: float = 0.55  # room for y-axis label + ticks
MARGIN_RIGHT: float = 0.10  # breathing room
MARGIN_TOP: float = 0.25  # room for panel labels above axes
MARGIN_BOTTOM: float = 0.50  # room for x-axis label + ticks

# -- Gutters: space between adjacent panels ------------------------------
HGUTTER: float = 0.55  # horizontal gap between columns (inches)
VGUTTER: float = 0.65  # vertical gap between rows (inches)

# -- Panel labels --------------------------------------------------------
PANEL_LABEL_PAD: float = 0.08  # inches above axes top for label placement

# -- Colorbar (physical) ------------------------------------------------
CBAR_WIDTH_IN: float = 0.12  # inches — thickness of colorbar
CBAR_GAP_IN: float = 0.08  # inches — gap between axes and colorbar
CBAR_LABEL_PAD_IN: float = 0.25  # inches — space for colorbar label text

# -- Legend below --------------------------------------------------------
LEGEND_GAP_IN: float = 0.10  # inches below axes bottom for legend box


# ═══════════════════════════════════════════════════════════════════════
#  Colour palettes — from STYLE_RATIONALE.md §5
# ═══════════════════════════════════════════════════════════════════════

# Okabe-Ito / Wong (2011) — 8 CVD-safe colours  [OI, W19]
OKABE_ITO: list[str] = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#000000",  # black
]

# Paul Tol bright — 7 CVD-safe, high-chroma colours  [PT]
TOL_BRIGHT: list[str] = [
    "#4477AA",  # blue
    "#EE6677",  # red / rose
    "#228833",  # green
    "#CCBB44",  # yellow
    "#66CCEE",  # cyan
    "#AA3377",  # purple
    "#BBBBBB",  # grey
]

# Paul Tol vibrant — 7 CVD-safe colours with more saturation  [PT]
TOL_VIBRANT: list[str] = [
    "#EE7733",  # orange
    "#0077BB",  # blue
    "#33BBEE",  # cyan
    "#EE3377",  # magenta
    "#CC3311",  # red
    "#009988",  # teal
    "#BBBBBB",  # grey
]


def qualitative_colors(n: int, *, palette: str = "auto") -> list[str]:
    """Return *n* CVD-safe qualitative colours.

    Parameters
    ----------
    n : int
        Number of distinct colours needed.
    palette : str
        ``"tol_bright"`` (default for ≤ 7), ``"okabe_ito"`` (≤ 8),
        ``"tol_vibrant"`` (≤ 7), or ``"auto"`` (pick best for *n*).

    Returns
    -------
    list[str]
        Hex colour strings.

    Raises
    ------
    ValueError
        If *n* > 8.  Redesign the visualisation instead (W19).
    """
    if n > 8:
        raise ValueError(
            f"Cannot create {n} distinguishable qualitative colours.  "
            f"Maximum is 8 (Okabe-Ito).  Redesign the visualisation — "
            f"e.g. split into sub-panels.  [Wilke Ch. 19]"
        )

    palettes = {
        "tol_bright": TOL_BRIGHT,
        "okabe_ito": OKABE_ITO,
        "tol_vibrant": TOL_VIBRANT,
    }

    if palette == "auto":
        # Tol bright for ≤ 7, Okabe-Ito for 8  [STYLE_RATIONALE §5a]
        palette = "tol_bright" if n <= 7 else "okabe_ito"

    colors = palettes[palette]
    return colors[:n]


def categorical_cmap(labels: Sequence, *, palette: str = "auto"):
    """Build a ``ListedColormap`` + ``BoundaryNorm`` for categorical *labels*.

    Parameters
    ----------
    labels : sequence
        Unique category labels (strings or ints).
    palette : str
        Forwarded to :func:`qualitative_colors`.

    Returns
    -------
    cmap : ListedColormap
    norm : BoundaryNorm
    label_to_int : dict
        Mapping from label → integer code for scatter ``c`` argument.
    """
    unique = list(dict.fromkeys(labels))  # preserve order, deduplicate
    n = len(unique)
    colors = qualitative_colors(n, palette=palette)
    cmap = mcolors.ListedColormap(colors, name="categorical")
    bounds = np.arange(n + 1) - 0.5
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    label_to_int = {lab: i for i, lab in enumerate(unique)}
    return cmap, norm, label_to_int


# ═══════════════════════════════════════════════════════════════════════
#  Scientific colormaps (Crameri)  [C20, BG]
# ═══════════════════════════════════════════════════════════════════════


def get_cmap(name: str = "batlow", *, fallback: str = "viridis"):
    """Return a Crameri scientific colourmap, falling back to matplotlib.

    Parameters
    ----------
    name : str
        Crameri colourmap name (``batlow``, ``vik``, ``lajolla``, …) or
        any matplotlib colourmap name.
    fallback : str
        Matplotlib colourmap to use if cmcrameri is not installed.

    Returns
    -------
    matplotlib.colors.Colormap
    """
    try:
        import cmcrameri.cm as cmc

        return getattr(cmc, name)
    except (ImportError, AttributeError):
        try:
            return mpl.colormaps[name]
        except KeyError:
            return mpl.colormaps[fallback]


# Convenience aliases for the most common use-cases
def sequential_cmap(name: str = "batlow"):
    """Default sequential colourmap (Crameri *batlow*).  [C20]."""
    return get_cmap(name, fallback="viridis")


def diverging_cmap(name: str = "vik"):
    """Default diverging colourmap (Crameri *vik*).  [C20]."""
    return get_cmap(name, fallback="RdBu_r")


# ═══════════════════════════════════════════════════════════════════════
#  Panel aspect ratios
# ═══════════════════════════════════════════════════════════════════════

_ASPECT: dict[str, float] = {
    "robinson": 2.0,  # global Robinson map  (≈ 2:1)
    "platecarree": 2.0,  # global PlateCarree   (≈ 2:1)
    "regional": 1.6,  # regional map with data extent
    "square": 1.0,  # scatter / correlation
    "wide": 1.5,  # line / bar charts
    "portrait": 0.75,  # portrait chart
}


def _resolve_aspect(aspect: str | float) -> float:
    if isinstance(aspect, str):
        return _ASPECT.get(aspect.lower(), 1.5)
    return float(aspect)


# ═══════════════════════════════════════════════════════════════════════
#  StyleConfig — the central configuration object
# ═══════════════════════════════════════════════════════════════════════


@dataclass
class StyleConfig:
    """Immutable style configuration derived from literature.

    All font sizes are **computed** from ``col_width`` so that figures are
    readable at print size (Wilke Ch. 24, Rougier Rule 3).

    Parameters
    ----------
    col_width : float
        Target figure width in inches.  Default is ``TWO_COL_WIDTH``
        (6.93 in, Copernicus two-column).
    dpi : int
        Output resolution.  Default 300 (BG).
    font_family : str
        ``"sans-serif"`` per BG requirement.
    use_scienceplots : bool
        Whether to load the SciencePlots ``science`` base style.
    """

    col_width: float = TWO_COL_WIDTH
    dpi: int = DPI_PUBLICATION
    font_family: str = "sans-serif"
    use_scienceplots: bool = True

    # -- computed at __post_init__ ----------------------------------------
    base_font: int = field(init=False)
    label_font: int = field(init=False)
    tick_font: int = field(init=False)
    panel_label_font: int = field(init=False)
    legend_font: int = field(init=False)
    marker_size: float = field(init=False)
    map_marker_size: float = field(init=False)

    def __post_init__(self):
        # Font sizes scaled to figure width  [W24, §3]
        self.base_font = max(6, min(10, round(self.col_width * 1.15)))
        self.label_font = self.base_font
        self.tick_font = self.base_font - 1
        self.panel_label_font = self.base_font + 1
        self.legend_font = self.base_font - 1
        # Marker size for bar/scatter statistical charts  [§6]
        self.marker_size = self.col_width * 0.5
        # Marker size for global scatter maps (many cells → smaller dots)  [§6]
        self.map_marker_size = self.col_width * 0.04

    # -- figure_size (backward-compatible, no layout engine) ---------------

    def figure_size(
        self,
        ncols: int = 1,
        nrows: int = 1,
        aspect: str | float = "wide",
    ) -> tuple[float, float]:
        """Compute ``(width, height)`` for *ncols × nrows* panels.

        Width is capped at ``self.col_width``.  Height is derived from the
        aspect ratio so panels are never distorted.

        .. note:: This method is kept for backward compatibility.  New code
           should use :func:`create_figure` which computes sizes from
           physical-unit margins and gutters.
        """
        ratio = _resolve_aspect(aspect)
        width = self.col_width
        panel_width = width / ncols
        panel_height = panel_width / ratio
        height = nrows * panel_height
        # Add space for colorbars / legends below
        height += 0.45 * nrows
        return (round(width, 2), round(height, 2))

    # -- rcParams ---------------------------------------------------------

    def rc_params(self) -> dict:
        """Build the rcParams dict for this configuration."""
        rc = {
            # Font
            "font.family": self.font_family,
            "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
            "font.size": self.base_font,
            "axes.titlesize": self.base_font,
            "axes.labelsize": self.label_font,
            "xtick.labelsize": self.tick_font,
            "ytick.labelsize": self.tick_font,
            "legend.fontsize": self.legend_font,
            "figure.titlesize": self.base_font,
            # Ticks  [SP science style]
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.top": False,
            "ytick.right": False,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            # Spines  [R14 Rule 8, SP]
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Grid
            "axes.grid": False,
            # Lines
            "lines.linewidth": 1.0,
            "lines.markersize": 4,
            # Legend
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "#CCCCCC",
            "patch.linewidth": 0.5,
            # Savefig
            "savefig.dpi": self.dpi,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            # Color cycle  [OI]
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
        }
        return rc


# ═══════════════════════════════════════════════════════════════════════
#  Physical-unit layout engine — the core innovation
# ═══════════════════════════════════════════════════════════════════════


def _compute_layout(
    ncols: int,
    nrows: int,
    *,
    refwidth: float | None = None,
    aspect: str | float = "wide",
    col_width: float = TWO_COL_WIDTH,
    margin_left: float = MARGIN_LEFT,
    margin_right: float = MARGIN_RIGHT,
    margin_top: float = MARGIN_TOP,
    margin_bottom: float = MARGIN_BOTTOM,
    hgutter: float = HGUTTER,
    vgutter: float = VGUTTER,
    cbar_space: float = 0.0,
    legend_space: float = 0.0,
) -> dict:
    """Compute the complete figure geometry in inches.

    Everything is in physical units.  The returned dict has both the
    absolute figure size and the figure-relative fractions for GridSpec.

    Parameters
    ----------
    ncols, nrows : int
        Subplot grid dimensions.
    refwidth : float or None
        Physical width of one subplot in inches.  If *None*, derived from
        ``col_width`` so the total figure fits in the journal column.
    aspect : str or float
        Width:height aspect ratio of each subplot.
    col_width : float
        Maximum figure width (journal column).
    margin_left, margin_right, margin_top, margin_bottom : float
        Margins in inches.
    hgutter, vgutter : float
        Horizontal/vertical spacing between subplots, in inches.
    cbar_space : float
        Extra vertical space below each row for a colorbar, in inches.
    legend_space : float
        Extra vertical space at the very bottom for a shared legend, in inches.

    Returns
    -------
    dict with keys:
        figwidth, figheight : float  — Figure size in inches.
        left, right, top, bottom, wspace, hspace : float  — GridSpec fractions.
        ax_width, ax_height : float  — Physical size of each subplot (inches).
    """
    ratio = _resolve_aspect(aspect)

    # Step 1: compute subplot dimensions in inches
    total_hgutter = hgutter * max(0, ncols - 1)
    available_width = col_width - margin_left - margin_right - total_hgutter
    if refwidth is None:
        ax_width = available_width / ncols
    else:
        ax_width = refwidth
    ax_width = max(ax_width, 0.5)  # safety floor
    ax_height = ax_width / ratio

    # Step 2: compute total figure size in inches
    figwidth = margin_left + ncols * ax_width + total_hgutter + margin_right
    # Cap width to column width by scaling down
    if figwidth > col_width:
        scale = (col_width - margin_left - margin_right - total_hgutter) / (ncols * ax_width)
        ax_width *= scale
        ax_height *= scale
        figwidth = col_width

    total_vgutter = vgutter * max(0, nrows - 1)
    total_cbar = cbar_space * nrows
    figheight = (
        margin_top + nrows * ax_height + total_vgutter + total_cbar + legend_space + margin_bottom
    )

    # Step 3: convert inches → figure-relative fractions for GridSpec
    left = margin_left / figwidth
    right = 1.0 - margin_right / figwidth
    top = 1.0 - margin_top / figheight
    bottom = (margin_bottom + legend_space) / figheight

    # wspace/hspace are fractions of the average subplot size
    wspace = (hgutter / ax_width) if ax_width > 0 and ncols > 1 else 0.0
    effective_vgap = vgutter + cbar_space
    hspace = (effective_vgap / ax_height) if ax_height > 0 and nrows > 1 else 0.0

    return {
        "figwidth": round(figwidth, 3),
        "figheight": round(figheight, 3),
        "left": round(left, 4),
        "right": round(right, 4),
        "top": round(top, 4),
        "bottom": round(bottom, 4),
        "wspace": round(wspace, 4),
        "hspace": round(hspace, 4),
        "ax_width": round(ax_width, 3),
        "ax_height": round(ax_height, 3),
    }


def create_figure(
    ncols: int = 1,
    nrows: int = 1,
    *,
    aspect: str | float = "wide",
    refwidth: float | None = None,
    projection=None,
    cbar_mode: str | None = None,
    legend_mode: str | None = None,
    config: StyleConfig | None = None,
    margin_left: float | None = None,
    margin_right: float | None = None,
    margin_top: float | None = None,
    margin_bottom: float | None = None,
    hgutter: float | None = None,
    vgutter: float | None = None,
    panel_labels: bool | Sequence[str] = True,
) -> tuple[plt.Figure, list]:
    """Create a publication figure with deterministic physical-unit layout.

    This replaces ``plt.subplots()`` + ``tight_layout()`` with an explicit
    layout engine where every spacing value is in inches.

    Parameters
    ----------
    ncols, nrows : int
        Subplot grid.
    aspect : str or float
        Aspect ratio name or numeric value (width / height).
    refwidth : float or None
        Physical width of each subplot in inches.  If *None*, derived
        automatically to fill the journal column.
    projection : cartopy CRS or None
        Map projection for all subplots.
    cbar_mode : str or None
        ``"each"`` — reserve space below each row for colorbars.
        ``None`` — no colorbar space reserved.
    legend_mode : str or None
        ``"bottom"`` — reserve space at figure bottom for a shared legend.
        ``None`` — no legend space reserved.
    config : StyleConfig or None
        Style configuration.  If *None*, default is used.
    margin_left, margin_right, margin_top, margin_bottom : float or None
        Override default margins (inches).
    hgutter, vgutter : float or None
        Override default inter-panel gutters (inches).
    panel_labels : bool or list[str]
        If *True*, add ``(a), (b), (c), …`` outside each axes.
        If a list, use those strings.  If *False*, no labels.

    Returns
    -------
    (fig, axes) : (Figure, list[Axes])
        *axes* is always a flat list, row-major order.

    Examples
    --------
    ::

        cfg = apply_style()

        # Simple 2-panel line-chart figure:
        fig, [ax1, ax2] = create_figure(2, 1, aspect="wide", config=cfg)

        # 2×2 map figure with colorbars:
        ccrs = _import_cartopy("crs")
        fig, axes = create_figure(2, 2, aspect="robinson",
                                  projection=ccrs.Robinson(),
                                  cbar_mode="each", config=cfg)

        # Custom margins for a figure with a shared bottom legend:
        fig, axes = create_figure(3, 1, legend_mode="bottom",
                                  margin_bottom=0.35, config=cfg)
    """
    cfg = config or StyleConfig()

    # Resolve optional overrides
    ml = margin_left if margin_left is not None else MARGIN_LEFT
    mr = margin_right if margin_right is not None else MARGIN_RIGHT
    mt = margin_top if margin_top is not None else MARGIN_TOP
    mb = margin_bottom if margin_bottom is not None else MARGIN_BOTTOM
    hg = hgutter if hgutter is not None else HGUTTER
    vg = vgutter if vgutter is not None else VGUTTER

    # Maps have no y-axis labels — reduce left margin
    if projection is not None:
        ml = min(ml, 0.20)
        mb = max(mb, 0.30)

    cbar_space = (CBAR_WIDTH_IN + CBAR_GAP_IN + CBAR_LABEL_PAD_IN) if cbar_mode == "each" else 0.0
    legend_space = 0.50 if legend_mode == "bottom" else 0.0

    layout = _compute_layout(
        ncols,
        nrows,
        refwidth=refwidth,
        aspect=aspect,
        col_width=cfg.col_width,
        margin_left=ml,
        margin_right=mr,
        margin_top=mt,
        margin_bottom=mb,
        hgutter=hg,
        vgutter=vg,
        cbar_space=cbar_space,
        legend_space=legend_space,
    )

    # Build the figure — NO tight_layout, NO constrained_layout
    subplot_kw = {}
    if projection is not None:
        subplot_kw["projection"] = projection

    fig = plt.figure(figsize=(layout["figwidth"], layout["figheight"]))

    gs = gridspec.GridSpec(
        nrows,
        ncols,
        figure=fig,
        left=layout["left"],
        right=layout["right"],
        top=layout["top"],
        bottom=layout["bottom"],
        wspace=layout["wspace"],
        hspace=layout["hspace"],
    )

    axes = []
    for r in range(nrows):
        for c in range(ncols):
            ax = fig.add_subplot(gs[r, c], **subplot_kw)
            axes.append(ax)

    # Panel labels — placed OUTSIDE axes (y > 1.0) so they never overlap data
    if panel_labels is not False:
        if panel_labels is True:
            labels = [f"({chr(ord('a') + i)})" for i in range(len(axes))]
        else:
            labels = list(panel_labels)
        for ax, lbl in zip(axes, labels):
            _add_panel_label_outside(ax, lbl, config=cfg)

    # Stash layout metadata on the figure for colorbar / legend / save helpers
    fig._phys_layout = layout
    fig._phys_config = cfg
    fig._phys_cbar_mode = cbar_mode
    fig._phys_legend_mode = legend_mode

    return fig, axes


# ═══════════════════════════════════════════════════════════════════════
#  apply_style — the main entry point
# ═══════════════════════════════════════════════════════════════════════


def apply_style(
    config: StyleConfig | int | None = None,
    *,
    font_size: int | None = None,
    backend: str | None = "Agg",
) -> StyleConfig:
    """Apply the canonical plotting style.

    Parameters
    ----------
    config : StyleConfig, int, or None
        * ``StyleConfig`` — use directly.
        * ``int`` — **legacy mode**: interpret as font_size, build a default
          ``StyleConfig``.
        * ``None`` — use default ``StyleConfig()``.
    font_size : int or None
        **Legacy keyword** kept for backward compatibility with old
        ``apply_style(font_size=12)`` call sites.  Ignored if *config*
        is a ``StyleConfig``.
    backend : str or None
        Matplotlib backend.  ``"Agg"`` (default) for headless.

    Returns
    -------
    StyleConfig
        The configuration that was applied (useful for chaining).
    """
    if backend is not None:
        mpl.use(backend)

    # Legacy compatibility: apply_style(12) / apply_style(font_size=12) / apply_style()
    if config is None and font_size is not None:
        config = StyleConfig()  # font_size kwarg accepted but ignored
    elif config is None:
        config = StyleConfig()
    elif isinstance(config, (int, float)):
        config = StyleConfig()  # ignore the old font_size; use computed

    # SciencePlots base (if available)  [SP, §12]
    if config.use_scienceplots:
        # SciencePlots is an optional extra look; without it (or its styles) the plain
        # matplotlib defaults plus the overrides below are used.
        try:
            import scienceplots  # noqa: F401

            plt.style.use(["science", "no-latex"])
        except (ImportError, OSError):
            pass

    # Layer our Copernicus-specific overrides on top
    mpl.rcParams.update(config.rc_params())

    return config


@contextlib.contextmanager
def style_context(config: StyleConfig | None = None):
    """Context manager that applies the style and restores defaults on exit.

    Usage::

        with style_context(StyleConfig(col_width=SINGLE_COL_WIDTH)):
            fig, ax = plt.subplots(...)
            ...
    """
    if config is None:
        config = StyleConfig()
    original = mpl.rcParams.copy()
    try:
        apply_style(config, backend=None)
        yield config
    finally:
        mpl.rcParams.update(original)


# ═══════════════════════════════════════════════════════════════════════
#  Panel label helpers — OUTSIDE axes (deterministic, no overlap)
# ═══════════════════════════════════════════════════════════════════════


def _add_panel_label_outside(
    ax,
    label: str,
    *,
    config: StyleConfig | None = None,
) -> None:
    """Add a panel label **above and to the left** of the axes.

    The label is placed at y > 1.0 in axes coordinates, so it sits in
    the margin above the axes and can never overlap any plot data.
    """
    cfg = config or StyleConfig()
    ax.text(
        -0.02,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=cfg.panel_label_font,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="black",
    )


def add_panel_label(
    ax,
    label: str,
    *,
    x: float = -0.02,
    y: float = 1.04,
    config: StyleConfig | None = None,
) -> None:
    """Add a panel label like ``(a)`` above-left of the axes.

    Default position is **outside** the axes area (y > 1.0) to guarantee
    no overlap with plot data.

    For backward compatibility, *x* and *y* can be overridden to place
    the label inside the axes (e.g. for maps with white corners), but
    the default is now outside.

    Style: lower-case letter in parentheses, bold, per
    STYLE_RATIONALE.md §7  [BG, W21].
    """
    cfg = config or StyleConfig()
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=cfg.panel_label_font,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="black",
    )


def add_panel_labels(
    axes,
    *,
    labels: Sequence[str] | None = None,
    config: StyleConfig | None = None,
) -> None:
    """Add ``(a)``, ``(b)``, … above a sequence of axes.

    Parameters
    ----------
    axes : iterable of Axes
        Flat or nested; will be flattened.
    labels : list[str] or None
        Custom labels.  Default: ``(a), (b), (c), …``
    """
    import itertools

    flat = list(
        itertools.chain.from_iterable(
            [a] if not hasattr(a, "__iter__") else a
            for a in (axes if hasattr(axes, "__iter__") else [axes])
        )
    )
    if labels is None:
        labels = [f"({chr(ord('a') + i)})" for i in range(len(flat))]
    for ax, label in zip(flat, labels):
        add_panel_label(ax, label, config=config)


# ═══════════════════════════════════════════════════════════════════════
#  Map helpers
# ═══════════════════════════════════════════════════════════════════════


def setup_map_ax(
    ax,
    title: str = "",
    *,
    global_view: bool = True,
    config: StyleConfig | None = None,
) -> None:
    """Configure a cartopy ``GeoAxes`` with the canonical map look.

    Coastlines, borders, and gridlines follow STYLE_RATIONALE.md §6.
    """
    cfeature = _import_cartopy("feature")

    if global_view:
        ax.set_global()

    ax.add_feature(
        cfeature.COASTLINE,
        linewidth=COAST_LW,
        color=COAST_COLOR,
    )
    ax.add_feature(
        cfeature.BORDERS,
        linewidth=BORDER_LW,
        color=BORDER_COLOR,
    )
    # Gridlines disabled — too visually noisy at publication scale

    if title:
        ax.set_title(title, pad=4)


def scatter_on_map(ax, lons, lats, values, cmap, vmin, vmax, *, s=None, config=None, **kwargs):
    """Scatter grid-cell values on a cartopy map.

    Parameters
    ----------
    s : float or None
        Marker size.  If *None*, derived from ``config.marker_size``.
    config : StyleConfig or None
        Style config for marker sizing.
    """
    ccrs = _import_cartopy("crs")

    if s is None:
        cfg = config or StyleConfig()
        s = cfg.marker_size

    return ax.scatter(
        lons,
        lats,
        c=values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=s,
        transform=ccrs.PlateCarree(),
        rasterized=True,
        **kwargs,
    )


# ═══════════════════════════════════════════════════════════════════════
#  Colorbar helper — physical-unit positioning
# ═══════════════════════════════════════════════════════════════════════


def add_colorbar(
    fig,
    mappable,
    ax,
    *,
    orientation: str = "horizontal",
    label: str = "",
    shrink: float = CBAR_SHRINK,
    pad: float = CBAR_PAD,
    aspect: int = CBAR_ASPECT,
    config: StyleConfig | None = None,
) -> mpl.colorbar.Colorbar:
    """Add a colorbar with physical-unit positioning.

    For figures created with :func:`create_figure`, the colorbar is placed
    using **explicit figure coordinates** computed from the parent axes
    position plus the physical-unit constants (``CBAR_WIDTH_IN``,
    ``CBAR_GAP_IN``).  This guarantees the colorbar is never wider than
    the parent axes and has consistent padding.

    For legacy figures (not created with ``create_figure``), falls back to
    the standard ``fig.colorbar()`` with a post-hoc size correction.
    """
    cfg = config or StyleConfig()

    # Force a draw so axes positions are resolved
    fig.canvas.draw_idle()
    ax_pos = ax.get_position()

    if orientation == "horizontal":
        # Colorbar thickness (height) in figure-relative units
        cbar_h_frac = CBAR_WIDTH_IN / fig.get_figheight()
        cbar_gap_frac = CBAR_GAP_IN / fig.get_figheight()

        # Width: shrink relative to axes, centred
        cbar_w = ax_pos.width * shrink
        cbar_x0 = ax_pos.x0 + (ax_pos.width - cbar_w) / 2
        cbar_y0 = ax_pos.y0 - cbar_gap_frac - cbar_h_frac

        cax = fig.add_axes(
            [
                max(0, cbar_x0),
                max(0, cbar_y0),
                min(cbar_w, 1.0),
                cbar_h_frac,
            ]
        )
    else:
        # Vertical: to the right of the axes
        cbar_w_frac = CBAR_WIDTH_IN / fig.get_figwidth()
        cbar_gap_frac = CBAR_GAP_IN / fig.get_figwidth()

        cbar_h = ax_pos.height * shrink
        cbar_y0 = ax_pos.y0 + (ax_pos.height - cbar_h) / 2
        cbar_x0 = ax_pos.x1 + cbar_gap_frac

        cax = fig.add_axes(
            [
                min(cbar_x0, 1.0 - cbar_w_frac),
                max(0, cbar_y0),
                cbar_w_frac,
                min(cbar_h, 1.0),
            ]
        )

    cb = fig.colorbar(mappable, cax=cax, orientation=orientation)
    cb.set_label(label)
    cb.ax.tick_params(labelsize=cfg.tick_font)

    return cb


# ═══════════════════════════════════════════════════════════════════════
#  Legend helper — physical-unit offset
# ═══════════════════════════════════════════════════════════════════════


def legend_below(
    ax,
    *,
    ncol: int = 4,
    config: StyleConfig | None = None,
    **kwargs,
) -> None:
    """Place the axes legend below the plot at a fixed physical offset.

    The legend is anchored using axes-relative coordinates.  The y-offset
    is derived from the physical constant ``LEGEND_GAP_IN`` converted to
    axes-relative units so the gap is consistent regardless of figure size.
    """
    cfg = config or StyleConfig()

    # Convert LEGEND_GAP_IN inches to axes-relative offset
    fig = ax.get_figure()
    if fig is not None:
        ax_pos = ax.get_position()
        ax_height_in = ax_pos.height * fig.get_figheight()
        y_offset = -(LEGEND_GAP_IN / ax_height_in) if ax_height_in > 0 else -0.12
    else:
        y_offset = -0.12

    defaults = dict(
        loc="upper center",
        bbox_to_anchor=(0.5, y_offset),
        ncol=ncol,
        frameon=True,
        borderaxespad=0.0,
        fontsize=cfg.legend_font,
        edgecolor="#CCCCCC",
    )
    defaults.update(kwargs)
    ax.legend(**defaults)


# ═══════════════════════════════════════════════════════════════════════
#  Save helper
# ═══════════════════════════════════════════════════════════════════════


def save_figure(
    path,
    config: StyleConfig | None = None,
    *,
    dpi: int | None = None,
    also_pdf: bool = False,
    **savefig_kwargs,
) -> None:
    """Save the current figure.  [STYLE_RATIONALE §11].

    For figures created with :func:`create_figure`, ``bbox_inches`` defaults
    to ``None`` because the layout is already fully specified in inches.
    For legacy figures, falls back to ``bbox_inches="tight"``.

    Parameters
    ----------
    path : str or Path
        Output path.  Format inferred from extension.
    config : StyleConfig or None
    dpi : int or None
        Override config dpi.
    also_pdf : bool
        If *True* and *path* is a PNG, also save a PDF copy (for vector
        archival per W27).
    **savefig_kwargs
        Extra keyword arguments forwarded directly to ``plt.savefig()``.
    """
    from pathlib import Path as _Path

    p = _Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    cfg = config or StyleConfig()
    effective_dpi = dpi or cfg.dpi

    # Detect if figure was built with create_figure (physical layout)
    fig = plt.gcf()
    has_phys_layout = hasattr(fig, "_phys_layout")

    kw = dict(dpi=effective_dpi, pad_inches=0.02)
    if has_phys_layout:
        # Layout is already fully determined — don't let bbox_inches="tight"
        # recompute and shift everything
        kw["bbox_inches"] = None
    else:
        kw["bbox_inches"] = "tight"
    kw.update(savefig_kwargs)
    plt.savefig(p, **kw)

    if also_pdf and p.suffix.lower() == ".png":
        pdf_path = p.with_suffix(".pdf")
        plt.savefig(pdf_path, **kw)


# ═══════════════════════════════════════════════════════════════════════
#  figure_size — standalone function (backward compat)
# ═══════════════════════════════════════════════════════════════════════


def figure_size(
    ncols: int = 1,
    nrows: int = 1,
    aspect: str | float = "wide",
    col_width: float = TWO_COL_WIDTH,
    max_width: float = TWO_COL_WIDTH,
) -> tuple[float, float]:
    """Compute figure size.  Backward-compatible standalone wrapper.

    New code should prefer ``create_figure()`` which handles the full layout.
    """
    cfg = StyleConfig(col_width=min(col_width, max_width))
    return cfg.figure_size(ncols=ncols, nrows=nrows, aspect=aspect)


# ═══════════════════════════════════════════════════════════════════════
#  Legacy alias — keep the symbol for backward-compatible imports
# ═══════════════════════════════════════════════════════════════════════
FONT_SIZE: int = 8  # now computed dynamically; kept for import compat


def _import_cartopy(submodule: str):
    """``cartopy.<submodule>``, or an ImportError that names the extra to install."""
    import importlib

    try:
        return importlib.import_module(f"cartopy.{submodule}")
    except ImportError as e:
        raise ImportError(
            "Map plots need cartopy: pip install climclusterpy (full package) or "
            "pip install 'climclusterpy-base[viz]'."
        ) from e
