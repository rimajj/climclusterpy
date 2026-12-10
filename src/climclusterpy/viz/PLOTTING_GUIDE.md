# climclusterpy Plotting Guide

A practical reference for creating publication-ready figures with the
`climclusterpy.viz` module.  Every design decision is backed by the
literature documented in `STYLE_RATIONALE.md`.

---

## Module map

| Module | Purpose | Key functions |
|--------|---------|---------------|
| `style` | Central style system | `StyleConfig`, `apply_style()`, `style_context()`, palettes, colormaps, panel labels, `save_figure()` |
| `maps` | Robinson map figures | `global_scatter_map()`, `categorical_scatter_map()`, `multi_panel_map()`, `comparison_map()` |
| `plots` | Statistical charts | `boxplot_grid()`, `grouped_boxplot()`, `metric_trend()`, `bar_chart()`, `scatter_correlation()`, `histogram()`, `eigenvalue_spectrum()` |
| `plotting` | Legacy feature-comparison boxplots | `plot_feature_boxplots_by_metric()`, `plot_summary_metrics()` |
| `plotting_comparison` | Legacy 3-panel spatial comparison | `create_comparison_plot()` |

---

## Quick start

```python
from climclusterpy.viz import apply_style, global_scatter_map, bar_chart

cfg = apply_style()  # sets rcParams, returns StyleConfig

# Global scatter map (sequential data)
fig = global_scatter_map(
    lons, lats, values, cmap="batlow", label="VegC [gC m⁻²]", save_path="vegc_map.pdf"
)

# Bar chart
fig = bar_chart(["A", "B", "C"], [1.2, 3.4, 2.1], ylabel="Score", save_path="scores.pdf")
```

---

## 1. Style configuration

### Default (two-column Copernicus)

```python
from climclusterpy.viz.style import StyleConfig, apply_style

cfg = StyleConfig()  # col_width=6.93 in, dpi=300, sans-serif
apply_style(cfg)
# → base_font=8, tick_font=7, panel_label_font=9, marker_size=3.465
```

### Single-column variant

```python
from climclusterpy.viz.style import SINGLE_COL_WIDTH

cfg = StyleConfig(col_width=SINGLE_COL_WIDTH)
apply_style(cfg)
# → base_font=6, tick_font=5, marker_size=1.635
```

### Temporary style override

```python
from climclusterpy.viz.style import style_context, SINGLE_COL_WIDTH

with style_context(StyleConfig(col_width=SINGLE_COL_WIDTH)):
    fig, ax = plt.subplots(...)
    ...
# rcParams are restored here
```

### Backward compatibility

```python
from climclusterpy.viz import apply_style
from climclusterpy.viz.style import FONT_SIZE

apply_style(12)  # still works — silently uses default StyleConfig
print(FONT_SIZE)  # 8 (kept as alias)
```

---

## 2. Colours

### Qualitative palettes (categorical data)

```python
from climclusterpy.viz import qualitative_colors

colors = qualitative_colors(5)  # auto-selects Tol bright
colors = qualitative_colors(8, palette="okabe_ito")
colors = qualitative_colors(3, palette="tol_vibrant")
```

| Palette | Max n | When to use |
|---------|-------|-------------|
| `tol_bright` | 7 | Default for maps — high chroma on white backgrounds |
| `okabe_ito` | 8 | Line charts, when orange/blue distinction matters |
| `tol_vibrant` | 7 | Alternative saturated palette |

> **Rule:** Never exceed 8 categories. If you have more, group into
> sub-panels or use a continuous colourmap. (Wilke Ch. 19)

### Categorical colourmaps (for scatter `c=`)

```python
from climclusterpy.viz import categorical_cmap

cmap, norm, label_to_int = categorical_cmap(labels, palette="tol_bright")
int_vals = [label_to_int[l] for l in labels]
ax.scatter(x, y, c=int_vals, cmap=cmap, norm=norm)
```

### Sequential / diverging (continuous data)

```python
from climclusterpy.viz import get_cmap, sequential_cmap, diverging_cmap

cmap = sequential_cmap()  # Crameri batlow (default)
cmap = sequential_cmap("lajolla")
cmap = diverging_cmap()  # Crameri vik (default)
cmap = diverging_cmap("broc")
cmap = get_cmap("davos")  # any Crameri name
```

> **Never use:** `jet`, `rainbow`, `hsv`, `spectral` — they are not
> perceptually uniform and fail under CVD. (Crameri 2020)

---

## 3. Maps

### Single global scatter map

```python
from climclusterpy.viz import global_scatter_map

fig = global_scatter_map(
    lons,
    lats,
    values,
    cmap="batlow",
    label="Vegetation carbon [gC m⁻²]",
    save_path="vegc_global.pdf",
)
```

### Categorical map (dominant features, ecoregions)

```python
from climclusterpy.viz import categorical_scatter_map

fig = categorical_scatter_map(
    lons,
    lats,
    labels,
    palette="tol_bright",
    category_names=["Temp", "Precip", "SWdown", "Soil"],
    legend_ncol=4,
    save_path="dominant_features.pdf",
)
```

### Multi-panel maps

```python
from climclusterpy.viz import multi_panel_map, scatter_on_map, add_colorbar, add_panel_labels

fig, axes = multi_panel_map(2, 1)  # 2 columns, 1 row

scatter_on_map(axes[0], lons, lats, vals_a, cmap_a, vmin, vmax)
scatter_on_map(axes[1], lons, lats, vals_b, cmap_b, vmin, vmax)

add_panel_labels(axes)  # adds (a), (b)
plt.savefig("two_panel.pdf")
```

### 3-panel comparison (reconstructed / reference / difference)

```python
from climclusterpy.viz import comparison_map

fig = comparison_map(
    ds_reconstructed,
    ds_reference,
    ds_diff,
    variable_name="VegC",
    diff_label="Difference [%]",
    cmap_abs="batlow",
    cmap_diff="vik",
    save_path="comparison.pdf",
)
```

---

## 4. Statistical plots

### Boxplots

```python
from climclusterpy.viz import boxplot_grid, grouped_boxplot

# Simple — one boxplot per key
fig = boxplot_grid(
    {"Feature A": vals_a, "Feature B": vals_b, "Feature C": vals_c},
    ylabel="Wasserstein distance",
)

# Grouped — multiple groups per position
fig = grouped_boxplot(
    {
        "VegC": {"monthly": vals_m, "seasonal": vals_s, "yearly": vals_y},
        "SoilC": {"monthly": vals_m2, "seasonal": vals_s2, "yearly": vals_y2},
    },
    ylabel="KS statistic",
)
```

### Trend lines (median ± IQR)

```python
from climclusterpy.viz import metric_trend

fig = metric_trend(
    x=[50, 100, 200, 500],
    series={
        "monthly": (medians_m, q25_m, q75_m),
        "seasonal": (medians_s, q25_s, q75_s),
    },
    xlabel="Number of clusters",
    ylabel="Avg. normalised Wasserstein",
)
```

### Bar charts

```python
from climclusterpy.viz import bar_chart

fig = bar_chart(
    labels=["Temp", "Precip", "SWdown", "Soil"],
    values=[0.42, 0.31, 0.18, 0.09],
    ylabel="Relative importance",
    horizontal=True,
)
```

### Scatter / correlation

```python
from climclusterpy.viz import scatter_correlation

fig = scatter_correlation(
    x_obs,
    y_pred,
    xlabel="Observed VegC [gC m⁻²]",
    ylabel="Predicted VegC [gC m⁻²]",
    identity_line=True,
    regression_line=True,
)
```

### Histograms

```python
from climclusterpy.viz import histogram

# Single distribution
fig = histogram(values, xlabel="Entropy [bits]", bins=50)

# Overlaid distributions
fig = histogram(
    {"Cluster A": vals_a, "Cluster B": vals_b},
    xlabel="Temperature [°C]",
    density=True,
)
```

### Eigenvalue spectrum

```python
from climclusterpy.viz import eigenvalue_spectrum

fig = eigenvalue_spectrum(
    eigenvalues,
    n_top=15,
    labels=feature_names,
    title="Mahalanobis eigenvalue spectrum",
)
```

---

## 5. Panel labels

```python
from climclusterpy.viz import add_panel_label, add_panel_labels

# Single axis
add_panel_label(ax, "(a)")

# All axes in a figure
add_panel_labels(axes)  # auto: (a), (b), (c), …
add_panel_labels(axes, labels=["(i)", "(ii)", "(iii)"])  # custom
```

Style: bold, lower-case letter in parentheses, top-left corner
(Copernicus BG §3, Wilke Ch. 21).

---

## 6. Saving figures

```python
from climclusterpy.viz import save_figure

save_figure("output.pdf")  # 300 dpi, tight bbox
save_figure("output.png", also_pdf=True)  # save both PNG + PDF
save_figure("output.png", dpi=600)  # override resolution
```

**Preferred formats:**
- **PDF** for vector / line art (archival, scalable).
- **PNG at 300 dpi** for bitmap / rasterised scatter maps.
- **Never JPEG** for scientific figures (lossy compression ruins line art).

---

## 7. Figure sizes

All sizes are derived from `StyleConfig.figure_size()`:

```python
cfg = StyleConfig()

cfg.figure_size(ncols=1, nrows=1, aspect="wide")  # (6.93, 5.07)
cfg.figure_size(ncols=2, nrows=1, aspect="robinson")  # (6.93, 2.18)
cfg.figure_size(ncols=1, nrows=1, aspect="square")  # (6.93, 7.38)
cfg.figure_size(ncols=3, nrows=1, aspect="regional")  # (6.93, 1.89)
```

Available aspect presets:

| Name | Ratio | Typical use |
|------|-------|-------------|
| `robinson` | 2.0 | Global Robinson projection maps |
| `platecarree` | 2.0 | Global Plate Carrée maps |
| `regional` | 1.6 | Regional / zoomed maps |
| `square` | 1.0 | Scatter / correlation plots |
| `wide` | 1.5 | Line / bar / boxplot charts |
| `portrait` | 0.75 | Tall, narrow panels |

---

## 8. Do / Don't checklist

### ✅ Do

- [ ] Call `apply_style()` at the start of every script
- [ ] Use `qualitative_colors()` for categorical data — never hand-pick colours
- [ ] Use `sequential_cmap()` / `diverging_cmap()` for continuous data
- [ ] Add panel labels with `add_panel_labels(axes)` for multi-panel figures
- [ ] Include units in axis labels (exponential notation per BG)
- [ ] Use `save_figure("fig.pdf")` — it handles `bbox_inches`, `dpi`, `pad_inches`
- [ ] Design at print size (6.93 in width) so text is readable
- [ ] Use `rasterized=True` for large scatter plots (keeps PDF size manageable)
- [ ] Preview at 100 % zoom to verify readability before submission
- [ ] Keep ≤ 7 qualitative categories per panel

### ❌ Don't

- [ ] Use `jet`, `rainbow`, `hsv`, or any non-uniform colourmap
- [ ] Put titles on journal figures (use the caption instead)
- [ ] Use > 8 colours in one panel — redesign the viz instead
- [ ] Use 3-D effects, gradient fills, or heavy gridlines (chartjunk)
- [ ] Rely on colour alone — add markers or labels for accessibility
- [ ] Save as JPEG (lossy; ruins line art)
- [ ] Set `font.size > 10` — text will dominate small panels
- [ ] Use `plt.tight_layout()` **after** `save_figure()` (it's already handled)
- [ ] Hard-code figure widths > 6.93 in (exceeds Copernicus column width)
- [ ] Use `plt.show()` in batch scripts (use `Agg` backend)

---

## 9. Migration from old API

The legacy functions `apply_style(12)`, `figure_size()`, `FONT_SIZE`, etc.
still work.  To adopt the new system:

| Old | New |
|-----|-----|
| `apply_style(12)` | `cfg = apply_style()` |
| `figure_size(ncols=2)` | `cfg.figure_size(ncols=2)` |
| `FONT_SIZE` | `cfg.base_font` |
| Hand-picked hex colours | `qualitative_colors(n)` |
| `plt.cm.viridis` | `sequential_cmap("batlow")` |
| `"RdBu_r"` | `diverging_cmap("vik")` |
| Manual `fig.colorbar(...)` | `add_colorbar(fig, im, ax)` |
| `fig.text(0,0,"(a)")` | `add_panel_label(ax, "(a)")` |

---

## 10. Full example — two-panel figure for a paper

```python
"""Two-panel figure: dominant feature map + eigenvalue entropy."""

import numpy as np
import matplotlib.pyplot as plt
from climclusterpy.viz import (
    apply_style,
    multi_panel_map,
    scatter_on_map,
    add_colorbar,
    add_panel_labels,
    categorical_cmap,
    qualitative_colors,
    save_figure,
)

cfg = apply_style()

# --- Data loading (your code here) ---
# lons, lats, dominant_labels, entropy_values = ...

# --- Build figure ---
fig, axes = multi_panel_map(2, 1, config=cfg)

# Panel (a): categorical dominant feature
cmap, norm, lbl_map = categorical_cmap(dominant_labels, palette="tol_bright")
int_vals = np.array([lbl_map[l] for l in dominant_labels])
sc_a = axes[0].scatter(
    lons,
    lats,
    c=int_vals,
    cmap=cmap,
    norm=norm,
    s=cfg.marker_size,
    transform=__import__("cartopy.crs", fromlist=["PlateCarree"]).PlateCarree(),
    rasterized=True,
)

# Panel (b): sequential entropy
from climclusterpy.viz import sequential_cmap

sc_b = scatter_on_map(
    axes[1],
    lons,
    lats,
    entropy_values,
    sequential_cmap("lajolla"),
    vmin=0,
    vmax=4,
    config=cfg,
)
add_colorbar(fig, sc_b, axes[1], label="Entropy [bits]", config=cfg)

# --- Finish ---
add_panel_labels(axes, config=cfg)
save_figure("figure1.pdf", cfg, also_pdf=False)
```

---

*Last updated: auto-generated from `STYLE_RATIONALE.md`.*
