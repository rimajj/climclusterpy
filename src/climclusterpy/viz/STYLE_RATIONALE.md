# climclusterpy Plotting Style Rationale

Every numerical constant and design decision in the `viz` module is derived
from the literature below.  **No value is arbitrary.**  When you change a
default, update this document first.

---

## 1. Sources consulted

| Key  | Reference | What it informs |
|------|-----------|-----------------|
| **W19** | Wilke, *Fundamentals of Data Visualization*, Ch. 19 — "Common pitfalls of color use" | Qualitative palette choice, CVD safety, max. # categories |
| **W21** | Wilke, Ch. 21 — "Multi-panel figures" | Panel labels, alignment, consistent visual language |
| **W22** | Wilke, Ch. 22 — "Titles, captions, and tables" | No integrated titles in journal figures; axis labelling |
| **W24** | Wilke, Ch. 24 — "Don't go 3D / small axis labels" | Font-to-figure ratio; preview at print size |
| **W27** | Wilke, Ch. 27 — "Understanding the most commonly used image file formats" | PDF for vector, PNG for bitmap; avoid JPEG for line art |
| **R14** | Rougier, Droettboom & Bourne (2014), "Ten Simple Rules for Better Figures", *PLoS Comput Biol* 10(9):e1003833 | Rules 3 (adapt to medium), 5 (don't trust defaults), 6 (use colour effectively), 8 (avoid chartjunk) |
| **C20** | Crameri, Shephard & Heron (2020), "The misuse of colour in science communication", *Nat Commun* 11, 5444 | Perceptually uniform, CVD-safe sequential & diverging colormaps |
| **CB** | Brewer, Harrower & The Pennsylvania State University, *ColorBrewer 2.0* (https://colorbrewer2.org) | Qualitative palette limits; cartographic colour advice |
| **SP** | Garrett (2021), *SciencePlots* v2.2.1, Zenodo 10.5281/zenodo.4106649 | `science` + `no-latex` base style; font family defaults |
| **OI** | Okabe & Ito (2008), "Color Universal Design"; Wong (2011), *Nature Methods* 8, 441 | The 8-color Okabe-Ito / Wong palette |
| **BG** | Copernicus / EGU *Biogeosciences* submission guidelines (https://www.biogeosciences.net/submission.html) | Figure specs: 300 dpi, panels labelled (a)/(b), ≥ 8 cm width, sans-serif font, units in exponential notation |
| **PT** | Paul Tol, "Notes on colour schemes" (https://personal.sron.nl/~pault/) | Bright qualitative scheme (7 colours) for high-contrast categorical maps |

---

## 2. Target medium

The primary target is **Copernicus / EGU journal articles** (Biogeosciences,
ACP, HESS, etc.), printed in the two-column Copernicus LaTeX template.

| Property | Value | Source |
|----------|-------|--------|
| Single-column width | 8.3 cm ≈ 3.27 in | BG template |
| Two-column (full-page) width | 17.6 cm ≈ 6.93 in | BG template |
| Maximum figure width | 17.6 cm ≈ 6.93 in | BG |
| Figure resolution | 300 dpi | BG ("resolution of 300 dpi") |
| File format (vector) | PDF or EPS | BG, W27 |
| File format (bitmap) | PNG at 300 dpi | BG, W27 ("avoid JPEG for line art") |
| Max individual file size | 5 MB (non-PDF), 2 MB (PDF) | BG |
| Font family | sans-serif (Helvetica, Arial) | BG ("use only one font family … consider sans-serif") |

---

## 3. Font sizes

### Problem (W24, R14 Rule 5)

> "Nearly all plot libraries have poor defaults for the relative size of
> text elements" — Wilke Ch. 24.

Matplotlib's default 10 pt is tolerable at screen resolution, but when the
figure is **scaled to fit journal column width** (~3.3 in for single-column,
~6.9 in for two-column), text becomes unreadably small.  The figure must look
correct *at its final printed size*, not on a 24″ monitor.

### Design rule

**Set font sizes relative to the figure's physical width**, not as fixed
constants.  The `FigureStyle` dataclass computes sizes from `col_width`.

| Element | Size (for two-column, 6.93 in figure) | Size (for single-column, 3.27 in figure) | Source |
|---------|---------------------------------------|------------------------------------------|--------|
| Axes labels | 8 pt | 7 pt | W24 ("balanced with figure") |
| Tick labels | 7 pt | 6 pt | W24 |
| Panel labels: (a), (b) | 9 pt, bold | 8 pt, bold | W21, BG ("lower-case letters in brackets") |
| Legend entries | 7 pt | 6 pt | W24 |
| Colorbar label | 7 pt | 6 pt | W24 |
| Suptitle / figure title | **omitted** | **omitted** | W22 ("No integrated titles for journal figures — title goes in caption") |

The baseline rule:

```
base_font_pt  = round(figure_width_inches * 1.15)   # ≈ 8 pt for 6.93 in
label_font_pt = base_font_pt
tick_font_pt  = base_font_pt - 1
panel_label_pt = base_font_pt + 1
```

This ensures readability at print size (W24, R14 Rule 3).

### Why no figure title?

> "For figures in journal articles, there is no integrated figure title.
> The title is provided in the caption." — Wilke Ch. 22.

Copernicus LaTeX class generates `\caption{...}` text; duplicate integrated
titles waste ink and space (R14 Rule 8).

---

## 4. Figure dimensions

### Two-column (default for multi-panel maps)

| Layout | Width (in) | Height (in) | Rationale |
|--------|-----------|-------------|-----------|
| 2-panel Robinson | 6.93 | 2.6 | BG max width; Robinson ≈ 2:1 aspect per panel; height = 6.93 / 2 panels / 2.0 aspect ≈ 1.73 + colorbar ≈ 2.6 |
| 3-panel comparison | 6.93 | 2.8 | 3 × (6.93/3) / 1.6 (regional) + colorbar space |
| Single map | 3.27 | 2.0 | BG single-column |

### Aspect ratios (per panel)

| Projection/type | Width:Height | Source |
|-----------------|-------------|--------|
| Robinson global | 2.0 : 1 | Robinson standard |
| PlateCarree global | 2.0 : 1 | equirectangular |
| Regional map | 1.6 : 1 | typical lat/lon subset |
| Square (scatter, etc.) | 1.0 : 1 | — |
| Wide chart (line, bar) | 1.5 : 1 | R14 Rule 3 |

### Why not larger?

> "Always look at scaled-down versions of your figures … 3-5 inches width."
> — Wilke Ch. 24.

Designing at 6.93 in (the Copernicus max) ensures everything is legible at
the actual print size.  The previous 12–18 in figures only looked fine at
screen zoom — they were unreadable when scaled to column width.

---

## 5. Color

### 5a. Qualitative / categorical palettes

**Primary choice: Okabe-Ito (Wong 2011)**

```python
OKABE_ITO = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#000000",  # black
]
```

| Property | Value | Source |
|----------|-------|--------|
| CVD safe | yes | OI, W19 ("recommended for CVD") |
| Max distinguishable categories | 8 | OI; W19 ("3-5 for typical use, 8 maximum") |
| Print safe (greyscale) | partial — avoid relying on hue alone | W19 |

**Secondary choice: Paul Tol bright (7 colours)**

```python
TOL_BRIGHT = [
    "#4477AA",  # blue
    "#EE6677",  # red/rose
    "#228833",  # green
    "#CCBB44",  # yellow
    "#66CCEE",  # cyan
    "#AA3377",  # purple
    "#BBBBBB",  # grey
]
```

| Property | Value | Source |
|----------|-------|--------|
| CVD safe | yes | PT |
| Advantage over Okabe-Ito | Higher chroma → better for small point markers on map backgrounds | PT |
| Max distinguishable categories | 7 | PT |

**Decision**: Use **Tol bright** for ≤7 categories (our feature-dominance
maps have 5-7), **Okabe-Ito** when 8 are needed or for line/bar charts
where fill area is large.  Both are CVD-safe (W19, PT, OI).

**Never use**: rainbow, jet, hsv, or any palette not validated for CVD
(W19 "rainbow scales forbidden"; C20; R14 Rule 6).

### 5b. Sequential colormaps

**Primary: `batlow` (Crameri)**

| Property | Value | Source |
|----------|-------|--------|
| Perceptually uniform | yes | C20 |
| CVD safe | yes | C20, BG (recommends Crameri maps) |
| Greyscale safe | yes — monotonic lightness | C20 |
| Use case | Any single-variable map: entropy, vegetation C, elevation | C20 |

**Alternatives** (all from Crameri Scientific colour maps 8.0):

| Name | Use case |
|------|----------|
| `batlow` | Default sequential (warm → cool) |
| `lajolla` | Heat / temperature data |
| `bamako` | Secondary sequential (dark-to-light earth tones) |
| `oslo` | Greyscale-like sequential |
| `nuuk` | Cool sequential (blue → green) |

### 5c. Diverging colormaps

**Primary: `vik` (Crameri)**

| Property | Value | Source |
|----------|-------|--------|
| Perceptually uniform | yes | C20 |
| CVD safe | yes | C20 |
| Use case | Difference / anomaly maps, centred on zero | C20 |
| Midpoint colour | near-white | C20 |

**Alternatives**: `broc` (brown ↔ teal), `cork` (brown ↔ blue).

### 5d. Colormap selection logic

```
if data is categorical:
    n ≤ 7 → Tol bright
    n ≤ 8 → Okabe-Ito
    n > 8 → ERROR — redesign the visualization (W19)
elif data has natural midpoint (0, anomaly):
    → vik (diverging)
elif data is ordered/sequential:
    → batlow (default) or domain-appropriate Crameri map
```

---

## 6. Map styling

### Projection

| Map type | Projection | Source |
|----------|-----------|--------|
| Global | Robinson (`ccrs.Robinson()`) | Standard for thematic world maps; BG does not mandate but community norm |
| Regional | PlateCarree with `set_extent()` | — |

### Chrome (borders, coastlines, gridlines)

| Element | Style | Source |
|---------|-------|--------|
| Coastlines | linewidth 0.3, colour `#333333` | R14 Rule 8 (minimize non-data ink), Tufte |
| Country borders | linewidth 0.15, colour `#999999` | Keep subordinate to data |
| Gridlines | linewidth 0.15, colour `#CCCCCC`, alpha 0.4, no labels | W22 (avoid clutter) |
| Background (ocean) | off / transparent | R14 Rule 8 |

### Scatter marker size

For global maps with ~67 k cells on a 6.93 in wide figure:

```
marker_size = figure_width_inches * 0.5 ≈ 3.5 pt²
```

This keeps markers just large enough to be visible without bleeding into
neighbours at 0.5° resolution.

---

## 7. Panel labels

| Rule | Value | Source |
|------|-------|--------|
| Style | lower-case letter in parentheses: `(a)`, `(b)`, `(c)` | BG ("Labels of panels must be included with brackets around letters being lower case"), W21 |
| Font weight | bold | W21 ("labels should be visible but not overprominent") |
| Position | top-left of each axes, offset (0.02, 0.98) in axes coords | W21 (consistent position across panels) |
| Size | `base_font_pt + 1` | W21 |
| Colour | black | — |

---

## 8. Colorbars

| Rule | Value | Source |
|------|-------|--------|
| Orientation | horizontal, below the map | W22 (axes labels) |
| Width | ≤ parent axes width; shrink 0.85 | BG, R14 Rule 8 |
| Aspect | 30 (thin) | — |
| Pad | 0.04 figure-fraction below axes | — |
| Label | include variable name + unit in exponential notation (e.g. `W m⁻²`) | BG ("Units must be written exponentially") |
| Tick label size | `tick_font_pt` | W24 |

---

## 9. Legends

| Rule | Value | Source |
|------|-------|--------|
| Position | below the plot (outside axes) when > 3 entries; inside top-right when ≤ 3 | W22, BG ("legend should … appear in the figure itself") |
| Frame | thin frame (`frameon=True, edgecolor='#CCCCCC'`, linewidth 0.5) | R14 Rule 8 (minimal but present for readability) |
| Marker in legend | same symbol+size as in the plot | W19 |
| Font size | `tick_font_pt` (= `base - 1`) | W24 |

---

## 10. Axis formatting

| Rule | Value | Source |
|------|-------|--------|
| Spine style | left + bottom only (top + right off) for non-map plots | R14 Rule 8, SP `science` style |
| Grid | thin, low alpha (0.2), y-axis only for bar/box plots | R14 Rule 8 |
| Tick direction | `out` | SP `science` style |
| Number format | no excessive decimal places | R14 Rule 7 ("do not mislead") |
| Coordinate labels | `30° N`, `25° E` (degree sign + space + direction) | BG |

---

## 11. Output settings

| Setting | Value | Source |
|---------|-------|--------|
| DPI (raster) | 300 | BG ("resolution of 300 dpi") |
| DPI (screen preview) | 150 | — (faster iteration) |
| File formats | PDF (primary, vector), PNG (secondary, 300 dpi) | BG, W27 |
| `bbox_inches` | `"tight"` | — |
| `pad_inches` | 0.02 in | Minimal padding to avoid crop issues |
| Rasterized scatter | `True` (to keep PDF file size manageable for 67 k points) | W27 |

---

## 12. SciencePlots integration

The `science` + `no-latex` styles from SciencePlots (SP) provide a solid
baseline:

* serif → **override to sans-serif** (Helvetica / DejaVu Sans) per BG
* thin spines, outward ticks
* clean legend defaults

We import SciencePlots and then **selectively override** font sizes,
font family, and colour cycle to match the rules above.  This is the
correct approach: SciencePlots sets a good foundation, then we layer our
Copernicus-specific constraints on top.

---

## 13. Summary of key numerical constants

```python
# Figure widths (inches) — derived from Copernicus template
SINGLE_COL_WIDTH = 3.27  # BG
TWO_COL_WIDTH = 6.93  # BG

# DPI
DPI_PUBLICATION = 300  # BG
DPI_PREVIEW = 150  # fast iteration


# Font size computation
def _base_font(fig_width_in):
    return max(6, min(10, round(fig_width_in * 1.15)))


# Marker size for global scatter maps
def _marker_size(fig_width_in):
    return fig_width_in * 0.5


# Map chrome widths
COAST_LW = 0.3  # R14 Rule 8
BORDER_LW = 0.15
GRID_LW = 0.15
GRID_ALPHA = 0.4

# Colorbar
CBAR_SHRINK = 0.85
CBAR_ASPECT = 30
CBAR_PAD = 0.04
```

---

## 14. Anti-patterns to avoid

| Anti-pattern | Why | Source |
|--------------|-----|--------|
| Rainbow / jet colormaps | Perceptually non-uniform; hides gradients; CVD-hostile | C20, W19, R14 Rule 6 |
| > 8 qualitative colours | Indistinguishable; split into sub-panels instead | W19, CB |
| Integrated figure titles | Waste space; caption carries the title in journals | W22 |
| Fixed `figsize=(18, 12)` | Looks fine on screen, illegible at column width | W24, R14 Rule 3 |
| Default matplotlib fonts / sizes | "Do not trust the defaults" | R14 Rule 5 |
| Thick/coloured gridlines | Chartjunk; distracts from data | R14 Rule 8 |
| Oversaturated large fills | Fatiguing; use muted fills with saturated borders | W19 |
| 3-D charts for 2-D data | Misleading depth cues | R14 Rule 7 |
| JPEG for line art / maps | Compression artefacts at edges | W27, BG |

---

*Last updated: 2025-07-15.  Maintainer: J. Priesner.*
