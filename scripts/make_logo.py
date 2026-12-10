#!/usr/bin/env python
"""Draw the climclusterpy logo: a globe of grid cells grouped into climate clusters.

The mark is what the package does. The globe is a coarse grid of cells, each cell
belongs to one of five compact climate clusters (polar, boreal, temperate, arid,
tropical), and one cell per cluster carries a white dot: the cell the vegetation model
actually simulates for that cluster. The cells are few and large so the mark stays
legible at favicon size.

Writes, under ``docs/src/_static/``:

* ``logo.svg``           -- the mark alone (docs sidebar, favicon, README)
* ``logo-wordmark.svg``  -- the mark plus the name, for light backgrounds
* ``logo-256.png``       -- a raster of the mark for the repository avatar
  (only if ``rsvg-convert`` is on PATH)

Rerun after changing the design; the output is deterministic::

    python scripts/make_logo.py
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "src" / "_static"

# The globe, one character per cell, north at the top; "." is off the globe.
# Five compact climate clusters: P polar, B boreal, T temperate, A arid, R tropical.
MAP = """
.PPB.
TTTBB
TTRAA
RRRAA
.RRR.
"""
ROWS = MAP.split()
N = len(ROWS)  # cells per side
PITCH = 18.0  # cell pitch in SVG units
GAP = 0.12 * PITCH  # gap between cells
SIZE = N * PITCH

# Chosen to stay distinct on white and on the dark docs sidebar.
COLOURS = {
    "R": "#1E6B45",  # tropical
    "A": "#E9B949",  # arid
    "T": "#5DAA68",  # temperate
    "B": "#2A7F8E",  # boreal
    "P": "#8EC5E8",  # polar
}

# The one simulated cell per cluster, as (row, col); row 0 is the top.
REPRESENTATIVES = {(0, 1), (1, 3), (2, 1), (3, 4), (4, 2)}


def _cells() -> list[str]:
    side = PITCH - GAP
    out = []
    for row, line in enumerate(ROWS):
        for col, key in enumerate(line):
            if key == ".":
                continue
            x, y = col * PITCH + GAP / 2, row * PITCH + GAP / 2
            out.append(
                f'<rect x="{x:g}" y="{y:g}" width="{side:g}" height="{side:g}" '
                f'rx="{0.2 * side:g}" fill="{COLOURS[key]}"/>'
            )
            if (row, col) in REPRESENTATIVES:
                cx, cy = x + side / 2, y + side / 2
                out.append(
                    f'<circle cx="{cx:g}" cy="{cy:g}" r="{0.33 * side:g}" fill="#FFFFFF" '
                    f'stroke="#12324A" stroke-width="{0.11 * side:g}"/>'
                )
    return out


def mark_svg() -> str:
    body = "\n  ".join(_cells())
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE:g} {SIZE:g}" '
        f'width="{SIZE:g}" height="{SIZE:g}" role="img" aria-label="climclusterpy logo">\n'
        f"  <title>climclusterpy</title>\n  {body}\n</svg>\n"
    )


def wordmark_svg() -> str:
    body = "\n    ".join(_cells())
    width = SIZE + 18 + 330
    font = "font-family=\"'Inter','Helvetica Neue',Helvetica,Arial,sans-serif\""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:g} {SIZE:g}" '
        f'width="{width:g}" height="{SIZE:g}" role="img" aria-label="climclusterpy">\n'
        f"  <title>climclusterpy</title>\n"
        f"  <g>\n    {body}\n  </g>\n"
        f'  <text x="{SIZE + 18:g}" y="{SIZE / 2 + 14:g}" font-size="44" font-weight="700" '
        f'{font} fill="#12324A">clim<tspan fill="#2A7F8E">cluster</tspan>'
        f'<tspan font-weight="400" fill="#5C6B77">py</tspan></text>\n'
        f"</svg>\n"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logo.svg").write_text(mark_svg())
    (OUT / "logo-wordmark.svg").write_text(wordmark_svg())
    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        subprocess.run(
            [
                rsvg,
                "-w",
                "256",
                "-h",
                "256",
                "-o",
                str(OUT / "logo-256.png"),
                str(OUT / "logo.svg"),
            ],
            check=True,
        )
    print(f"wrote logo files to {OUT}")


if __name__ == "__main__":
    main()
