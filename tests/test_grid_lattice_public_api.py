"""The lattice search and the grid builder are public, in ``climclusterpy.grid``.

They decide where every reduced cell physically sits: the spacing and offset set the row
count, the file size, and — through the axis step the CLM converter writes into the header —
the cell size the vegetation model reads back as ``config->resolution``. An external user
who needs to know or to check which lattice their cells landed on must be able to call them.

The behavioural assertions are deliberate. A re-export that promoted the *names* while the
search silently changed its answer would satisfy an import test and still move every cell.
"""

from __future__ import annotations

import numpy as np

import climclusterpy.grid as ccp


def test_both_symbols_are_public_in_the_grid_package():
    for name in ("calculate_grid_parameters", "create_regular_grid_from_dataset"):
        assert hasattr(ccp, name), f"{name} is not reachable as climclusterpy.grid.{name}"
        assert name in ccp.__all__, f"{name} is importable but absent from __all__"


def test_search_returns_the_documented_keys():
    lats = np.arange(-40.25, 40.25, 0.5)
    out = ccp.calculate_grid_parameters(np.sort(lats), min_spacing=0.1, tolerance=0.1)
    for key in ("d", "x0", "max_dev", "median_dev"):
        assert key in out, f"missing key {key!r}"
    assert out["d"] > 0


def test_search_lands_every_input_latitude_on_the_lattice_it_returns():
    """The contract a caller depends on: `x0 + k*d` must reproduce the inputs to `max_dev`."""
    lats = np.sort(np.arange(-55.75, 83.75, 0.5))
    out = ccp.calculate_grid_parameters(lats, min_spacing=0.1, tolerance=0.1)
    snapped = out["x0"] + np.round((lats - out["x0"]) / out["d"]) * out["d"]
    assert np.max(np.abs(snapped - lats)) <= out["max_dev"] + 1e-9


def test_search_is_deterministic():
    """Two calls on the same latitudes must give the same grid, or a rebuild moves cells."""
    lats = np.sort(np.arange(-30.25, 60.25, 0.5))
    a = ccp.calculate_grid_parameters(lats, min_spacing=0.1, tolerance=0.1)
    b = ccp.calculate_grid_parameters(lats, min_spacing=0.1, tolerance=0.1)
    assert (a["d"], a["x0"]) == (b["d"], b["x0"])


def test_min_spacing_is_the_answer_not_a_floor_on_a_regular_input():
    """Pinned because it is surprising and a caller plans file sizes around it.

    On latitudes that already lie on a regular lattice every candidate spacing fits, so the
    parsimony term decides and the search returns `min_spacing` itself — never a coarser
    grid. Measured across 26 real cluster sets; asserted here so a
    future change to the scoring cannot make that silently untrue.
    """
    lats = np.sort(np.arange(-55.75, 83.75, 0.5))
    for floor in (0.1, 0.25, 0.5):
        out = ccp.calculate_grid_parameters(lats, min_spacing=floor, tolerance=floor)
        assert np.isclose(out["d"], floor), (
            f"min_spacing={floor} returned d={out['d']}; the parsimony term should pick the floor"
        )
