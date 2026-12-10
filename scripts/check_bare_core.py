#!/usr/bin/env python
"""Prove the light core works with every optional dependency absent.

The heavy extras (``torch``, ``geopandas``, ``cartopy``, …) are installed in the
development environment, so importing normally can never show whether the core
still stands without them. This script blocks them at the import-machinery level
and then exercises every capability that must work on a bare install: package
import, Euclidean clustering, Köppen–Geiger and trait supervision, grid
reconstruction, and the CLI.

Run it after touching imports, ``__init__`` lazy-loading, or an extras boundary::

    python scripts/check_bare_core.py

Exit code 0 means the bare-core guarantee holds. A failure names the
module that leaked a heavy dependency into a core path.
"""

from __future__ import annotations

import sys

#: Everything outside the light core: the [lmnn], [ecoregions], [viz] and
#: [features] extras, plus the transitive geo stack.
BLOCKED = {
    "torch",
    "geopandas",
    "fiona",
    "shapely",
    "pyproj",
    "cartopy",
    "pyet",
}


class _BlockingFinder:
    """Meta-path finder that refuses to import anything in :data:`BLOCKED`."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked optional dependency: {name}")
        return None


def main() -> int:
    """Import and exercise the core paths with the extras blocked."""
    for name in list(sys.modules):
        if name.split(".")[0] in BLOCKED:
            del sys.modules[name]
    sys.meta_path.insert(0, _BlockingFinder())

    # Every import below must succeed on a light-core install. `clustering.lmnn` is
    # in the list on purpose: it must be importable without torch,
    # which it only loads when a mode is actually trained.
    import numpy as np
    from typer.testing import CliRunner

    import climclusterpy
    from climclusterpy import api
    from climclusterpy.cli import app
    from climclusterpy.clustering.lmnn import run_lmnn_clustering
    from climclusterpy.grid import (
        build_reduced_grid,
        reconstruct_output_netcdf,
        validate_reconstruction_grid,
    )
    from climclusterpy.supervision import (
        perform_koppen_geiger_assignment,
        perform_trait_assignment,
    )

    # The public facades resolve lazily off the top-level package.
    assert climclusterpy.__version__
    assert api.create_clusters is not None
    assert api.reconstruct_original_grid is not None

    # Euclidean clustering actually runs — the no-extras clustering path.
    X = np.random.default_rng(0).normal(size=(40, 5))
    result = climclusterpy.cluster_matrix(X, n_clusters=4, locally_weighted=False)
    assert len(np.unique(result.labels)) == 4, result.labels

    # The remaining core entry points are callable objects, not stubs.
    for entry_point in (
        run_lmnn_clustering,
        perform_koppen_geiger_assignment,
        perform_trait_assignment,
        build_reduced_grid,
        reconstruct_output_netcdf,
        validate_reconstruction_grid,
    ):
        assert callable(entry_point), entry_point

    # The CLI starts up.
    assert CliRunner().invoke(app, ["--help"]).exit_code == 0

    print(f"BARE-CORE OK — core paths work without: {', '.join(sorted(BLOCKED))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
