"""Shared pytest configuration and fixtures for the climclusterpy test suite.

The tests import the *installed* ``climclusterpy`` (install it with
``pip install -e .`` or from a wheel); nothing here puts ``src/`` on the import
path. ``tests/`` itself is importable (``pythonpath = ["tests"]`` in the pytest
settings) so the synthetic-data helpers in ``_synthetic.py`` can be shared.

Provides:

* an optional **light-core gate** -- set ``CCP_BARE_CORE=1`` to block the optional
  heavy dependencies (torch, geopandas, cartopy, ...) at import time and prove the
  core subset of the suite runs without them;
* synthetic climate+soil fixtures built entirely on core dependencies.
"""

import builtins
import os

import pytest

# --- optional in-process bare-core gate -------------------------------------
# Blocks the heavy/optional deps so the light-core capabilities can be proven to
# run without them. Installed at conftest import time (before test collection), so
# any test module that imports a blocked dep at module scope fails fast here.
_BARE_CORE_BLOCKED = frozenset(
    {
        "torch",
        "geopandas",
        "cartopy",
        "fiona",
        "shapely",
        "pyproj",
        "xclim",
        "pyet",
    }
)

if os.environ.get("CCP_BARE_CORE"):
    _real_import = builtins.__import__

    def _blocking_import(name, *args, **kwargs):
        if name.split(".")[0] in _BARE_CORE_BLOCKED:
            raise ImportError(f"[CCP_BARE_CORE] blocked heavy dependency: {name}")
        return _real_import(name, *args, **kwargs)

    builtins.__import__ = _blocking_import

# --- synthetic data fixtures -------------------------------------------------
# Built via tests/_synthetic.py so the suite is self-contained and dependency-light.
# Function-scoped: the NetCDFs are tiny (8x8x24) and rebuild deterministically
# (seed=0) in well under a second, so isolation is favoured over caching.


@pytest.fixture
def synthetic_dir(tmp_path):
    """A temp directory the synthetic builders write their NetCDFs into."""
    d = tmp_path / "synthetic"
    d.mkdir()
    return str(d)


@pytest.fixture
def synthetic_paths(synthetic_dir):
    """``DataPaths`` pointing at freshly-written synthetic climate+soil NetCDFs."""
    from _synthetic import write_synthetic_inputs

    return write_synthetic_inputs(synthetic_dir)


@pytest.fixture
def synthetic_data(synthetic_dir):
    """``(datasets, registry)`` loaded the way the package does (create_test_data)."""
    from _synthetic import load_synthetic

    _paths, datasets, registry = load_synthetic(synthetic_dir, n_cells=64)
    return datasets, registry


@pytest.fixture
def lake_dir(tmp_path):
    """Like ``synthetic_dir`` but with invalid (non-land) cells: a corner and an interior lake."""
    from _synthetic import write_synthetic_inputs

    d = tmp_path / "synthetic_lake"
    write_synthetic_inputs(d, invalid_cells=True)
    return str(d)


@pytest.fixture
def lake_data(tmp_path):
    """``(datasets, registry)`` of a grid that has invalid cells (see ``lake_dir``)."""
    from _synthetic import load_synthetic

    _paths, datasets, registry = load_synthetic(
        tmp_path / "synthetic_lake_data", n_cells=64, invalid_cells=True
    )
    assert not registry.get_valid_mask().all()
    return datasets, registry


@pytest.fixture
def lake_features(lake_data):
    """``(X, meta)`` feature matrix of the grid with invalid cells."""
    from _synthetic import feature_matrix

    datasets, registry = lake_data
    return feature_matrix(datasets, registry)


@pytest.fixture
def synthetic_features(synthetic_data):
    """``(X, meta)`` per-valid-cell feature matrix + aligned cell metadata."""
    from _synthetic import feature_matrix

    datasets, registry = synthetic_data
    return feature_matrix(datasets, registry)


@pytest.fixture
def synthetic_monthly_climatology(synthetic_data):
    """KG-supervision input frame: cell_id/lat/lon + tas_month_01..12 + pr_month_01..12."""
    from _synthetic import monthly_climatology_df

    datasets, registry = synthetic_data
    return monthly_climatology_df(datasets, registry)
