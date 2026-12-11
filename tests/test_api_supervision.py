"""Capability 3 integration tests for the public ``compute_supervision`` API.

Exercises all three supervision sources through ``climclusterpy.compute_supervision``:
Koppen-Geiger and model-output traits (core deps) and Ecoregions2017 (``[ecoregions]``
extra, driven by a synthetic shapefile). Public-surface counterpart to example 3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climclusterpy import SupervisionResult, compute_supervision

_CANONICAL_COLS = {"cell_id", "latitude", "longitude", "cluster_label"}


def _assert_canonical(sup, expected_n_cells):
    assert isinstance(sup, SupervisionResult)
    assert _CANONICAL_COLS <= set(sup.labels.columns)
    assert len(sup.labels) == expected_n_cells
    assert sup.n_classes >= 1
    # y is the raw label column; encoded_y is contiguous 0..n_classes-1.
    assert sup.y.shape == (expected_n_cells,)
    enc = sup.encoded_y
    assert enc.shape == (expected_n_cells,)
    assert enc.min() == 0
    assert set(np.unique(enc).tolist()) == set(range(len(np.unique(enc))))


# ===== Koppen-Geiger (core deps) =====


def test_supervision_koppen_geiger(synthetic_monthly_climatology, synthetic_data):
    _datasets, registry = synthetic_data
    n_cells = len(registry.get_valid_lat_lon()[0])

    sup = compute_supervision("koppen_geiger", features=synthetic_monthly_climatology)

    assert sup.kind == "koppen_geiger"
    assert sup.labels_csv is not None
    _assert_canonical(sup, n_cells)


def test_supervision_koppen_geiger_requires_features():
    with pytest.raises(ValueError, match="requires features"):
        compute_supervision("koppen_geiger")


# ===== Model-output traits (core deps) =====


@pytest.fixture
def synthetic_traits(synthetic_data):
    """A synthetic per-cell trait table standing in for LPJmL model output."""
    _datasets, registry = synthetic_data
    lats, lons = registry.get_valid_lat_lon()
    n = len(lats)
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "cell_id": np.asarray(registry.get_valid_original_ids()),
            "latitude": np.asarray(lats),
            "longitude": np.asarray(lons),
            "vegc": np.asarray(lats) * 0.5 + rng.normal(0, 0.3, n),
            "height": np.asarray(lons) * 0.2 + rng.normal(0, 0.2, n),
            "sla": rng.normal(10, 1, n),
        }
    )


def test_supervision_output(synthetic_traits):
    n_cells = len(synthetic_traits)
    sup = compute_supervision(
        "output",
        features=synthetic_traits,
        cell_ids=synthetic_traits["cell_id"].to_numpy(),
        latitudes=synthetic_traits["latitude"].to_numpy(),
        longitudes=synthetic_traits["longitude"].to_numpy(),
        continuous_cols=["vegc", "height", "sla"],
        supervision_granularity=5,
    )

    assert sup.kind == "output"
    assert 1 <= sup.n_classes <= 5
    _assert_canonical(sup, n_cells)


def test_supervision_output_requires_continuous_cols(synthetic_traits):
    with pytest.raises(ValueError, match="continuous_cols"):
        compute_supervision(
            "output",
            features=synthetic_traits,
            cell_ids=synthetic_traits["cell_id"].to_numpy(),
            latitudes=synthetic_traits["latitude"].to_numpy(),
            longitudes=synthetic_traits["longitude"].to_numpy(),
            supervision_granularity=5,
        )


def test_supervision_unknown_kind_raises():
    with pytest.raises(ValueError, match="Unknown supervision source"):
        compute_supervision("banana")


# ===== Ecoregions2017 (needs the [ecoregions] extra) =====


@pytest.mark.geo
def test_supervision_ecoregions(synthetic_data, tmp_path):
    """Ecoregion supervision assigns cells to polygons from a (synthetic) shapefile."""
    gpd = pytest.importorskip("geopandas")
    shapely_geom = pytest.importorskip("shapely.geometry")

    _datasets, registry = synthetic_data
    lats, lons = registry.get_valid_lat_lon()
    n_cells = len(lats)

    # Two ecoregion polygons splitting the synthetic grid at its longitude midpoint,
    # each generously padded so every valid cell falls inside one of them.
    lon_mid = float(np.median(lons))
    lat_lo, lat_hi = float(min(lats)) - 5, float(max(lats)) + 5
    lon_lo, lon_hi = float(min(lons)) - 5, float(max(lons)) + 5
    west = shapely_geom.box(lon_lo, lat_lo, lon_mid, lat_hi)
    east = shapely_geom.box(lon_mid, lat_lo, lon_hi, lat_hi)
    gdf = gpd.GeoDataFrame(
        {"ECO_ID": [101, 202]},
        geometry=[west, east],
        crs="EPSG:4326",
    )
    shp = tmp_path / "synthetic_ecoregions.shp"
    gdf.to_file(shp)

    sup = compute_supervision(
        "ecoregions",
        registry=registry,
        ecoregions_shapefile=str(shp),
        output_dir=str(tmp_path),
    )

    assert sup.kind == "ecoregions"
    _assert_canonical(sup, n_cells)
    # Both padded polygons cover part of the grid, so we expect assignments.
    assert sup.n_classes == 2


# Without geopandas the missing extra is reported first (ImportError).
@pytest.mark.geo
def test_supervision_ecoregions_requires_registry_and_shapefile():
    with pytest.raises(ValueError, match=r"registry.*ecoregions_shapefile|ecoregions_shapefile"):
        compute_supervision("ecoregions")
