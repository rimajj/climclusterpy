"""Capability 4 — the reconstruction round-trip correctness gate.

This is the scientific-correctness safety net (marker ``roundtrip``, always required):
cluster -> build an artificial-grid "model output" -> ``reconstruct_original_grid`` -> assert every
original valid cell recovers *exactly* its cluster's value and invalid cells stay NaN.
Promotes ``examples/example_4_reconstruct.py`` into an enforced test. Import-light
(numpy/pandas/xarray only).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import cluster_matrix, reconstruct_original_grid
from climclusterpy.grid import validate_reconstruction_grid


def reconstruct(model_output, registry, *, id_mapping_csv, compact_map_csv, out_dir, **kwargs):
    """One file through the public call, with the mapping files given explicitly."""
    result = reconstruct_original_grid(
        model_output,
        registry=registry,
        id_mapping_csv=id_mapping_csv,
        compact_map_csv=compact_map_csv,
        output_dir=out_dir,
        **kwargs,
    )
    return result.path


def build_artificial_grid_output(labels, registry, out_dir, n_time=3, var_attrs=None):
    """Write a synthetic cluster-grid output NetCDF + the id/row mapping CSVs.

    The artificial grid is a single latitude row with one longitude column per
    cluster; cluster ``k`` gets the distinct value ``10*cluster + t`` at time ``t``.
    ``var_attrs`` are written onto the data variable, so a caller can check which of
    them survive reconstruction.
    Returns ``(clustered_nc, id_mapping_csv, compact_map_csv, expected_value_fn)``.
    """
    labels = np.asarray(labels)
    orig_ids = np.asarray(registry.get_valid_original_ids())
    unique = sorted(set(labels.tolist()))
    col_of = {cl: k for k, cl in enumerate(unique)}
    n_clusters = len(unique)

    id_mapping = pd.DataFrame(
        {
            "original_cell_id": orig_ids,
            "new_cell_id": np.arange(len(orig_ids)),
            "cluster_index": labels,
            "cluster_label": labels,
        }
    )
    id_mapping_csv = os.path.join(out_dir, f"cluster_id_mapping_{n_clusters}.csv")
    id_mapping.to_csv(id_mapping_csv, index=False)

    compact = pd.DataFrame(
        {
            "cluster_label": unique,
            "lat_index": [0] * n_clusters,
            "cluster_index_start": [col_of[cl] for cl in unique],
            "cluster_index_end": [col_of[cl] for cl in unique],
        }
    )
    compact_map_csv = os.path.join(out_dir, f"cluster_compact_map_{n_clusters}.csv")
    compact.to_csv(compact_map_csv, index=False)

    time = np.arange(n_time)
    values = np.empty((n_time, 1, n_clusters), dtype="float32")
    for cl in unique:
        values[:, 0, col_of[cl]] = 10.0 * cl + time
    clustered = xr.Dataset(
        {"vegc": (("time", "lat", "lon"), values)},
        coords={"time": time, "lat": [0.0], "lon": np.arange(n_clusters)},
    )
    if var_attrs:
        clustered["vegc"].attrs.update(var_attrs)
    clustered_nc = os.path.join(out_dir, "vegc_clustered.nc")
    clustered.to_netcdf(clustered_nc)

    def expected(cluster_label, t):
        return 10.0 * cluster_label + t

    return clustered_nc, id_mapping_csv, compact_map_csv, expected


@pytest.mark.roundtrip
def test_reconstruction_roundtrip_recovers_every_cell(lake_data, lake_features, tmp_path):
    """Every original valid cell recovers exactly its cluster's value; invalid stay NaN."""
    _datasets, registry = lake_data
    X, _meta = lake_features

    result = cluster_matrix(X, n_clusters=6, locally_weighted=False, standardize=True)
    labels = result.labels

    clustered_nc, id_csv, compact_csv, expected = build_artificial_grid_output(
        labels, registry, str(tmp_path)
    )

    out_dir = os.path.join(str(tmp_path), "reconstructed")
    recon_path = reconstruct(
        clustered_nc,
        registry,
        id_mapping_csv=id_csv,
        compact_map_csv=compact_csv,
        out_dir=out_dir,
        kind="output",
    )
    assert recon_path == os.path.join(out_dir, "vegc_clustered_reconstructed.nc")

    recon = xr.open_dataset(recon_path)["vegc"]
    try:
        mask = registry.get_valid_mask()
        positions = np.argwhere(mask)  # row-major, aligned with labels order
        assert len(positions) == len(labels)
        n_time = recon.sizes["time"]

        # Every valid cell carries its cluster's synthetic value at every timestep.
        for k, (i, j) in enumerate(positions):
            cl = int(labels[k])
            got = recon.values[:, i, j]
            want = np.array([expected(cl, t) for t in range(n_time)], dtype="float32")
            assert np.allclose(got, want), f"cell ({i},{j}) cluster {cl}: {got} != {want}"

        # Invalid cells stay NaN (mask complement).
        invalid = ~mask
        assert invalid.any()
        assert np.isnan(recon.values[:, invalid]).all()
    finally:
        recon.close()

    # The reconstructed grid matches the original valid-cell mask.
    assert validate_reconstruction_grid(recon_path, registry, var_name="vegc")


# ===== what the reconstructed file says about itself =====


def _reconstruct_with_attrs(registry, X, tmp_path, var_attrs):
    labels = cluster_matrix(X, n_clusters=4, locally_weighted=False, standardize=True).labels
    clustered_nc, id_csv, compact_csv, _ = build_artificial_grid_output(
        labels, registry, str(tmp_path), var_attrs=var_attrs
    )
    return reconstruct(
        clustered_nc,
        registry,
        id_mapping_csv=id_csv,
        compact_map_csv=compact_csv,
        out_dir=os.path.join(str(tmp_path), "out"),
        kind="output",
    )


def test_reconstruction_carries_the_quantitys_description(lake_data, lake_features, tmp_path):
    """Units and names survive; the input's missing-value convention does not.

    Reconstruction moves values between cells and never changes what they MEAN, so a file
    that comes out of it with no units is unreadable for no reason -- measured on all 28
    reduced-grid projections in the research repo, every one of which lost ``units =
    "gC/m2"`` while being scored against a tolerance quoted in kg/m2. The second half of the
    assertion matters just as much: the reconstructed array marks non-land cells with NaN, so
    inheriting an LPJmL ``missing_value`` of -1e32 would both misdescribe it and change how
    the NaNs are written.
    """
    _datasets, registry = lake_data
    X, _meta = lake_features
    path = _reconstruct_with_attrs(
        registry,
        X,
        tmp_path,
        {
            "units": "gC/m2",
            "long_name": "vegetation carbon",
            "standard_name": "vegetation_carbon_content",
            "missing_value": np.float32(-1e32),
            "_FillValue": np.float32(-1e32),
        },
    )
    ds = xr.open_dataset(path)
    try:
        attrs = dict(ds["vegc"].attrs)
        assert attrs.get("units") == "gC/m2"
        assert attrs.get("long_name") == "vegetation carbon"
        assert attrs.get("standard_name") == "vegetation_carbon_content"
        assert "missing_value" not in attrs
        assert "_FillValue" not in attrs
        # The land mask is still expressed as NaN, not as a copied sentinel.
        invalid = ~registry.get_valid_mask()
        assert invalid.any()
        assert np.isnan(ds["vegc"].values[:, invalid]).all()
    finally:
        ds.close()


def test_reconstruction_invents_no_metadata(synthetic_data, synthetic_features, tmp_path):
    """A source with no description yields an output with none -- nothing is made up."""
    _datasets, registry = synthetic_data
    X, _meta = synthetic_features
    path = _reconstruct_with_attrs(registry, X, tmp_path, None)
    ds = xr.open_dataset(path)
    try:
        assert {
            k for k in ds["vegc"].attrs if k in ("units", "long_name", "standard_name")
        } == set()
    finally:
        ds.close()


# ===== reconstruct_original_grid() error paths (core deps) =====


def test_reconstruct_unknown_kind_raises(synthetic_data, synthetic_features, tmp_path):
    _datasets, registry = synthetic_data
    X, _meta = synthetic_features
    labels = cluster_matrix(X, n_clusters=4, locally_weighted=False, standardize=True).labels
    clustered_nc, id_csv, compact_csv, _ = build_artificial_grid_output(
        labels, registry, str(tmp_path)
    )
    with pytest.raises(ValueError, match="Unknown reconstruction kind"):
        reconstruct(
            clustered_nc,
            registry,
            id_mapping_csv=id_csv,
            compact_map_csv=compact_csv,
            out_dir=str(tmp_path),
            kind="banana",
        )


def test_reconstruct_distributed_missing_inputs_raises(
    synthetic_data, synthetic_features, tmp_path
):
    _datasets, registry = synthetic_data
    X, _meta = synthetic_features
    labels = cluster_matrix(X, n_clusters=4, locally_weighted=False, standardize=True).labels
    clustered_nc, id_csv, compact_csv, _ = build_artificial_grid_output(
        labels, registry, str(tmp_path)
    )
    with pytest.raises(ValueError, match="distributed"):
        reconstruct(
            clustered_nc,
            registry,
            id_mapping_csv=id_csv,
            compact_map_csv=compact_csv,
            out_dir=str(tmp_path),
            kind="distributed",
        )
