"""``candidate_cells=``: restrict which cells may be chosen to stand for a cluster.

A cell with almost no land (or any other property the clustering does not see) can be the
member nearest its cluster's mean. The option keeps such cells from being simulated for
the others, without removing them from the grid: they still belong to their cluster and
are reconstructed.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from climclusterpy import create_clusters, create_regions
from climclusterpy.clustering.medoid import select_medoids


def _build(synthetic_dir, tmp_path, name, **kw):
    return create_clusters(
        synthetic_dir, n_clusters=6, output_dir=str(tmp_path / name), n_jobs=1, **kw
    )


def _chosen(result):
    return set(result.selected_cells["cell_id"].astype(int))


@pytest.mark.parametrize(
    ("cell_selection", "extra"),
    [
        ("centroid", {}),
        ("random", {"seed": 1}),
        ("distributed", {"seed": 1, "npatch": 4, "cells_per_cluster": 2}),
    ],
)
def test_excluded_cells_are_never_chosen_but_stay_in_their_cluster(
    synthetic_paths, synthetic_dir, tmp_path, cell_selection, extra
):
    free = _build(synthetic_dir, tmp_path, "free", cell_selection=cell_selection, **extra)
    n_cells = len(free.labels)
    # Exclude exactly the cells the unrestricted run chose.
    candidates = np.ones(n_cells, dtype=bool)
    candidates[sorted(_chosen(free))] = False
    limited = _build(
        synthetic_dir,
        tmp_path,
        "limited",
        cell_selection=cell_selection,
        candidate_cells=candidates,
        **extra,
    )
    assert not (_chosen(limited) & _chosen(free))
    # The clustering itself is untouched: same labels for every cell.
    np.testing.assert_array_equal(
        limited.labels["cluster_label"].to_numpy(), free.labels["cluster_label"].to_numpy()
    )
    info = limited.diagnostics["candidate_cells"]
    assert info["n_excluded"] == len(_chosen(free))
    assert info["n_clusters_without_candidate"] == 0


def test_all_true_candidates_change_nothing(synthetic_paths, synthetic_dir, tmp_path):
    free = _build(synthetic_dir, tmp_path, "free")
    same = _build(
        synthetic_dir, tmp_path, "same", candidate_cells=np.ones(len(free.labels), dtype=bool)
    )
    assert free.selected_cells.equals(same.selected_cells)


def test_candidates_as_a_field_on_the_input_grid(synthetic_paths, synthetic_dir, tmp_path):
    with xr.open_dataset(synthetic_paths.soil_code) as ds:
        landfrac = xr.ones_like(ds["soil_code"], dtype=float)
    free = _build(synthetic_dir, tmp_path, "free")
    for row in free.selected_cells.itertuples():
        landfrac.loc[{"latitude": row.latitude, "longitude": row.longitude}] = 0.01
    limited = _build(synthetic_dir, tmp_path, "limited", candidate_cells=landfrac >= 0.05)
    assert not (_chosen(limited) & _chosen(free))


def test_a_cluster_without_candidates_falls_back_with_a_warning(
    synthetic_paths, synthetic_dir, tmp_path
):
    free = _build(synthetic_dir, tmp_path, "free")
    label = int(free.labels["cluster_label"].iloc[0])
    candidates = (free.labels["cluster_label"] != label).to_numpy()
    with pytest.warns(UserWarning, match="contain no candidate cell"):
        limited = _build(synthetic_dir, tmp_path, "limited", candidate_cells=candidates)
    assert limited.diagnostics["candidate_cells"]["n_clusters_without_candidate"] == 1
    assert free.selected_cells.equals(limited.selected_cells)


def test_bad_candidates_are_refused(synthetic_paths, synthetic_dir, tmp_path):
    with pytest.raises(ValueError, match="per cell in cell_id order"):
        _build(synthetic_dir, tmp_path, "a", candidate_cells=np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="allows no cell"):
        _build(synthetic_dir, tmp_path, "b", candidate_cells=np.zeros(64, dtype=bool))


def test_medoids_respect_candidates():
    D = np.array([[0.0, 1.0, 9.0], [1.0, 0.0, 8.0], [9.0, 8.0, 0.0]])
    labels = np.array([1, 1, 1])
    assert select_medoids(D, labels) == {1: 1}
    assert select_medoids(D, labels, np.array([True, False, True])) == {1: 0}
    assert select_medoids(D, labels, np.array([False, False, False])) == {1: 1}


def test_create_regions_medoid_respects_candidates(synthetic_paths, synthetic_dir, tmp_path):
    kw = dict(cell_selection="medoid", n_jobs=1)
    free = create_regions(synthetic_dir, "koppen_geiger", output_dir=str(tmp_path / "f"), **kw)
    candidates = np.ones(len(free.labels), dtype=bool)
    candidates[sorted(_chosen(free))] = False
    if not candidates.any():
        pytest.skip("every cell is its own region on this grid")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # single-cell regions fall back
        limited = create_regions(
            synthetic_dir,
            "koppen_geiger",
            output_dir=str(tmp_path / "l"),
            candidate_cells=candidates,
            **kw,
        )
    sizes = free.labels.groupby("cluster_label").size()
    for row in limited.selected_cells.itertuples():
        if sizes[row.cluster_label] > 1:
            assert candidates[int(row.cell_id)]
