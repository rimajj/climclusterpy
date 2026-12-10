"""Choosing how many regions: ``column=``/``fraction=`` on create_regions, ``fraction=`` on create_clusters.

A saved deploy table holds one column per cut of a dendrogram (``cluster_k7`` ... ``cluster_k21320``)
and "1 % of the cells" used to be translated into one of them by hand, then renamed to
``cluster_label``. Pinned here: the named or nearest cut is the one used, the choice is reported,
and every ambiguous or meaningless combination is refused rather than guessed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climclusterpy import create_clusters, create_regions


@pytest.fixture
def multi_cut(synthetic_paths, synthetic_dir, tmp_path):
    base = create_clusters(
        synthetic_dir,
        n_clusters=2,
        cell_selection="random",
        seed=1,
        output_dir=str(tmp_path / "base"),
        n_jobs=1,
    )
    cells = base.labels[["cell_id"]].copy()
    n = len(cells)
    order = np.arange(n)
    for k in (2, 4, 8):
        cells[f"cluster_k{k}"] = order % k + 1
    return cells, n


def _regions(inp, tmp_path, name, partition, **kw):
    return create_regions(
        inp,
        partition,
        cell_selection="random",
        seed=1,
        n_jobs=1,
        output_dir=str(tmp_path / name),
        **kw,
    )


def test_column_names_the_cut(synthetic_dir, tmp_path, multi_cut):
    table, _ = multi_cut
    res = _regions(synthetic_dir, tmp_path, "c", table, column="cluster_k4")
    assert res.n_clusters == 4
    assert "cluster_k4" in res.diagnostics["partition_source"]


def test_column_from_a_csv(synthetic_dir, tmp_path, multi_cut):
    table, _ = multi_cut
    path = tmp_path / "deploy.csv"
    table.to_csv(path, index=False)
    assert _regions(synthetic_dir, tmp_path, "c", str(path), column="cluster_k8").n_clusters == 8


def test_fraction_takes_the_nearest_cut_and_says_so(synthetic_dir, tmp_path, multi_cut):
    table, n = multi_cut
    res = _regions(synthetic_dir, tmp_path, "f", table, fraction=4.4 / n)
    assert res.n_clusters == 4
    assert "cluster_k4" in res.diagnostics["partition_source"]
    assert "fraction=" in res.diagnostics["partition_source"]


def test_a_tie_goes_to_the_finer_cut(synthetic_dir, tmp_path, multi_cut):
    table, n = multi_cut
    assert _regions(synthetic_dir, tmp_path, "t", table, fraction=6 / n).n_clusters == 8


class TestRefusals:
    def test_several_cuts_and_no_choice(self, synthetic_dir, tmp_path, multi_cut):
        table, _ = multi_cut
        with pytest.raises(ValueError, match=r"several cuts.*column=.*fraction="):
            _regions(synthetic_dir, tmp_path, "x", table)

    def test_both_column_and_fraction(self, synthetic_dir, tmp_path, multi_cut):
        table, _ = multi_cut
        with pytest.raises(ValueError, match="not both"):
            _regions(synthetic_dir, tmp_path, "x", table, column="cluster_k4", fraction=0.1)

    def test_unknown_column(self, synthetic_dir, tmp_path, multi_cut):
        table, _ = multi_cut
        with pytest.raises(ValueError, match="no column 'cluster_k5'"):
            _regions(synthetic_dir, tmp_path, "x", table, column="cluster_k5")

    def test_column_with_a_computed_partition(self, synthetic_paths, synthetic_dir, tmp_path):
        with pytest.raises(ValueError, match="no effect on partition='koppen_geiger'"):
            _regions(synthetic_dir, tmp_path, "x", "koppen_geiger", column="cluster_k4")


class TestCreateClustersFraction:
    def test_fraction_sets_n_clusters(self, synthetic_paths, synthetic_dir, tmp_path, multi_cut):
        _, n = multi_cut
        res = create_clusters(synthetic_dir, fraction=0.1, output_dir=str(tmp_path / "f"), n_jobs=1)
        assert res.n_clusters == max(1, round(0.1 * n))
        assert res.diagnostics["fraction"] == 0.1

    @pytest.mark.parametrize("kw", [{}, {"n_clusters": 4, "fraction": 0.1}])
    def test_exactly_one_of_n_clusters_and_fraction(self, synthetic_paths, synthetic_dir, kw):
        with pytest.raises(TypeError, match=r"exactly one of n_clusters= .* and fraction="):
            create_clusters(synthetic_dir, **kw)

    def test_fraction_out_of_range(self, synthetic_paths, synthetic_dir):
        with pytest.raises(ValueError, match="fraction"):
            create_clusters(synthetic_dir, fraction=1.5)


def test_labels_table_keeps_working_unchanged(synthetic_dir, tmp_path, multi_cut):
    table, _ = multi_cut
    plain = pd.DataFrame({"cell_id": table.cell_id, "cluster_label": table.cluster_k2})
    assert _regions(synthetic_dir, tmp_path, "p", plain).n_clusters == 2
