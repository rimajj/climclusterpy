"""The diagonal per-cell metric is the low-rank trainer with a diagonal branch.

``lmnn_mode="diagonal"`` shares the loss, the adaptive-k schedule and the margin of
``"lowrank"``; ``"local"`` and ``"enhanced"`` (a different objective) were removed.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import climclusterpy as ccp

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.lmnn

from climclusterpy.clustering.lmnn import lowrank
from climclusterpy.clustering.lmnn.local import (
    LocalWeightNetwork,
    compute_distance_matrix_local,
)
from climclusterpy.clustering.lmnn.saved import from_model, load_metric

# --------------------------------------------------------------------------------------------
# Reference implementation. Copied, unchanged except for the removal of the low-rank branches
# and the type annotations, from the research code that produced the published diagonal results
# (climclusterpy_research/tuning/biomass.py: _pairwise_sqdist, _reg_term, unified_lmnn_loss).
# --------------------------------------------------------------------------------------------


def _ref_pairwise_sqdist(x, p):
    diff = x.unsqueeze(1) - x.unsqueeze(0)  # (b, b, d)
    diff2 = diff * diff
    ti = torch.einsum("ijd,id->ij", diff2, p)
    tj = torch.einsum("ijd,jd->ij", diff2, p)
    return 0.5 * (ti + tj)


def _ref_loss(x, y, p, *, alpha, delta, k_min, k_max, beta):
    b, d = x.shape
    Dsq = _ref_pairwise_sqdist(x, p)
    same = y.unsqueeze(0) == y.unsqueeze(1)
    eye = torch.eye(b, dtype=torch.bool, device=x.device)
    same = same & ~eye
    diff = ~same & ~eye
    big = torch.finfo(Dsq.dtype).max / 4
    order = torch.argsort(Dsq.masked_fill(~same, big), dim=1)
    n_same = same.sum(dim=1)
    target_mask = torch.zeros_like(same)
    for i in range(b):
        ns = int(n_same[i].item())
        if ns == 0:
            continue
        ki = min(int(min(k_max, max(k_min, int(beta * (ns + 1))))), ns)
        target_mask[i, order[i, :ki]] = True
    pull = Dsq[target_mask].mean()
    push_total = x.new_zeros(())
    n_terms = 0
    for i in range(b):
        tgt_idx = target_mask[i].nonzero(as_tuple=True)[0]
        imp_idx = diff[i].nonzero(as_tuple=True)[0]
        if tgt_idx.numel() == 0 or imp_idx.numel() == 0:
            continue
        dt = Dsq[i, tgt_idx].unsqueeze(1)
        di = Dsq[i, imp_idx].unsqueeze(0)
        push_total = push_total + torch.clamp(delta + dt - di, min=0.0).mean()
        n_terms += 1
    push = push_total / max(n_terms, 1)
    return (1.0 - alpha) * pull + alpha * push  # regulariser is zero for the diagonal form


@pytest.fixture
def batch():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(48, 7, generator=g)
    y = torch.randint(0, 4, (48,), generator=g)
    w = torch.softmax(torch.randn(48, 7, generator=g), dim=1)  # positive, sums to one
    return x, y, w


def test_pairwise_distances_equal_the_reference(batch):
    x, _, w = batch
    ours = lowrank._pairwise_sqdist(x, w, "diagonal")
    torch.testing.assert_close(ours, _ref_pairwise_sqdist(x, w))


@pytest.mark.parametrize("delta", [0.5, 1.0, 2.5])
def test_loss_equals_the_reference(batch, delta):
    x, y, w = batch
    kw = dict(alpha=0.7, delta=delta, k_min=3, k_max=15, beta=0.005)
    ours = lowrank.local_mahalanobis_lmnn_loss(
        x, y, w, lambda_reg=1e-3, metric_type="diagonal", **kw
    )
    torch.testing.assert_close(ours, _ref_loss(x, y, w, **kw))


def test_distance_matrix_is_the_weighted_distance(batch):
    x, _, _ = batch
    model = LocalWeightNetwork(n_features=7, hidden_dims=[16, 8], dropout=0.0).eval()
    X = x.numpy()
    D = compute_distance_matrix_local(model, X, device="cpu")
    with torch.no_grad():
        w = model(x)
    diff2 = (x.unsqueeze(1) - x.unsqueeze(0)) ** 2
    dsq = 0.5 * (torch.einsum("ijd,id->ij", diff2, w) + torch.einsum("ijd,jd->ij", diff2, w))
    np.testing.assert_allclose(D, np.sqrt(dsq.numpy() + 1e-8), atol=2e-6)


# --------------------------------------------------------------------------------------------
# The mode
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 4, 120)
    X = rng.normal(size=(120, 6)) + y[:, None]
    return X, y


_FAST = {"max_epochs": 3, "patience": 2}


def test_trains_and_records_the_metric_type(toy):
    X, y = toy
    res = ccp.cluster_matrix(
        X,
        5,
        locally_weighted=True,
        supervision=y,
        lmnn_mode="diagonal",
        seed=1,
        lmnn_kwargs=_FAST,
        return_model=True,
    )
    assert isinstance(res.model, LocalWeightNetwork)
    assert res.diagnostics["metric_type"] == "diagonal"
    assert res.diagnostics["rank"] is None


def test_same_seed_same_labels(toy):
    X, y = toy
    kw = dict(locally_weighted=True, supervision=y, lmnn_mode="diagonal", lmnn_kwargs=_FAST)
    a = ccp.cluster_matrix(X, 5, seed=2, **kw)
    b = ccp.cluster_matrix(X, 5, seed=2, **kw)
    np.testing.assert_array_equal(a.labels, b.labels)


def test_rank_and_lambda_reg_are_refused(toy):
    X, y = toy
    with pytest.raises(ValueError, match="rank applies to"):
        ccp.cluster_matrix(X, 5, locally_weighted=True, supervision=y, lmnn_mode="diagonal", rank=4)
    with pytest.raises(ValueError, match="lambda_reg applies to the low-rank metric only"):
        ccp.cluster_matrix(
            X,
            5,
            locally_weighted=True,
            supervision=y,
            lmnn_mode="diagonal",
            lmnn_kwargs={"lambda_reg": 1e-3, **_FAST},
        )


def test_fixed_k_is_refused(toy):
    X, y = toy
    with pytest.raises(ValueError, match="adaptive"):
        from climclusterpy.clustering.lmnn import train_lmnn

        train_lmnn(X, y, mode="diagonal", k=3)


@pytest.mark.parametrize("mode", ["local", "enhanced"])
def test_removed_modes_raise_everywhere(toy, mode):
    X, y = toy
    from climclusterpy.clustering.lmnn import run_lmnn_clustering, train_lmnn

    match = r"removed in climclusterpy 0\.6\.0"
    with pytest.raises(ValueError, match=match):
        train_lmnn(X, y, mode=mode)
    with pytest.raises(ValueError, match=match):
        run_lmnn_clustering(X, y, 5, mode=mode)
    with pytest.raises(ValueError, match=match):
        ccp.cluster_matrix(X, 5, locally_weighted=True, supervision=y, lmnn_mode=mode)
    with pytest.raises(ValueError, match=match):
        ccp.create_clusters(climate={"t": "x.nc"}, n_clusters=3, lmnn_mode=mode)


def test_cli_explains_a_removed_mode():
    import click
    from typer.testing import CliRunner

    from climclusterpy.cli import app

    result = CliRunner().invoke(
        app, ["create-clusters", "x", "-k", "3", "--locally-weighted", "--lmnn-mode", "enhanced"]
    )
    assert result.exit_code == 2
    # typer colours its error panel when GITHUB_ACTIONS / FORCE_COLOR is set (as in CI): drop
    # the colour codes and the panel's borders and line breaks before matching.
    text = " ".join(click.unstyle(result.output).replace("│", " ").split())
    assert "removed in climclusterpy 0.6.0" in text


def test_saved_diagonal_metric_records_its_type_and_loads(toy, tmp_path):
    X, y = toy
    res = ccp.cluster_matrix(
        X,
        5,
        locally_weighted=True,
        supervision=y,
        lmnn_mode="diagonal",
        seed=1,
        lmnn_kwargs=_FAST,
        return_model=True,
    )
    folder = from_model(res.model).save(str(tmp_path / "m"))
    record = json.loads((tmp_path / "m" / "metric.json").read_text())
    assert record["metric_type"] == "diagonal"
    assert load_metric(folder).kind == "diagonal"


def test_a_diagonal_metric_saved_by_the_removed_modes_is_refused(toy, tmp_path):
    X, y = toy
    res = ccp.cluster_matrix(
        X,
        5,
        locally_weighted=True,
        supervision=y,
        lmnn_mode="diagonal",
        seed=1,
        lmnn_kwargs=_FAST,
        return_model=True,
    )
    folder = from_model(res.model).save(str(tmp_path / "old"))
    path = tmp_path / "old" / "metric.json"
    record = json.loads(path.read_text())
    del record["metric_type"]  # records of the removed modes did not have it
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=r"removed in climclusterpy 0.6.0"):
        load_metric(folder)
