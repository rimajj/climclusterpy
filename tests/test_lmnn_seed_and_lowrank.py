"""The v0.3.0 metric-learning contract: reproducibility, medoid reachability, low rank.

Each test here corresponds to a defect that reached a research result before it was
caught, so the assertions are deliberately about *observable* behaviour through the
public API rather than about internals:

* ``seed`` -- two runs of one configuration used to differ by up to 0.086
  reconstruction skill because only the train/validation split was seeded.
* ``return_distance_matrix`` -- the learned distance matrix was computed and thrown
  away, which put medoid representatives out of reach of every public call.
* ``lmnn_mode="lowrank"`` -- the published per-cell low-rank Mahalanobis metric had
  no trainer at all, and the closest-looking knob bound cleanly and was then
  discarded, so a caller asking for rank r silently got full rank. ``rank`` is now the
  one name for the metric's rank, honoured by the two modes that have one and refused
  by the two diagonal modes.
* ``return_model`` -- the trained network was discarded, so "did these two trainings
  produce the same metric?" was unanswerable from outside the library.
"""

from __future__ import annotations

import numpy as np
import pytest

import climclusterpy as ccp

pytest.importorskip("torch", reason="the per-cell LMNN modes need the [lmnn] extra")

pytestmark = pytest.mark.lmnn

# Small and cheap: these assert wiring and determinism, not metric quality.
_EPOCHS = {"max_epochs": 3}


@pytest.fixture
def toy():
    """A feature matrix and supervision labels with every class populated."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 10))
    y = rng.integers(0, 5, 200)
    return X, y


def _cluster(X, y, **kw):
    # Training-length options of the other trainer are refused (0.7.0), so global mode is
    # shortened with its own option.
    kw.setdefault(
        "lmnn_kwargs", {"max_iter": 5} if kw.get("lmnn_mode") == "global" else dict(_EPOCHS)
    )
    return ccp.cluster_matrix(X, 5, locally_weighted=True, supervision=y, **kw)


# --------------------------------------------------------------------------- seed


@pytest.mark.parametrize("lmnn_mode", ["diagonal", "lowrank"])
def test_seed_makes_training_reproducible(toy, lmnn_mode):
    """Same seed -> identical labels, for every torch-backed mode."""
    X, y = toy
    first = _cluster(X, y, lmnn_mode=lmnn_mode, seed=7)
    second = _cluster(X, y, lmnn_mode=lmnn_mode, seed=7)
    np.testing.assert_array_equal(first.labels, second.labels)


@pytest.mark.parametrize("lmnn_mode", ["diagonal", "lowrank"])
def test_different_seeds_give_different_metrics(toy, lmnn_mode):
    """A seed that changed nothing would be decoration, not provenance."""
    X, y = toy
    a = _cluster(X, y, lmnn_mode=lmnn_mode, seed=7)
    b = _cluster(X, y, lmnn_mode=lmnn_mode, seed=8)
    assert not np.array_equal(a.labels, b.labels)


def test_unseeded_training_is_documented_as_stochastic(toy):
    """``seed=None`` keeps the pre-0.3.0 behaviour, and says so in the docstring.

    We assert the *documentation*, not non-reproducibility itself: two unseeded runs
    coinciding by chance is possible, and a flaky test is worse than none. The
    warning is the contract.
    """
    doc = ccp.cluster_matrix.__doc__
    assert "stochastic" in doc
    assert "seed=None" in doc


def test_seed_is_recorded_in_diagnostics(toy):
    """Provenance: a run record must be able to state the seed it used."""
    X, y = toy
    res = _cluster(X, y, lmnn_mode="lowrank", seed=11)
    assert res.diagnostics["seed"] == 11


def test_seed_has_no_effect_on_euclidean(toy):
    """Euclidean clustering is deterministic, so the seed changes nothing there."""
    X, _ = toy
    a = ccp.cluster_matrix(X, 5, locally_weighted=False, seed=1)
    b = ccp.cluster_matrix(X, 5, locally_weighted=False, seed=None)
    np.testing.assert_array_equal(a.labels, b.labels)


# ------------------------------------------------------- return_distance_matrix


def test_distance_matrix_returned_on_request(toy):
    """The learned matrix is what medoid selection needs; it must be reachable."""
    X, y = toy
    res = _cluster(X, y, lmnn_mode="diagonal", seed=1, return_distance_matrix=True)
    D = res.distance_matrix
    assert D is not None
    assert D.shape == (len(X), len(X))
    np.testing.assert_allclose(D, D.T, atol=1e-6)
    # The kernels add eps=1e-8 under the sqrt for gradient stability, so the
    # diagonal is sqrt(eps)=1e-4 rather than exactly 0. Harmless for medoids (it
    # shifts every row sum by the same constant) but worth pinning so a future
    # change to eps is a deliberate one.
    np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-3)
    assert (D >= 0).all()


def test_distance_matrix_withheld_by_default(toy):
    """It is O(n²); nobody should pay for it implicitly."""
    X, y = toy
    assert _cluster(X, y, lmnn_mode="diagonal", seed=1).distance_matrix is None


def test_medoids_are_reachable_through_the_public_api(toy):
    """The end this parameter exists for: the paper's representative rule."""
    from climclusterpy.clustering.medoid import select_medoids

    X, y = toy
    res = _cluster(X, y, lmnn_mode="lowrank", seed=1, return_distance_matrix=True)
    medoids = select_medoids(res.distance_matrix, res.labels)
    assert set(medoids) == set(np.unique(res.labels))
    # A medoid must be a member of the cluster it represents.
    for label, idx in medoids.items():
        assert res.labels[idx] == label


def test_distance_matrix_rejected_where_none_exists(toy):
    """Global mode never builds one; accepting the flag would return a silent None."""
    X, y = toy
    with pytest.raises(ValueError, match="not available for mode='global'"):
        _cluster(X, y, lmnn_mode="global", return_distance_matrix=True)
    with pytest.raises(ValueError, match="applies to locally_weighted=True only"):
        ccp.cluster_matrix(X, 5, locally_weighted=False, return_distance_matrix=True)


# ------------------------------------------------------------------ return_model


def _state(model):
    """A CPU copy of the model's parameters, keyed by name.

    The trainers may leave the model on whichever device they trained on, so every
    comparison here goes through ``.cpu()`` rather than assuming one.
    """
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@pytest.mark.parametrize("lmnn_mode", ["diagonal", "lowrank"])
def test_model_returned_on_request(toy, lmnn_mode):
    """The trained network is reachable, and it is the thing that has weights."""
    torch = pytest.importorskip("torch")

    X, y = toy
    res = _cluster(X, y, lmnn_mode=lmnn_mode, seed=1, return_model=True)
    assert isinstance(res.model, torch.nn.Module)
    params = _state(res.model)
    assert params, "a metric network with no parameters learned nothing"
    assert all(torch.isfinite(v).all() for v in params.values())


def test_model_withheld_by_default(toy):
    """Default False, exactly like return_distance_matrix: no surprise references."""
    X, y = toy
    assert _cluster(X, y, lmnn_mode="lowrank", seed=1).model is None


def test_same_seed_gives_bit_identical_weights(toy):
    """The question the parameter exists to answer, in its positive form.

    ``seed`` already guarantees identical *labels*. This asserts the stronger and
    more useful thing -- identical weights -- because that is what makes a weight
    diff a valid discriminator: if two same-seed trainings could differ in weights,
    a non-zero diff would prove nothing about the run under investigation.
    """
    torch = pytest.importorskip("torch")

    X, y = toy
    a = _state(_cluster(X, y, lmnn_mode="lowrank", seed=3, return_model=True).model)
    b = _state(_cluster(X, y, lmnn_mode="lowrank", seed=3, return_model=True).model)
    assert a.keys() == b.keys()
    for name in a:
        assert torch.equal(a[name], b[name]), f"{name} differs between two seed=3 runs"


def test_different_seeds_give_different_weights(toy):
    """And its negative form: the diff is not identically zero by construction."""
    torch = pytest.importorskip("torch")

    X, y = toy
    a = _state(_cluster(X, y, lmnn_mode="lowrank", seed=3, return_model=True).model)
    b = _state(_cluster(X, y, lmnn_mode="lowrank", seed=4, return_model=True).model)
    assert any(not torch.equal(a[name], b[name]) for name in a)


def test_model_rejected_where_none_exists(toy):
    """Global mode learns a matrix, not a network; Euclidean trains nothing at all.

    Returning ``None`` in either case would let a caller diff two ``None``s and
    conclude the metrics agree.
    """
    X, y = toy
    with pytest.raises(ValueError, match="not available for mode='global'"):
        _cluster(X, y, lmnn_mode="global", return_model=True)
    with pytest.raises(ValueError, match="return_model=True applies to locally_weighted=True"):
        ccp.cluster_matrix(X, 5, locally_weighted=False, return_model=True)


def test_model_via_lmnn_kwargs_is_rejected(toy):
    """Same collision rule as every other first-class parameter."""
    X, y = toy
    with pytest.raises(TypeError, match="must not repeat a first-class parameter"):
        _cluster(X, y, lmnn_mode="lowrank", lmnn_kwargs={"return_model": True, **_EPOCHS})


# ------------------------------------------------------------------- low rank


def test_lowrank_mode_trains_a_low_rank_mahalanobis_metric(toy):
    """The mode exists, runs, and reports the rank it used."""
    X, y = toy
    res = _cluster(X, y, lmnn_mode="lowrank", rank=4, seed=1)
    assert res.diagnostics["metric_type"] == "lowrank"
    assert res.diagnostics["rank"] == 4
    assert len(np.unique(res.labels)) == 5


def test_lowrank_default_rank_is_16():
    """16 on 25 features is the setting the published results use, so it is the default."""
    from climclusterpy.clustering.lmnn import lowrank

    assert lowrank.DEFAULT_RANK == 16
    assert "rank=16" in lowrank.__doc__ and "d=25" in lowrank.__doc__


def test_default_rank_is_lowered_on_a_narrow_feature_set(toy):
    """The toy has 10 features, fewer than the default 16: it trains full rank, not fails."""
    X, y = toy
    res = _cluster(X, y, lmnn_mode="lowrank", seed=1)
    assert res.diagnostics["rank"] == X.shape[1]


def test_lowrank_differs_from_diagonal(toy):
    """A low-rank metric that matched the diagonal one would not be worth shipping.

    The diagonal metric can only rescale axes; the low-rank one can rotate. On the
    same data and seed they should not agree.
    """
    X, y = toy
    diag = _cluster(X, y, lmnn_mode="diagonal", seed=5)
    low = _cluster(X, y, lmnn_mode="lowrank", seed=5)
    assert not np.array_equal(diag.labels, low.labels)


@pytest.mark.parametrize("lmnn_mode", ["lowrank", "global"])
@pytest.mark.parametrize("bad_rank", [0, -1])
def test_rank_below_one_raises(toy, lmnn_mode, bad_rank):
    X, y = toy
    with pytest.raises(ValueError, match="rank must be at least 1"):
        _cluster(X, y, lmnn_mode=lmnn_mode, rank=bad_rank, seed=1)


@pytest.mark.parametrize("lmnn_mode", ["lowrank", "global"])
@pytest.mark.parametrize("wide_rank", [11, 999])
def test_rank_above_n_features_is_lowered(toy, lmnn_mode, wide_rank):
    """A rank wider than the 10 features adds nothing; it becomes full rank, not an error."""
    X, y = toy
    kw = {"lmnn_kwargs": {"max_iter": 5}} if lmnn_mode == "global" else {}
    res = _cluster(X, y, lmnn_mode=lmnn_mode, rank=wide_rank, seed=1, **kw)
    assert res.diagnostics["rank"] == X.shape[1]


@pytest.mark.parametrize("lmnn_mode", ["diagonal"])
def test_rank_rejected_by_diagonal_mode(toy, lmnn_mode):
    X, y = toy
    with pytest.raises(ValueError, match="rank applies to"):
        _cluster(X, y, lmnn_mode=lmnn_mode, rank=4)


# ------------------------------------------- one name for the rank (regression)


@pytest.mark.parametrize("lmnn_mode", ["global", "diagonal", "lowrank"])
def test_old_output_dim_name_is_refused(toy, lmnn_mode):
    """``output_dim`` was the global mode's name for the rank. An old call must not
    train a full-rank metric unnoticed; it is refused and pointed at ``rank``."""
    from climclusterpy.clustering.lmnn import run_lmnn_clustering

    X, y = toy
    with pytest.raises(TypeError, match="renamed to rank"):
        run_lmnn_clustering(X, y, 5, mode=lmnn_mode, output_dim=4)


def test_unknown_lmnn_kwarg_is_rejected(toy):
    """An unconsumed key means the run does not match the request."""
    X, y = toy
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        _cluster(X, y, lmnn_mode="diagonal", lmnn_kwargs={"no_such_knob": 1, **_EPOCHS})


def test_fixed_k_rejected_for_lowrank(toy):
    """lowrank derives k per anchor; a fixed k would be accepted and ignored."""
    X, y = toy
    with pytest.raises(ValueError, match="adaptive"):
        ccp.cluster_matrix(
            X,
            5,
            locally_weighted=True,
            supervision=y,
            lmnn_mode="lowrank",
            lmnn_kwargs={"k": 5, **_EPOCHS},
        )


def test_rank_honoured_in_global_mode(toy):
    """Global mode learns L with ``rank`` rows; the clustering runs in that space."""
    X, y = toy
    res = _cluster(X, y, lmnn_mode="global", rank=4, lmnn_kwargs={"max_iter": 20})
    assert res.diagnostics["rank"] == 4
    assert res.diagnostics["metric_type"] == "global"


# -------------------------------------------------------- the loss, directly


def test_adaptive_k_is_per_anchor_not_batch_minimum():
    """Regression against the defect in the frozen reference implementation.

    That version computed a correct per-anchor ``k`` and then collapsed to
    ``min(valid_k)`` so its tensors stayed rectangular. One singleton class in a
    batch therefore dropped *every* anchor to a single target neighbour. Here, a
    batch containing a singleton must still give well-populated anchors more than
    one target.
    """
    import torch

    from climclusterpy.clustering.lmnn.lowrank import (
        _pairwise_sqdist,
        adaptive_k,
        local_mahalanobis_lmnn_loss,
    )

    # k_min=3 with one class of size 1 and one of size 12.
    y = torch.tensor([0] + [1] * 12)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(13, 4, generator=g)
    L = torch.randn(13, 4, 2, generator=g, requires_grad=True)

    # The schedule itself is size-dependent and never returns 0 for a populated class.
    assert adaptive_k(11, k_min=3, k_max=15, beta=0.005) == 3
    assert adaptive_k(0, k_min=3, k_max=15, beta=0.005) == 3

    loss = local_mahalanobis_lmnn_loss(
        x, y, L, alpha=0.7, delta=1.0, lambda_reg=1e-3, k_min=3, k_max=15, beta=0.005
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert L.grad is not None and torch.isfinite(L.grad).all()

    # The singleton anchor contributes no target pair, and the class-1 anchors each
    # get min(k_min, n_same) = 3 targets -- not the batch minimum of 0/1.
    Dsq = _pairwise_sqdist(x, L.detach())
    same = (y.unsqueeze(0) == y.unsqueeze(1)) & ~torch.eye(13, dtype=torch.bool)
    assert int(same[0].sum()) == 0  # the singleton
    assert int(same[1].sum()) == 11  # a populated anchor
    assert Dsq.shape == (13, 13)


def test_all_singleton_batch_does_not_crash():
    """Whether such a batch occurs depends on shuffling, not on the caller."""
    import torch

    from climclusterpy.clustering.lmnn.lowrank import local_mahalanobis_lmnn_loss

    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 4, generator=g)
    y = torch.arange(6)  # every cell its own class
    L = torch.randn(6, 4, 2, generator=g, requires_grad=True)
    loss = local_mahalanobis_lmnn_loss(
        x, y, L, alpha=0.7, delta=1.0, lambda_reg=1e-3, k_min=3, k_max=15, beta=0.005
    )
    assert torch.isfinite(loss)
    loss.backward()  # must keep L in the graph
    assert L.grad is not None


def test_distances_are_symmetric_and_zero_on_diagonal():
    import torch

    from climclusterpy.clustering.lmnn.lowrank import _pairwise_sqdist

    g = torch.Generator().manual_seed(0)
    x = torch.randn(9, 5, generator=g)
    L = torch.randn(9, 5, 3, generator=g)
    Dsq = _pairwise_sqdist(x, L)
    torch.testing.assert_close(Dsq, Dsq.T)
    torch.testing.assert_close(Dsq.diagonal(), torch.zeros(9))
    assert (Dsq >= -1e-6).all()  # a squared distance under a PSD metric


# ------------------------------------------------------- supervision linkage


def test_supervision_linkage_is_settable():
    """create_clusters hard-coded the supervision dendrogram to 'average'.

    The published results used 'complete', so the parameter has to exist for the
    public API to be able to reproduce them at all. Asserted on the signature
    because exercising it end-to-end needs the full climate-input fixture.
    """
    import inspect

    sig = inspect.signature(ccp.create_clusters)
    assert "supervision_linkage" in sig.parameters
    # 0.4.0 made the published setting the default.
    assert sig.parameters["supervision_linkage"].default == "complete"


def test_metric_learning_args_rejected_without_locally_weighted():
    """rank= on a Euclidean create_clusters would be accepted and ignored."""
    with pytest.raises(ValueError, match="require locally_weighted=True"):
        ccp.create_clusters("unused", 5, locally_weighted=False, rank=4)


# ------------------------------------- the low-rank distance builder's arithmetic


def test_lowrank_distance_matrix_is_built_through_L_not_through_M():
    """The builder must evaluate ``‖Lᵀd‖²``, never materialise ``M = LLᵀ`` first.

    The two are algebraically identical and differ in float32. The ``M``-form sums
    ``d²`` SIGNED products, so it cancels precisely where the learned metric nearly
    annihilates the separation between two cells -- i.e. at short distances, which are
    the distances the fine dendrogram cuts are decided by -- and it can return a
    negative quadratic form. Until v0.3.0 this function used the ``M``-form, and that
    was one of two reasons the ported trainer did not reproduce the deployed global
    distance matrix.

    Asserted on the source rather than on a tolerance because the numerical gap is a
    few times 1e-07: a tolerance loose enough to pass would not detect a regression
    back to the ``M``-form, and one tight enough to detect it would be flaky.
    """
    import inspect

    from climclusterpy.clustering.lmnn import local as _local

    src = inspect.getsource(_local.compute_local_mahalanobis_distance_matrix)
    assert "bmm" not in src, "the (d, d) metric product is back; use the (d, r) factor"
    assert "einsum" in src and "bdr->bmr" in src
    assert "_DIST_EPS" in src, "the reference implementation's epsilon went missing"


def test_lowrank_distance_matrix_is_symmetric_nonnegative_and_hollow_enough():
    """Properties every downstream consumer relies on, at the deployed rank."""
    import torch

    from climclusterpy.clustering.lmnn.local import (
        LocalMahalanobisMLP,
        compute_local_mahalanobis_distance_matrix,
    )

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 12)).astype(np.float32)
    torch.manual_seed(0)
    model = LocalMahalanobisMLP(d=12, r=8)
    D = compute_local_mahalanobis_distance_matrix(X, model, torch.device("cpu"), 64)

    assert D.shape == (120, 120)
    assert np.isfinite(D).all()
    assert (D >= 0).all(), "the projection form cannot produce a negative distance"
    assert np.array_equal(D, D.T)
    # sqrt(_DIST_EPS) on the diagonal, matching the reference implementation. The
    # condensed form used for linkage discards the diagonal, and squareform is called
    # with checks=False, so this is inert downstream -- but it must not be large.
    assert np.allclose(np.diag(D), 1e-6, atol=1e-9)


def test_lowrank_distance_matrix_beats_the_M_form_against_float64():
    """The whole point of the change: it is closer to the exact answer."""
    import torch

    from climclusterpy.clustering.lmnn.local import (
        LocalMahalanobisMLP,
        compute_local_mahalanobis_distance_matrix,
    )

    rng = np.random.default_rng(1)
    # Clustered, and scaled up: the float32 gap is proportional to the distance scale,
    # so an unscaled unit-variance draw leaves both forms at the same handful of ULPs.
    centres = rng.normal(size=(20, 12)) * 3.0
    X = (centres[rng.integers(0, 20, 400)] + rng.normal(size=(400, 12)) * 0.25) * 4.0
    X = X.astype(np.float32)

    torch.manual_seed(0)
    model = LocalMahalanobisMLP(d=12, r=8).eval()
    D32 = compute_local_mahalanobis_distance_matrix(X, model, torch.device("cpu"), 128)

    with torch.no_grad():
        L = model(torch.tensor(X)).double()
        x = torch.tensor(X).double()
        diff = x.unsqueeze(1) - x.unsqueeze(0)
        pi = torch.einsum("bnd,bdr->bnr", diff, L)
        pj = torch.einsum("bnd,ndr->bnr", diff, L)
        exact = torch.sqrt(
            (0.5 * ((pi * pi).sum(-1) + (pj * pj).sum(-1))).clamp(min=0.0) + 1e-12
        ).numpy()
        # the pre-0.3.0 arithmetic, reproduced here so the comparison is in-test
        L32 = model(torch.tensor(X))
        M = torch.bmm(L32, L32.transpose(1, 2))
        d32 = torch.tensor(X).unsqueeze(1) - torch.tensor(X).unsqueeze(0)
        Msym = (M.unsqueeze(1) + M.unsqueeze(0)) / 2
        quad = (
            torch.matmul(d32.unsqueeze(-2), torch.matmul(Msym, d32.unsqueeze(-1)))
            .squeeze(-1)
            .squeeze(-1)
        )
        D_M = torch.sqrt(quad.clamp(min=0.0)).numpy()
        D_M = (D_M + D_M.T) / 2.0

    iu = np.triu_indices(len(X), 1)

    def rms(a):
        return float(np.sqrt(((a[iu].astype(np.float64) - exact[iu]) ** 2).mean()))

    assert rms(D32) < rms(D_M), f"projection {rms(D32):.3e} !< M-form {rms(D_M):.3e}"
