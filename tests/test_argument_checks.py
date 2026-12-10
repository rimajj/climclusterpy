"""Arguments are checked before any input is read (finding 3.6), and arguments that cannot
have an effect are refused unless left at their default (findings 3.7, decision D6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climclusterpy import cluster_matrix, compute_supervision, create_clusters, create_regions

MISSING = "/nonexistent/climclusterpy-input"


def _cc(**kw):
    return create_clusters(MISSING, 4, output_dir="/nonexistent/out", **kw)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"lmnn_k": 5}, "lmnn_k has no effect"),
        ({"ecoregion_min_cells": 3}, "ecoregion_min_cells has no effect"),
        ({"koppen_rules": "climclusterpy-0.6"}, "koppen_rules has no effect"),
        ({"supervision_linkage": "average"}, "supervision_linkage has no effect"),
        ({"lmnn_mode": "global"}, "lmnn_mode has no effect"),
        ({"linkage_method": "wrad"}, "not a linkage method"),
        ({"n_jobs": 0}, "n_jobs"),
        ({"seed": -1}, "seed"),
        ({"seed": "abc"}, "seed"),
        ({"cell_selection": "medoid"}, "medoid"),
    ],
)
def test_euclidean_call_mistakes_are_reported_before_reading(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _cc(**kwargs)


def test_defaults_of_another_mode_are_not_refused():
    # Every argument at its default: the call gets as far as the missing input.
    with pytest.raises((FileNotFoundError, ValueError)) as err:
        _cc(ecoregion_min_cells=10, supervision_linkage="complete", include_dominant_type=True)
    assert "no effect" not in str(err.value)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"lmnn_k": 5}, ValueError, "adaptive"),
        ({"lmnn_kwargs": {"no_such_option": 1}}, TypeError, "no_such_option"),
        ({"lmnn_kwargs": {"max_iter": 5}}, ValueError, "max_iter"),
        ({"lmnn_kwargs": {"rank": 4}}, TypeError, "rank"),
        ({"supervision_granularity": 40}, ValueError, "supervision_granularity has no effect"),
        ({"ecoregion_min_cells": 3}, ValueError, "ecoregion_min_cells has no effect"),
    ],
)
def test_koppen_supervised_call_mistakes_are_reported_before_reading(kwargs, error, match):
    pytest.importorskip("torch")
    with pytest.raises(error, match=match):
        _cc(locally_weighted=True, **kwargs)


def test_global_lmnn_options_of_the_network_modes_are_refused():
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="batch_size"):
        _cc(locally_weighted=True, lmnn_mode="global", lmnn_kwargs={"batch_size": 64})


def test_train_lmnn_refuses_options_of_the_other_trainer():
    pytest.importorskip("torch")
    from climclusterpy.clustering.lmnn import train_lmnn

    X = np.random.default_rng(0).normal(size=(30, 3))
    y = np.repeat([0, 1, 2], 10)
    with pytest.raises(ValueError, match="patience"):
        train_lmnn(X, y, mode="global", patience=3)
    with pytest.raises(ValueError, match="margin"):
        train_lmnn(X, y, mode="diagonal", margin=2.0)
    with pytest.raises(ValueError, match="hidden_dims"):
        train_lmnn(X, y, mode="diagonal", hidden_dims=[8])


def test_create_regions_refuses_options_of_another_partition():
    labels = np.zeros(10, int)
    with pytest.raises(ValueError, match="cold_threshold has no effect"):
        create_regions(MISSING, labels, cold_threshold=-3.0, output_dir="/nonexistent/o")
    with pytest.raises(ValueError, match="ecoregion_min_cells has no effect"):
        create_regions(MISSING, "koppen_geiger", ecoregion_min_cells=4, output_dir="/nonexistent/o")
    with pytest.raises(ValueError, match="correlation_threshold has no effect"):
        create_regions(
            MISSING,
            labels,
            cell_selection="random",
            correlation_threshold=0.5,
            output_dir="/nonexistent/o",
        )


def test_compute_supervision_refuses_arguments_of_another_kind(tmp_path):
    with pytest.raises(
        ValueError, match="supervision_granularity has no effect for source='koppen_geiger'"
    ):
        compute_supervision("koppen_geiger", features=pd.DataFrame(), supervision_granularity=5)
    with pytest.raises(ValueError, match="koppen_rules has no effect"):
        compute_supervision("output", koppen_rules="climclusterpy-0.6")


def test_compute_supervision_unknown_kind_writes_nothing(tmp_path, monkeypatch):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(ValueError, match="Unknown supervision source"):
        compute_supervision("trait")
    assert list(tmp_path.iterdir()) == []


def test_compute_supervision_output_checks_columns_and_lengths(tmp_path):
    df = pd.DataFrame({"sla": [1.0, 2.0, 3.0], "height": [1.0, 5.0, 2.0]})
    common = {"latitudes": [0, 0, 0], "longitudes": [0, 1, 2], "supervision_granularity": 2}
    with pytest.raises(ValueError, match=r"no column\(s\) \['wooddens'\]"):
        compute_supervision(
            "output",
            features=df,
            continuous_cols=["sla", "wooddens"],
            cell_ids=[0, 1, 2],
            **common,
        )
    with pytest.raises(ValueError, match="cell_ids has 2 entries"):
        compute_supervision(
            "output", features=df, continuous_cols=["sla"], cell_ids=[0, 1], **common
        )
    # a single column name is one column, not its letters
    res = compute_supervision(
        "output",
        features=df,
        continuous_cols="sla",
        cell_ids=[0, 1, 2],
        output_dir=str(tmp_path),
        **common,
    )
    assert len(res.labels) == 3


def test_cluster_matrix_refuses_supervision_without_locally_weighted():
    X = np.random.default_rng(0).normal(size=(20, 3))
    with pytest.raises(ValueError, match="supervision has no effect"):
        cluster_matrix(X, 3, supervision=np.zeros(20))
    with pytest.raises(ValueError, match="rank, lmnn_mode have no effect"):
        cluster_matrix(X, 3, rank=4, lmnn_mode="global")
    with pytest.raises(ValueError, match="not a linkage method"):
        cluster_matrix(X, 3, linkage_method="wrad")


def test_cluster_matrix_refuses_a_metric_name_with_a_learned_distance():
    X = np.random.default_rng(0).normal(size=(20, 3))
    with pytest.raises(ValueError, match="metric has no effect"):
        cluster_matrix(X, 3, locally_weighted=True, supervision=np.zeros(20), metric="cityblock")


def test_land_mask_and_grid_together_are_refused():
    from climclusterpy import GenericInputs

    with pytest.raises(ValueError, match="not both"):
        GenericInputs(climate={"tas": "t.nc"}, land_mask="m.nc", grid="cells.csv")


def test_drop_leap_days_on_a_360_day_calendar_is_refused_early():
    import cftime
    import xarray as xr

    from climclusterpy.api import _require_convertible_calendar

    times = [cftime.Datetime360Day(2000, 1, d + 1) for d in range(30)]
    ds = xr.Dataset({"tas": (("time",), np.zeros(30))}, coords={"time": times})
    with pytest.raises(ValueError, match="360_day"):
        _require_convertible_calendar({"tas": ds}, frozenset())


def test_several_mpi_processes_are_refused(monkeypatch):
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    import climclusterpy._mpi as m

    monkeypatch.setattr(m, "mpi_world_size", lambda: 4)
    with pytest.raises(RuntimeError, match="4 MPI processes"):
        _cc()


def test_missing_cartopy_names_the_extra(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "cartopy", None)
    monkeypatch.setitem(sys.modules, "cartopy.crs", None)
    from climclusterpy.viz.style import _import_cartopy

    with pytest.raises(ImportError, match=r"climclusterpy-base\[viz\]"):
        _import_cartopy("crs")
