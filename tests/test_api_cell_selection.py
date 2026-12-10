"""The two DRAWN cell choices — ``cell_selection="random"`` and ``"distributed"`` — end to end.

Neither computes a cell_selection: ``"random"`` draws one member per cluster, ``"distributed"``
draws ``cells_per_cluster`` members and runs each with ``npatch // cells_per_cluster`` patches.
These tests pin what a user relies on:

* the drawn cells are members of their cluster, carry their OWN climate and soil, and sit at
  their own latitude on the written grid;
* one seed reproduces the same cells at any ``n_jobs`` (a shared generator across threads
  used to make that false);
* the patch arithmetic is reported, and an uneven split is refused rather than rounded;
* the round trip is exact: every original cell gets its cluster's drawn cell (random), or the
  mean / median of its cluster's drawn cells (distributed), from model output written the way
  LPJmL writes it (``lat``/``lon``, empty margins trimmed, a name nothing parses).

Synthetic 8x8 grid, core dependencies only, no external data files.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climclusterpy import (
    assert_uniform_axes,
    create_clusters,
    create_regions,
    draw_cells,
    reconstruct_original_grid,
)

_GRID_SPACING = 0.5


@pytest.fixture
def varied_soil_dir(synthetic_paths, synthetic_dir):
    """The synthetic inputs with a soil code that differs between cells, so 'whose soil' shows."""
    with xr.open_dataset(synthetic_paths.soil_code) as ds:
        soil = ds.load()
    nlat, nlon = soil["soil_code"].shape
    soil["soil_code"].values[:] = (np.arange(nlat * nlon).reshape(nlat, nlon) % 5 + 1).astype(
        "int32"
    )
    soil.to_netcdf(synthetic_paths.soil_code)
    return synthetic_dir


@pytest.fixture
def varied_soil_lake_dir(lake_dir):
    """Varied soil codes as above, on the grid with a non-land corner cell and a lake cell."""
    path = os.path.join(lake_dir, "soil_code.nc")
    with xr.open_dataset(path) as ds:
        soil = ds.load()
    land = soil["soil_code"].values > 0
    nlat, nlon = land.shape
    varied = (np.arange(nlat * nlon).reshape(nlat, nlon) % 5 + 1).astype("int32")
    soil["soil_code"].values[:] = np.where(land, varied, 0)
    os.remove(path)
    soil.to_netcdf(path)
    return lake_dir


def _source(path, var):
    with xr.open_dataset(path) as ds:
        return ds[var].load()


def _cell_positions(registry):
    orig = registry.get_original_grid()
    ids = np.asarray(orig.cell_ids)
    rows, cols = np.nonzero(ids >= 0)
    return {int(ids[i, j]): (int(i), int(j)) for i, j in zip(rows, cols)}


# --------------------------------------------------------------------------------------------
# random
# --------------------------------------------------------------------------------------------


class TestRandom:
    def _run(self, inp, tmp_path, name, **kw):
        kw.setdefault("seed", 3)
        return create_clusters(
            inp,
            n_clusters=4,
            cell_selection="random",
            npatch=25,
            output_dir=str(tmp_path / name),
            **{"n_jobs": 1, **kw},
        )

    def test_reports_the_choice_and_the_patch_count(self, varied_soil_dir, tmp_path):
        res = self._run(varied_soil_dir, tmp_path, "a")
        assert res.cell_selection == "random"
        assert res.cells_per_cluster == 1
        assert res.patches_per_cell == 25
        assert len(res.selected_cells) == 4
        with xr.open_dataset(res.netcdf_files["temperature"]) as ds:
            assert ds.attrs["cell_selection"] == "random"
            assert int(ds.attrs["patches_per_cell"]) == 25
            assert int(ds.attrs["cell_selection_seed"]) == 3

    def test_drawn_cell_is_a_member_with_its_own_climate_soil_and_latitude(
        self, varied_soil_dir, synthetic_paths, tmp_path
    ):
        res = self._run(varied_soil_dir, tmp_path, "a")
        member_of = res.labels.set_index("cell_id")["cluster_label"]
        pos = _cell_positions(res.registry)
        temp_src = _source(synthetic_paths.temperature, "temperature")
        soil_src = _source(synthetic_paths.soil_code, "soil_code")

        with xr.open_dataset(res.netcdf_files["temperature"]) as ds:
            red_t = ds.load()
        with xr.open_dataset(res.netcdf_files["soil_code"]) as ds:
            red_s = ds.load()
        label_grid = red_t["cluster_label"].values

        for row in res.selected_cells.itertuples():
            assert member_of[row.cell_id] == row.cluster_label
            i, j = pos[row.cell_id]
            rows, cols = np.nonzero(label_grid == row.cluster_label)
            assert rows.size >= 1
            r, c = rows[0], cols[0]
            # Placed at its own latitude (not the cluster's centre latitude).
            assert np.isclose(red_t["latitude"].values[r], temp_src["latitude"].values[i])
            # Carries its own climate ...
            np.testing.assert_allclose(
                red_t["temperature"].values[:, r, c], temp_src.values[:, i, j], rtol=1e-6
            )
            # ... and its own soil, not the cluster's most common one.
            assert int(red_s["soil_code"].values[r, c]) == int(soil_src.values[i, j])

    def test_one_seed_same_cells_at_any_n_jobs(self, varied_soil_dir, tmp_path):
        a = self._run(varied_soil_dir, tmp_path, "a", n_jobs=1).selected_cells
        b = self._run(varied_soil_dir, tmp_path, "b", n_jobs=4).selected_cells
        pd.testing.assert_frame_equal(a, b)

    def test_another_seed_draws_other_cells(self, varied_soil_dir, tmp_path):
        a = self._run(varied_soil_dir, tmp_path, "a", seed=3).selected_cells
        b = self._run(varied_soil_dir, tmp_path, "b", seed=4).selected_cells
        assert not a["cell_id"].equals(b["cell_id"])

    @pytest.mark.roundtrip
    def test_roundtrip_every_cell_gets_its_clusters_value(self, varied_soil_dir, tmp_path):
        res = self._run(varied_soil_dir, tmp_path, "a")
        with xr.open_dataset(res.netcdf_files["temperature"]) as ds:
            label_grid = ds["cluster_label"].load()
        values = np.where(label_grid.values >= 0, label_grid.values * 100.0, np.nan)
        out = tmp_path / "vegc_random_run.nc"
        xr.Dataset(
            {"vegc": (("time", "lat", "lon"), np.stack([values, values + 1]).astype("float32"))},
            coords={
                "time": [0, 1],
                "lat": label_grid["latitude"].values,
                "lon": label_grid["longitude"].values,
            },
        ).to_netcdf(out)

        result = reconstruct_original_grid(str(out), res)
        assert result.kind == "output"
        with xr.open_dataset(result.path) as ds:
            recon = ds["vegc"].load()
        pos = _cell_positions(res.registry)
        for cid, label in res.labels[["cell_id", "cluster_label"]].itertuples(index=False):
            i, j = pos[int(cid)]
            np.testing.assert_allclose(recon.values[:, i, j], [label * 100.0, label * 100.0 + 1])


# --------------------------------------------------------------------------------------------
# distributed
# --------------------------------------------------------------------------------------------


def _distributed(inp, tmp_path, name, *, n_clusters=4, npatch=4, cells=4, **kw):
    return create_clusters(
        inp,
        n_clusters=n_clusters,
        cell_selection="distributed",
        npatch=npatch,
        cells_per_cluster=cells,
        seed=kw.pop("seed", 11),
        output_dir=str(tmp_path / name),
        n_jobs=kw.pop("n_jobs", 1),
        **kw,
    )


class TestDistributed:
    def test_reports_the_split(self, varied_soil_dir, tmp_path):
        res = _distributed(varied_soil_dir, tmp_path, "a", npatch=8, cells=4)
        assert res.cell_selection == "distributed"
        assert res.cells_per_cluster == 4
        assert res.patches_per_cell == 2
        assert res.id_mapping_csv is None
        assert os.path.exists(res.distributed_mapping_csv)
        with xr.open_dataset(res.netcdf_files["temperature"]) as ds:
            assert ds.attrs["cell_selection"] == "distributed"
            assert int(ds.attrs["npatch_per_cluster"]) == 8
            assert int(ds.attrs["patches_per_cell"]) == 2

    def test_slots_are_members_with_their_own_climate_and_soil_at_their_own_cell(
        self, varied_soil_dir, synthetic_paths, tmp_path
    ):
        res = _distributed(varied_soil_dir, tmp_path, "a")
        mapping = pd.read_csv(res.distributed_mapping_csv)
        member_of = res.labels.set_index("cell_id")["cluster_label"]
        pos = _cell_positions(res.registry)
        temp_src = _source(synthetic_paths.temperature, "temperature")
        soil_src = _source(synthetic_paths.soil_code, "soil_code")
        red_t = _source(res.netcdf_files["temperature"], "temperature")
        red_s = _source(res.netcdf_files["soil_code"], "soil_code")

        assert (mapping.groupby("cluster_label").size() == 4).all()
        for row in mapping.itertuples():
            assert member_of[row.cell_id] == row.cluster_label
            i, j = pos[row.cell_id]
            r, c = row.grid_latitude_index, row.grid_longitude_index
            assert r == i, "a slot must keep its cell's latitude row"
            np.testing.assert_allclose(red_t.values[:, r, c], temp_src.values[:, i, j], rtol=1e-6)
            assert int(red_s.values[r, c]) == int(soil_src.values[i, j])
        # Different slots never share a grid position.
        assert not mapping.duplicated(["grid_latitude_index", "grid_longitude_index"]).any()

    def test_large_clusters_get_distinct_cells_small_ones_repeat_every_member(
        self, varied_soil_dir, tmp_path
    ):
        res = _distributed(varied_soil_dir, tmp_path, "a", n_clusters=24, npatch=4, cells=4)
        sizes = res.labels.groupby("cluster_label").size()
        assert sizes.min() < 4 <= sizes.max(), "fixture must mix small and large clusters"
        for label, chosen in res.selected_cells.groupby("cluster_label"):
            assert len(chosen) == 4
            members = set(res.labels.loc[res.labels.cluster_label == label, "cell_id"])
            if sizes[label] >= 4:
                assert chosen["cell_id"].is_unique
            else:
                counts = chosen["cell_id"].value_counts()
                assert set(counts.index) == members
                assert counts.min() >= 4 // sizes[label]
        assert res.diagnostics["n_repeated_slots"] > 0

    def test_a_full_row_extends_at_the_source_spacing(self, varied_soil_dir, tmp_path):
        """More slots in a row than it has cells: extra columns, same step, CLM-safe axes."""
        res = _distributed(varied_soil_dir, tmp_path, "a", n_clusters=24, npatch=4, cells=4)
        with xr.open_dataset(res.netcdf_files["temperature"]) as ds:
            lons = ds["longitude"].values
        assert lons.size > 8, "fixture must overflow a row"
        np.testing.assert_allclose(np.diff(lons), _GRID_SPACING)
        for path in res.cluster_files:
            steps = assert_uniform_axes(path)
            assert all(np.isclose(v, _GRID_SPACING) for v in steps.values())

    def test_the_data_variable_comes_first(self, varied_soil_dir, tmp_path):
        # cdf2clm converts the FIRST variable in a file; a coordinate there makes it refuse.
        import netCDF4

        res = _distributed(varied_soil_dir, tmp_path, "a")
        for var, path in res.netcdf_files.items():
            if var.startswith("__"):
                continue
            with netCDF4.Dataset(path) as ncf:
                assert next(iter(ncf.variables)) == var, path

    def test_lazy_climate_is_streamed_not_loaded_whole(
        self, varied_soil_dir, tmp_path, monkeypatch
    ):
        """A dask-backed variable must take the time-chunked path; loading it whole is ~35 GB a
        variable on the global grid (OOM, job 2360591). Only the streamed read slices TIME on a
        (time, latitude, longitude) array, so count those."""
        calls = {"n": 0}
        real = xr.DataArray.isel

        def counting(self, *a, **k):
            if "time" in k and isinstance(k["time"], slice) and "latitude" in self.dims:
                calls["n"] += 1
            return real(self, *a, **k)

        monkeypatch.setattr(xr.DataArray, "isel", counting)
        _distributed(varied_soil_dir, tmp_path, "a", preload_climate=False)
        assert calls["n"] > 0

    def test_one_seed_same_cells(self, varied_soil_dir, tmp_path):
        a = _distributed(varied_soil_dir, tmp_path, "a", n_jobs=1).selected_cells
        b = _distributed(varied_soil_dir, tmp_path, "b", n_jobs=4).selected_cells
        pd.testing.assert_frame_equal(a, b)
        c = _distributed(varied_soil_dir, tmp_path, "c", seed=12).selected_cells
        assert not a["cell_id"].equals(c["cell_id"])

    @pytest.mark.roundtrip
    @pytest.mark.parametrize("aggregate", ["mean", "median"])
    def test_roundtrip_every_cell_gets_the_combined_value(
        self, varied_soil_lake_dir, tmp_path, aggregate
    ):
        res = _distributed(varied_soil_lake_dir, tmp_path, "a", n_clusters=6, npatch=6, cells=3)
        mapping = pd.read_csv(res.distributed_mapping_csv)
        with xr.open_dataset(res.netcdf_files["temperature"]) as ds:
            lats, lons = ds["latitude"].values, ds["longitude"].values

        # A distinct, skewed value per SLOT (so mean != median and repeats differ), two steps.
        n_time = 2
        grid = np.full((n_time, lats.size, lons.size), -1e32, dtype="float32")
        slot_value = {}
        for row in mapping.itertuples():
            v = 1000.0 * row.cluster_label + row.cell_id + (row.cell_index % 3) ** 3
            slot_value[row.cell_index] = v
            for t in range(n_time):
                grid[t, row.grid_latitude_index, row.grid_longitude_index] = v + t
        # LPJmL-style: lat/lon names, empty margins trimmed, an arbitrary file name.
        r0, r1 = mapping.grid_latitude_index.min(), mapping.grid_latitude_index.max() + 1
        c0, c1 = mapping.grid_longitude_index.min(), mapping.grid_longitude_index.max() + 1
        out = tmp_path / "vegc.nc"
        xr.Dataset(
            {"vegc": (("time", "lat", "lon"), grid[:, r0:r1, c0:c1], {"units": "gC/m2"})},
            coords={"time": np.arange(n_time), "lat": lats[r0:r1], "lon": lons[c0:c1]},
        ).to_netcdf(out)

        result = reconstruct_original_grid(str(out), res, aggregate=aggregate)
        assert result.kind == "distributed"
        with xr.open_dataset(result.path) as ds:
            recon = ds["vegc"].load()
        assert recon.attrs["units"] == "gC/m2"

        reducer = np.mean if aggregate == "mean" else np.median
        expected = {
            label: reducer([slot_value[k] for k in grp.cell_index])
            for label, grp in mapping.groupby("cluster_label")
        }
        pos = _cell_positions(res.registry)
        mask = res.registry.get_valid_mask()
        for cid, label in res.labels[["cell_id", "cluster_label"]].itertuples(index=False):
            i, j = pos[int(cid)]
            np.testing.assert_allclose(
                recon.values[:, i, j], [expected[label] + t for t in range(n_time)], rtol=1e-6
            )
        assert (~mask).any()
        assert np.isnan(recon.values[:, ~mask]).all()


# --------------------------------------------------------------------------------------------
# create_regions gets the same choices; the refusals
# --------------------------------------------------------------------------------------------


def test_create_regions_offers_both_draws(varied_soil_dir, tmp_path):
    partition = np.arange(64) // 16
    rnd = create_regions(
        varied_soil_dir,
        partition,
        cell_selection="random",
        seed=5,
        output_dir=str(tmp_path / "r"),
        n_jobs=1,
    )
    assert rnd.cell_selection == "random" and len(rnd.selected_cells) == 4
    dist = create_regions(
        varied_soil_dir,
        partition,
        cell_selection="distributed",
        npatch=10,
        cells_per_cluster=5,
        seed=5,
        output_dir=str(tmp_path / "d"),
        n_jobs=1,
    )
    assert dist.patches_per_cell == 2 and len(dist.selected_cells) == 20


def test_create_regions_draws_without_building_features(varied_soil_dir, tmp_path, monkeypatch):
    """A drawn choice summarises nothing, so the feature table -- the costly step -- is skipped."""
    import climclusterpy.features.assemble as assemble

    def _refuse(*_a, **_k):
        raise AssertionError("build_feature_table must not run for a drawn cell choice")

    monkeypatch.setattr(assemble, "build_feature_table", _refuse)
    res = create_regions(
        varied_soil_dir,
        np.arange(64) // 16,
        cell_selection="distributed",
        npatch=4,
        cells_per_cluster=4,
        seed=5,
        output_dir=str(tmp_path / "d"),
        n_jobs=1,
    )
    assert res.diagnostics["feature_table_built"] is False
    assert res.feature_columns == []
    assert len(res.selected_cells) == 16


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"cell_selection": "distributed", "npatch": 25, "cells_per_cluster": 4}, "evenly"),
        ({"cell_selection": "distributed", "npatch": 25}, "needs cells_per_cluster"),
        ({"cell_selection": "random", "cells_per_cluster": 5}, "only applies"),
        (
            {"cell_selection": "distributed", "npatch": 4, "cells_per_cluster": 2, "n_repeat": 2},
            "n_repeat",
        ),
        ({"cell_selection": "typo"}, "'random' or 'distributed'"),
    ],
)
def test_refusals_say_why(synthetic_paths, synthetic_dir, tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        create_clusters(synthetic_dir, n_clusters=4, output_dir=str(tmp_path / "x"), **kwargs)


def test_median_is_refused_for_one_cell_per_cluster(synthetic_paths, synthetic_dir, tmp_path):
    res = create_clusters(
        synthetic_dir,
        n_clusters=4,
        cell_selection="random",
        seed=1,
        output_dir=str(tmp_path / "a"),
        n_jobs=1,
    )
    with pytest.raises(ValueError, match="nothing to combine"):
        reconstruct_original_grid(res.netcdf_files["temperature"], res, aggregate="median")


# --------------------------------------------------------------------------------------------
# draw_cells -- the draw alone, with no grid built
# --------------------------------------------------------------------------------------------


class TestDrawCells:
    """``draw_cells`` must pick exactly the cells a build picks, or emulating a choice on
    existing model output measures a different draw from the one a user would run."""

    _KEY = ("cluster_label", "cell_id", "slot")

    def test_random_matches_the_build(self, varied_soil_dir, tmp_path):
        res = TestRandom()._run(varied_soil_dir, tmp_path, "a", seed=5)
        drawn = draw_cells(pd.read_csv(res.labels_csv), "random", seed=5)
        pd.testing.assert_frame_equal(
            drawn[list(self._KEY)].reset_index(drop=True),
            res.selected_cells[list(self._KEY)].reset_index(drop=True),
            check_dtype=False,
        )
        assert not drawn["is_repeated"].any()

    @pytest.mark.parametrize("cells", [4, 20])
    def test_distributed_matches_the_build(self, varied_soil_dir, tmp_path, cells):
        # 20 cells in clusters of ~16 members exercises the repeat rule too
        res = _distributed(varied_soil_dir, tmp_path, "a", npatch=cells, cells=cells, seed=13)
        drawn = draw_cells(
            pd.read_csv(res.labels_csv), "distributed", cells_per_cluster=cells, seed=13
        )
        got = drawn[list(self._KEY)].sort_values(list(self._KEY)).reset_index(drop=True)
        want = (
            res.selected_cells[list(self._KEY)].sort_values(list(self._KEY)).reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(got, want, check_dtype=False)
        assert (drawn.groupby("cluster_label").size() == cells).all()
        member_of = res.labels.set_index("cell_id")["cluster_label"]
        assert (member_of.loc[drawn["cell_id"]].to_numpy() == drawn["cluster_label"]).all()

    def test_repeats_every_member_of_a_small_cluster(self):
        labels = pd.DataFrame(
            {
                "cell_id": [0, 1, 2, 3, 4],
                "cluster_label": [1, 1, 2, 2, 2],
                "latitude": [0.0] * 5,
                "longitude": [0.0, 0.5, 1.0, 1.5, 2.0],
            }
        )
        drawn = draw_cells(labels, "distributed", cells_per_cluster=5, seed=0)
        counts = drawn.groupby("cluster_label")["cell_id"].value_counts()
        # 5 slots over 2 members: each at least twice; over 3 members: each at least once
        assert counts.loc[1].min() == 2 and counts.loc[1].sum() == 5
        assert counts.loc[2].min() >= 1 and counts.loc[2].sum() == 5
        assert drawn["is_repeated"].all()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"cell_selection": "medoid"}, "computed, not drawn"),
            ({"cell_selection": "distributed"}, "cells_per_cluster"),
            ({"cell_selection": "random", "cells_per_cluster": 3}, "one cell per cluster"),
        ],
    )
    def test_refusals_say_why(self, kwargs, match):
        labels = pd.DataFrame(
            {"cell_id": [0], "cluster_label": [1], "latitude": [0.0], "longitude": [0.0]}
        )
        with pytest.raises(ValueError, match=match):
            draw_cells(labels, **kwargs)


class TestDeprecatedRepresentativeAlias:
    """``representative=`` still works for one release, with a DeprecationWarning."""

    def test_draw_cells_accepts_old_name_and_warns(self):
        labels = pd.DataFrame(
            {
                "cell_id": range(6),
                "cluster_label": [0, 0, 0, 1, 1, 1],
                "latitude": np.arange(6.0),
                "longitude": 0.0,
            }
        )
        new = draw_cells(labels, cell_selection="random", seed=3)
        with pytest.warns(DeprecationWarning, match="cell_selection"):
            old = draw_cells(labels, representative="random", seed=3)
        pd.testing.assert_frame_equal(new, old)

    def test_both_names_is_an_error(self):
        labels = pd.DataFrame(
            {
                "cell_id": range(4),
                "cluster_label": [0, 0, 1, 1],
                "latitude": np.arange(4.0),
                "longitude": 0.0,
            }
        )
        with pytest.raises(TypeError, match="both cell_selection"):
            draw_cells(labels, cell_selection="random", representative="random")

    def test_result_attribute_is_deprecated(self, varied_soil_dir, tmp_path):
        res = create_clusters(
            varied_soil_dir,
            n_clusters=4,
            cell_selection="random",
            npatch=25,
            n_jobs=1,
            output_dir=str(tmp_path),
        )
        with pytest.warns(DeprecationWarning):
            assert res.representative == res.cell_selection == "random"
