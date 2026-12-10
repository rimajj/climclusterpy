"""Reduced grid, reconstruction and clustering fixes after the second review of 0.6.0
(partly found in an AI-assisted review)."""

import os
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import climclusterpy as ccp


@pytest.fixture
def example(tmp_path):
    return ccp.write_example_inputs(str(tmp_path / "input"))


def _rewrite(path, change):
    with xr.open_dataset(path) as ds:
        ds = change(ds.load())
    ds.to_netcdf(path)


# --- overwrite=False ---------------------------------------------------------------------


@pytest.mark.parametrize("selection", ["random", "distributed"])
def test_overwrite_false_reuses_only_files_of_an_identical_run(example, tmp_path, selection):
    kw = dict(
        climate=example.climate, n_clusters=4, output_dir=str(tmp_path / "c"),
        cell_selection=selection, npatch=4, cells_per_cluster=2 if selection == "distributed" else None,
    )  # fmt: skip
    first = ccp.create_clusters(seed=1, **kw)
    again = ccp.create_clusters(seed=1, overwrite=False, **kw)  # e.g. after an interruption
    assert again.netcdf_files == first.netcdf_files
    with pytest.raises(FileExistsError, match="not written from the cells and values of this run"):
        ccp.create_clusters(seed=2, overwrite=False, **kw)


def test_overwrite_false_reuses_static_fields_of_an_identical_run(example, tmp_path):
    """A generic static field is reused like a climate file under overwrite=False (1.4)."""
    kw = dict(
        climate=example.climate, static=example.static, n_clusters=4, cell_selection="random",
        output_dir=str(tmp_path / "s"),
    )  # fmt: skip
    first = ccp.create_clusters(seed=1, **kw)
    again = ccp.create_clusters(seed=1, overwrite=False, **kw)
    assert again.netcdf_files == first.netcdf_files
    with pytest.raises(FileExistsError, match="not written from the cells and values of this run"):
        ccp.create_clusters(seed=2, overwrite=False, **kw)


# --- distributed extraction on a (time, longitude, latitude) file -------------------------


def test_distributed_cells_are_right_for_a_transposed_file(tmp_path, monkeypatch):
    example = ccp.write_example_inputs(str(tmp_path / "in"), n_lat=6, n_lon=6)
    monkeypatch.setenv("CLIMCLUSTERPY_DIRECT_READ", "0")
    kw = dict(n_clusters=3, cell_selection="distributed", cells_per_cluster=2, npatch=4, seed=0)
    a = ccp.create_clusters(climate=example.climate, output_dir=str(tmp_path / "a"), **kw)
    turned = {}
    for name, path in example.climate.items():
        turned[name] = str(tmp_path / f"turned_{name}.nc")
        with xr.open_dataset(path) as ds:
            ds.load().transpose("time", "longitude", "latitude").to_netcdf(turned[name])
    b = ccp.create_clusters(climate=turned, output_dir=str(tmp_path / "b"), **kw)
    assert a.selected_cells["cell_id"].tolist() == b.selected_cells["cell_id"].tolist()
    for name in example.climate:
        with (
            xr.open_dataset(a.netcdf_files[name]) as fa,
            xr.open_dataset(b.netcdf_files[name]) as fb,
        ):
            np.testing.assert_array_equal(fa[name].values, fb[name].values)


# --- outputs that would overwrite each other ---------------------------------------------


def test_two_model_outputs_with_one_file_name_are_refused(example, tmp_path):
    clusters = ccp.create_clusters(
        climate=example.climate, n_clusters=3, output_dir=str(tmp_path / "c")
    )
    runs = []
    for scenario in ("ssp126", "ssp370"):
        runs.append(ccp.run_toy_model(clusters, str(tmp_path / scenario / "vegc.nc")))
    with pytest.raises(ValueError, match="would be written to the same file"):
        ccp.reconstruct_original_grid(runs, clusters=clusters, output_dir=str(tmp_path / "out"))
    assert not os.path.exists(tmp_path / "out" / "vegc_reconstructed.nc")


def test_reconstructing_the_output_folder_skips_the_saved_grid(example, tmp_path):
    clusters = ccp.create_clusters(
        climate={"temperature": example.climate["temperature"]},
        n_clusters=3,
        output_dir=str(tmp_path / "c"),
    )
    assert os.path.exists(os.path.join(clusters.output_dir, "original_grid.nc"))
    full = ccp.reconstruct_original_grid(
        clusters.output_dir, clusters=clusters, output_dir=str(tmp_path / "out")
    )
    assert len(full.files) == 1


# --- fewer clusters than asked for --------------------------------------------------------


def test_identical_cells_give_fewer_clusters_with_a_warning_and_still_reconstruct(tmp_path):
    example = ccp.write_example_inputs(str(tmp_path / "in"), n_lat=4, n_lon=6)
    for path in example.climate.values():  # every pair of neighbouring columns identical
        _rewrite(
            path,
            lambda ds: ds.isel(longitude=[0, 0, 2, 2, 4, 4]).assign_coords(longitude=ds.longitude),
        )
    with pytest.warns(UserWarning, match="clusters were asked for, but the cells form only"):
        clusters = ccp.create_clusters(
            climate=example.climate, n_clusters=20, output_dir=str(tmp_path / "c")
        )
    assert clusters.n_clusters < 20
    assert f"_{clusters.n_clusters}.csv" in clusters.labels_csv
    assert clusters.compact_map_csv is not None
    out = ccp.run_toy_model(clusters, str(tmp_path / "m.nc"))
    full = ccp.reconstruct_original_grid(out, clusters=ccp.load_clusters(clusters.output_dir))
    with xr.open_dataset(full.path) as ds:
        assert np.isfinite(ds["vegc"].values).all()


# --- grids whose coordinates are not exact in single precision ---------------------------


def test_selected_cells_have_ids_on_a_tenth_degree_grid(tmp_path):
    example = ccp.write_example_inputs(str(tmp_path / "in"))
    lat = (47.1 + 0.1 * np.arange(8)).astype("float32")
    lon = (8.3 + 0.1 * np.arange(8)).astype("float32")
    for path in example.paths.values():
        _rewrite(path, lambda ds: ds.assign_coords(latitude=lat, longitude=lon))
    clusters = ccp.create_clusters(
        climate=example.climate, static=example.static, n_clusters=5, output_dir=str(tmp_path / "c")
    )
    assert clusters.selected_cells["cell_id"].notna().all()
    assert len(clusters.slot_sources) == 5


# --- drop_leap_days and monthly data -----------------------------------------------------


def test_drop_leap_days_leaves_monthly_data_alone():
    from climclusterpy.data.calendar import drop_leap_days_from

    time = pd.date_range("2003-01-31", periods=24, freq="ME")
    ds = xr.Dataset({"v": (("time",), np.arange(24.0))}, coords={"time": time})
    assert drop_leap_days_from(ds).sizes["time"] == 24  # 2004-02-29 is a month, not a leap day


# --- small ones --------------------------------------------------------------------------


def test_correlation_filter_with_one_analysed_feature():
    from climclusterpy.features.filtering import remove_correlated_features

    df = pd.DataFrame({"cell_id": range(6), "a": np.arange(6.0), "soil_x": [0, 1, 0, 1, 0, 1]})
    out, removed, corr = remove_correlated_features(df, ["a", "soil_x"], protected_cols=["soil_x"])
    assert removed == [] and corr.shape == (1, 1) and list(out.columns) == list(df.columns)


def test_longitude_axis_may_end_at_180(tmp_path):
    example = ccp.write_example_inputs(str(tmp_path / "in"), n_lat=4, n_lon=5)
    lon = np.array([178.0, 178.5, 179.0, 179.5, 180.0])
    for path in example.climate.values():
        _rewrite(path, lambda ds: ds.assign_coords(longitude=lon))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clusters = ccp.create_clusters(
            climate=example.climate, n_clusters=10, output_dir=str(tmp_path / "c"),
            cell_selection="distributed", cells_per_cluster=1, npatch=1,
        )  # fmt: skip
    assert clusters.n_clusters == 10


@pytest.mark.lmnn
@pytest.mark.parametrize("linkage", ["ward", "centroid", "median"])
def test_euclidean_only_linkage_is_refused_with_a_per_cell_distance(linkage):
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = np.repeat([0, 1, 2], 20)
    with pytest.raises(ValueError, match="defined for Euclidean distances only"):
        ccp.cluster_matrix(
            X, 4, locally_weighted=True, supervision=y, linkage_method=linkage, lmnn_mode="lowrank"
        )


# --- region labels -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "labels", [["Af"] * 32 + ["BSh"] * 32, [-1] * 10 + [1] * 54, [1.2] * 32 + [1.7] * 32]
)
def test_region_labels_must_be_whole_numbers(example, tmp_path, labels):
    with pytest.raises(ValueError, match="region labels must be whole numbers"):
        ccp.create_regions(
            climate=example.climate, partition=np.array(labels), output_dir=str(tmp_path / "r")
        )


def test_region_table_may_be_a_path_object(example, tmp_path):
    first = ccp.create_regions(
        climate=example.climate,
        partition=np.repeat([1, 2, 3, 4], 16),
        output_dir=str(tmp_path / "a"),
    )
    from pathlib import Path

    again = ccp.create_regions(
        climate=example.climate, partition=Path(first.labels_csv), output_dir=str(tmp_path / "b")
    )
    assert again.n_clusters == 4


# --- supervision matched by cell ---------------------------------------------------------


@pytest.mark.lmnn
def test_cluster_matrix_matches_supervision_by_cell_id():
    pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    centres = rng.normal(scale=4.0, size=(3, 4))
    y = np.repeat([0, 1, 2], 30)
    features = pd.DataFrame(centres[y] + rng.normal(size=(90, 4)), columns=list("abcd"))
    features.insert(0, "cell_id", np.arange(90))
    table = pd.DataFrame({"cell_id": np.arange(90), "cluster_label": y})
    kw = dict(n_clusters=3, locally_weighted=True, lmnn_mode="lowrank", seed=0)

    def run(labels):
        sup = ccp.SupervisionResult(kind="given", labels=labels, n_classes=3)
        return ccp.cluster_matrix(features, supervision=sup, **kw).labels

    np.testing.assert_array_equal(run(table), run(table.iloc[::-1].reset_index(drop=True)))


# --- distributed reconstruction and model output of another run ---------------------------


def test_distributed_reconstruction_refuses_output_of_another_draw(example, tmp_path):
    kw = dict(
        climate=example.climate, n_clusters=4, cell_selection="distributed",
        cells_per_cluster=2, npatch=4,
    )  # fmt: skip
    one = ccp.create_clusters(seed=1, output_dir=str(tmp_path / "one"), **kw)
    two = ccp.create_clusters(seed=2, output_dir=str(tmp_path / "two"), **kw)
    assert one.selected_cells["cell_id"].tolist() != two.selected_cells["cell_id"].tolist()
    output_two = ccp.run_toy_model(two, str(tmp_path / "two.nc"))
    with pytest.raises(ValueError, match="produced on a different reduced grid"):
        ccp.reconstruct_original_grid(output_two, clusters=one, output_dir=str(tmp_path / "x"))
    full = ccp.reconstruct_original_grid(output_two, clusters=two, output_dir=str(tmp_path / "y"))
    with xr.open_dataset(full.path) as ds:
        assert np.isfinite(ds["vegc"].values).all()


def test_reconstructing_a_folder_writes_nothing_when_one_file_does_not_fit(example, tmp_path):
    """Check every input before writing any output (3.26)."""
    clusters = ccp.create_clusters(
        climate=example.climate, n_clusters=3, output_dir=str(tmp_path / "c")
    )
    model = tmp_path / "model"
    model.mkdir()
    ccp.run_toy_model(clusters, str(model / "a_vegc.nc"))
    # a file of another grid, sorted after the good one
    xr.Dataset(
        {"VegC": (("time", "lat", "lon"), np.ones((2, 3, 3), "float32"))},
        coords={"time": [0, 1], "lat": [0.0, 1.0, 2.0], "lon": [5.0, 6.0, 7.0]},
    ).to_netcdf(model / "b_other.nc")
    out = tmp_path / "rec"
    with pytest.raises(ValueError, match=r"b_other\.nc"):
        ccp.reconstruct_original_grid(str(model), clusters=clusters, output_dir=str(out))
    assert list(out.iterdir()) == []


def test_reconstruction_keeps_the_float_type_and_compresses(example, tmp_path):
    """Float32 model output gives a compressed float32 file with its global attributes (3.5)."""
    clusters = ccp.create_clusters(
        climate=example.climate, n_clusters=3, output_dir=str(tmp_path / "c")
    )
    out = ccp.run_toy_model(clusters, str(tmp_path / "m" / "vegc.nc"))
    with xr.open_dataset(out) as ds:
        src = ds.load()
    name = next(iter(src.data_vars))
    src[name] = src[name].astype("float32")
    src.attrs["source"] = "toy model"
    src.to_netcdf(tmp_path / "m" / "vegc32.nc")
    rec = ccp.reconstruct_original_grid(
        str(tmp_path / "m" / "vegc32.nc"), clusters=clusters, output_dir=str(tmp_path / "r")
    )
    with xr.open_dataset(rec.path) as ds:
        assert ds[name].dtype == np.float32
        assert ds[name].encoding.get("zlib") is True
        assert ds.attrs["source"] == "toy model"
