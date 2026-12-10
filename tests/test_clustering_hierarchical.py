"""Euclidean hierarchical clustering: the four input routes, the dendrogram cache and the
label CSV it writes, on a 3 x 4 grid with two cells outside the land mask.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.cluster.hierarchy import linkage as scipy_linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import StandardScaler

from climclusterpy.clustering import (
    compute_dendrogram,
    hierarchical,
    perform_hierarchical_clustering,
    process_cluster_labels,
    stack_feature_arrays,
)
from climclusterpy.clustering.hierarchical import calculate_temporal_means
from climclusterpy.data import DataRegistry

LATS = np.array([10.25, 20.25, 30.25])
LONS = np.array([0.25, 1.25, 2.25, 3.25])
INVALID = [(0, 0), (2, 3)]  # (lat index, lon index) of the two sea cells
N_MONTHS = 24


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _soil_dataset() -> xr.Dataset:
    soil = np.ones((LATS.size, LONS.size))
    for i, j in INVALID:
        soil[i, j] = np.nan
    return xr.Dataset(
        {"soil_code": (("latitude", "longitude"), soil)},
        coords={"latitude": LATS, "longitude": LONS},
    )


@pytest.fixture
def registry() -> DataRegistry:
    return DataRegistry.from_soil_code(_soil_dataset())


def _valid_lon_index(registry) -> np.ndarray:
    _lat, lon = registry.get_valid_lat_lon()
    return np.searchsorted(LONS, lon)


def _two_group_features(registry, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Features with two obvious groups: the western and the eastern half of the grid."""
    group = (_valid_lon_index(registry) >= 2).astype(int)
    rng = np.random.default_rng(seed)
    X = group[:, None] * 10.0 + rng.normal(0, 0.1, (group.size, 3))
    return X, group


def _same_partition(a, b) -> bool:
    """True when two labelings group the cells identically (label names may differ)."""
    pairs = set(zip(np.asarray(a).tolist(), np.asarray(b).tolist(), strict=True))
    return len(pairs) == len(set(a)) == len(set(b))


def _climate_datasets(with_humid: bool = False) -> dict[str, xr.Dataset]:
    """Raw monthly climate on the test grid; the eastern half is much warmer and wetter."""
    lon_offset = np.where(np.arange(LONS.size) >= 2, 10.0, 0.0)[None, None, :]
    season = np.sin(2 * np.pi * (np.arange(N_MONTHS) % 12) / 12)[:, None, None]
    rng = np.random.default_rng(1)

    def field(name, base):
        data = base + lon_offset + season + rng.normal(0, 0.05, (N_MONTHS, LATS.size, LONS.size))
        return xr.Dataset(
            {name: (("time", "latitude", "longitude"), data)},
            coords={"time": np.arange(N_MONTHS), "latitude": LATS, "longitude": LONS},
        )

    names = ["precipitation", "temperature", "short_wave_radiation", "long_wave_radiation"]
    if with_humid:
        names.append("humid")
    datasets = {name: field(name, 50.0 * k) for k, name in enumerate(names, start=1)}
    datasets["soil_code"] = _soil_dataset()
    datasets["soil_depth"] = xr.Dataset(
        {"soil_depth": (("latitude", "longitude"), np.full((LATS.size, LONS.size), 0.5))},
        coords={"latitude": LATS, "longitude": LONS},
    )
    return datasets


@pytest.fixture
def linkage_calls(monkeypatch):
    """Record every linkage the module computes (it still computes it for real)."""
    calls = []

    def spy(y, *args, **kwargs):
        calls.append(np.array(y, copy=True))
        return scipy_linkage(y, *args, **kwargs)

    monkeypatch.setattr(hierarchical, "linkage", spy)
    return calls


# ---------------------------------------------------------------------------
# calculate_temporal_means
# ---------------------------------------------------------------------------


def _counting_series(time) -> xr.DataArray:
    """Value = time index + 100 * latitude index, so every mean is easy to predict."""
    n = len(time)
    data = np.arange(n)[None, None, :] + 100.0 * np.arange(2)[:, None, None] + np.zeros((2, 2, n))
    return xr.DataArray(
        data,
        dims=("latitude", "longitude", "time"),
        coords={"latitude": [0.0, 1.0], "longitude": [5.0, 6.0], "time": time},
    )


def test_monthly_means_keep_every_year_and_month():
    out = calculate_temporal_means(_counting_series(np.arange(N_MONTHS)), aggregation="monthly")
    assert out.dims == ("latitude", "longitude", "year", "month")
    assert out.sizes == {"latitude": 2, "longitude": 2, "year": 2, "month": 12}
    # integer time steps are read as months from January 2000: step 14 is March 2001
    assert out.sel(year=2001, month=3).values[1, 0] == pytest.approx(114.0)
    assert out.sel(year=2000, month=1).values[0, 1] == pytest.approx(0.0)


def test_yearly_means_average_the_twelve_months():
    out = calculate_temporal_means(_counting_series(np.arange(N_MONTHS)), aggregation="yearly")
    assert out.dims == ("latitude", "longitude", "year")
    np.testing.assert_allclose(out.values[0, 0], [5.5, 17.5])
    np.testing.assert_allclose(out.values[1, 1], [105.5, 117.5])


def test_seasonal_means_average_three_month_blocks():
    out = calculate_temporal_means(_counting_series(np.arange(12)), aggregation="seasonal")
    np.testing.assert_allclose(out.values[0, 0, 0], [1.0, 4.0, 7.0, 10.0])


def test_a_date_time_axis_is_used_as_given():
    time = pd.date_range("1990-01-01", periods=N_MONTHS, freq="MS")
    out = calculate_temporal_means(_counting_series(time), aggregation="yearly")
    assert out["year"].values.tolist() == [1990, 1991]


def test_a_cftime_axis_is_used_as_given():
    pytest.importorskip("cftime")
    time = xr.date_range("1850-01-01", periods=12, freq="MS", calendar="noleap", use_cftime=True)
    out = calculate_temporal_means(_counting_series(time), aggregation="yearly")
    assert out["year"].values.tolist() == [1850]
    assert out.values[0, 0, 0] == pytest.approx(5.5)


def test_time_first_input_comes_back_latitude_longitude_first():
    da = _counting_series(np.arange(12)).transpose("time", "longitude", "latitude")
    out = calculate_temporal_means(da, aggregation="yearly")
    assert out.dims == ("latitude", "longitude", "year")
    assert out.values[1, 0, 0] == pytest.approx(105.5)


def test_unknown_aggregation_is_rejected():
    with pytest.raises(ValueError, match="Unknown aggregation type: daily"):
        calculate_temporal_means(_counting_series(np.arange(12)), aggregation="daily")


# ---------------------------------------------------------------------------
# stack_feature_arrays / compute_dendrogram
# ---------------------------------------------------------------------------


def test_stack_feature_arrays_puts_cells_in_row_major_order():
    a = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=("latitude", "longitude"))
    b = xr.DataArray(np.arange(12.0).reshape(2, 2, 3) + 100, dims=("latitude", "longitude", "t"))
    X = stack_feature_arrays(a, b)
    assert X.shape == (4, 4)
    np.testing.assert_array_equal(X[:, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(X[2, 1:], [106, 107, 108])


def test_compute_dendrogram_rejects_a_one_dimensional_input():
    with pytest.raises(ValueError, match="must be 2D"):
        compute_dendrogram(np.arange(5.0))


def test_compute_dendrogram_passes_the_linkage_method_through():
    X = np.random.default_rng(0).normal(size=(7, 3))
    np.testing.assert_array_equal(
        compute_dendrogram(X, method="average"), scipy_linkage(X, method="average")
    )


# ---------------------------------------------------------------------------
# process_cluster_labels: precomputed features
# ---------------------------------------------------------------------------


def test_cut_gives_one_label_per_valid_cell_in_the_written_csv(registry, tmp_path):
    X, group = _two_group_features(registry)
    path = process_cluster_labels(
        None, registry, "seasonal", 2, str(tmp_path), precomputed_features=X
    )

    assert path == str(tmp_path / "cluster_labels_seasonal_2.csv")
    df = pd.read_csv(path)
    assert list(df.columns) == ["cell_id", "latitude", "longitude", "cluster_label"]
    assert len(df) == 10  # 12 grid cells minus the two sea cells
    lat, lon = registry.get_valid_lat_lon()
    np.testing.assert_array_equal(df["cell_id"], registry.get_valid_original_ids())
    np.testing.assert_allclose(df["latitude"], lat)
    np.testing.assert_allclose(df["longitude"], lon)
    assert set(df["cluster_label"]) == {1, 2}
    assert _same_partition(df["cluster_label"], group)


def test_features_route_saves_its_dendrogram_with_a_fingerprint(registry, tmp_path):
    X, _ = _two_group_features(registry)
    process_cluster_labels(None, registry, "monthly", 2, str(tmp_path), precomputed_features=X)
    Z = np.load(tmp_path / "dendrogram_precomputed.npy")
    np.testing.assert_allclose(Z, scipy_linkage(StandardScaler().fit_transform(X), "complete"))
    assert (tmp_path / "dendrogram_precomputed.npy.inputs").read_text().strip()


def test_cached_dendrogram_is_reused_for_the_same_features(registry, tmp_path, linkage_calls):
    X, _ = _two_group_features(registry)
    first = process_cluster_labels(
        None, registry, "monthly", 2, str(tmp_path), precomputed_features=X
    )
    labels_first = pd.read_csv(first)["cluster_label"].to_numpy()
    second = process_cluster_labels(
        None, registry, "monthly", 3, str(tmp_path), precomputed_features=X
    )
    assert len(linkage_calls) == 1  # the second cut read the saved tree
    labels_second = pd.read_csv(second)["cluster_label"].to_numpy()
    assert len(set(labels_second)) == 3
    # a finer cut of the same tree only splits clusters, never merges them
    assert all(len(set(labels_first[labels_second == k])) == 1 for k in set(labels_second))


def test_cached_dendrogram_is_not_reused_for_other_features(registry, tmp_path, linkage_calls):
    X, group = _two_group_features(registry)
    process_cluster_labels(None, registry, "monthly", 2, str(tmp_path), precomputed_features=X)

    # same folder, same shape, but now the split is north (first row) vs the rest
    lat, _lon = registry.get_valid_lat_lon()
    north = (lat < 15).astype(int)
    X_other = north[:, None] * 10.0 + np.random.default_rng(5).normal(0, 0.1, X.shape)
    path = process_cluster_labels(
        None, registry, "monthly", 2, str(tmp_path), precomputed_features=X_other
    )

    assert len(linkage_calls) == 2
    labels = pd.read_csv(path)["cluster_label"]
    assert _same_partition(labels, north)
    assert not _same_partition(labels, group)


def test_dendrogram_file_without_a_fingerprint_is_recomputed(registry, tmp_path, linkage_calls):
    """A tree left by an older version (no record of its inputs) is never trusted."""
    X, group = _two_group_features(registry)
    unrelated = scipy_linkage(np.random.default_rng(9).normal(size=X.shape), "complete")
    np.save(tmp_path / "dendrogram_precomputed.npy", unrelated)

    path = process_cluster_labels(
        None, registry, "monthly", 2, str(tmp_path), precomputed_features=X
    )

    assert len(linkage_calls) == 1
    assert _same_partition(pd.read_csv(path)["cluster_label"], group)
    assert (tmp_path / "dendrogram_precomputed.npy.inputs").exists()


def test_max_lat_diff_splits_each_cluster_into_latitude_bands(registry, tmp_path):
    X, group = _two_group_features(registry)
    path = process_cluster_labels(
        None, registry, "monthly", 2, str(tmp_path), max_lat_diff=10.0, precomputed_features=X
    )
    df = pd.read_csv(path, dtype={"cluster_label": str})
    cluster, band = df["cluster_label"].str.split("_", expand=True).T.to_numpy()
    np.testing.assert_array_equal(band.astype(int), (df["latitude"] // 10).astype(int))
    assert _same_partition(cluster, group)
    # both halves occur in all three latitude rows -> 2 x 3 labels
    assert df["cluster_label"].nunique() == 6


def test_max_lat_diff_of_zero_leaves_the_labels_alone(registry, tmp_path):
    X, _ = _two_group_features(registry)
    path = process_cluster_labels(
        None, registry, "monthly", 2, str(tmp_path), max_lat_diff=0, precomputed_features=X
    )
    assert set(pd.read_csv(path)["cluster_label"]) == {1, 2}


def test_missing_values_in_precomputed_features_are_reported(registry, tmp_path):
    X, _ = _two_group_features(registry)
    X[3, 1] = np.nan
    with pytest.raises(ValueError, match=r"1 of \d+ cells have missing \(NaN\).*'column 1'"):
        process_cluster_labels(None, registry, "monthly", 2, str(tmp_path), precomputed_features=X)


def test_precomputed_features_for_another_number_of_cells_are_refused(registry, tmp_path):
    X, _ = _two_group_features(registry)
    with pytest.raises(ValueError, match=r"describes \d+ cells, but the grid has"):
        process_cluster_labels(
            None, registry, "monthly", 2, str(tmp_path), precomputed_features=X[:-1]
        )


def test_non_root_mpi_rank_does_not_write_the_labels(registry, tmp_path, monkeypatch):
    monkeypatch.setattr(hierarchical, "is_mpi_root", lambda: False)
    X, _ = _two_group_features(registry)
    path = process_cluster_labels(
        None, registry, "monthly", 2, str(tmp_path), precomputed_features=X
    )
    assert path == str(tmp_path / "cluster_labels_monthly_2.csv")
    assert not os.path.exists(path)


# ---------------------------------------------------------------------------
# process_cluster_labels: precomputed distance matrix
# ---------------------------------------------------------------------------


def test_distance_matrix_route_matches_the_features_route(registry, tmp_path):
    X, _ = _two_group_features(registry)
    X[:, 2] += np.arange(len(X))  # give the cut at 3 a unique answer
    D = squareform(pdist(StandardScaler().fit_transform(X)))

    by_features = process_cluster_labels(
        None, registry, "monthly", 3, str(tmp_path / "f"), precomputed_features=X
    )
    by_distance = process_cluster_labels(
        None, registry, "monthly", 3, str(tmp_path / "d"), precomputed_distance_matrix=D
    )

    a = pd.read_csv(by_features)["cluster_label"]
    b = pd.read_csv(by_distance)["cluster_label"]
    assert a.nunique() == 3
    assert _same_partition(a, b)
    assert (tmp_path / "d" / "dendrogram_distance_matrix.npy").exists()


def test_distance_matrix_takes_priority_over_features(registry, tmp_path):
    X, group = _two_group_features(registry)
    lat, _lon = registry.get_valid_lat_lon()
    north = (lat < 15).astype(float)
    D = np.abs(north[:, None] - north[None, :])  # distance says: north vs the rest
    path = process_cluster_labels(
        None,
        registry,
        "monthly",
        2,
        str(tmp_path),
        precomputed_features=X,
        precomputed_distance_matrix=D,
    )
    labels = pd.read_csv(path)["cluster_label"]
    assert _same_partition(labels, north)
    assert not _same_partition(labels, group)


def test_non_square_distance_matrix_is_rejected(registry, tmp_path):
    with pytest.raises(ValueError, match=r"must be square, got shape \(10, 9\)"):
        process_cluster_labels(
            None,
            registry,
            "monthly",
            2,
            str(tmp_path),
            precomputed_distance_matrix=np.zeros((10, 9)),
        )


# ---------------------------------------------------------------------------
# process_cluster_labels: precomputed linkage
# ---------------------------------------------------------------------------


def test_precomputed_linkage_is_cut_without_relinking(registry, tmp_path, linkage_calls):
    X, group = _two_group_features(registry)
    Z = scipy_linkage(X, "complete")
    path = process_cluster_labels(
        None, registry, "monthly", 2, str(tmp_path), precomputed_linkage=Z
    )

    assert linkage_calls == []
    assert os.path.dirname(path) == str(tmp_path)
    df = pd.read_csv(path)
    assert list(df.columns) == ["cell_id", "latitude", "longitude", "cluster_label"]
    np.testing.assert_array_equal(df["cell_id"], registry.get_valid_original_ids())
    assert _same_partition(df["cluster_label"], group)
    assert not list(tmp_path.glob("dendrogram*.npy"))


def test_precomputed_linkage_with_max_lat_diff_adds_latitude_bands(registry, tmp_path):
    X, _ = _two_group_features(registry)
    path = process_cluster_labels(
        None,
        registry,
        "monthly",
        2,
        str(tmp_path),
        max_lat_diff=10.0,
        precomputed_linkage=scipy_linkage(X, "complete"),
    )
    df = pd.read_csv(path, dtype={"cluster_label": str})
    band = df["cluster_label"].str.split("_").str[1].astype(int)
    np.testing.assert_array_equal(band, (df["latitude"] // 10).astype(int))
    assert df["cluster_label"].nunique() == 6


def test_precomputed_linkage_over_another_number_of_cells_is_refused(registry, tmp_path):
    X, _ = _two_group_features(registry)
    Z = scipy_linkage(X[:-1], "complete")  # a tree over one cell too few
    with pytest.raises(ValueError, match="precomputed_linkage describes"):
        process_cluster_labels(None, registry, "monthly", 2, str(tmp_path), precomputed_linkage=Z)


def test_precomputed_linkage_route_does_not_write_on_a_non_root_rank(
    registry, tmp_path, monkeypatch
):
    monkeypatch.setattr(hierarchical, "is_mpi_root", lambda: False)
    X, _ = _two_group_features(registry)
    path = process_cluster_labels(
        None,
        registry,
        "monthly",
        2,
        str(tmp_path),
        precomputed_linkage=scipy_linkage(X, "complete"),
    )
    assert not os.path.exists(path)


# ---------------------------------------------------------------------------
# process_cluster_labels: raw climate aggregation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("aggregation", "with_humid", "n_columns"),
    [
        # 4 variables x (2 years x 12 months) + soil code + soil depth
        ("monthly", False, 4 * 24 + 2),
        # humidity adds a fifth climate variable when the input has it
        ("monthly", True, 5 * 24 + 2),
        ("seasonal", False, 4 * 8 + 2),
        ("yearly", True, 5 * 2 + 2),
    ],
)
def test_raw_climate_is_aggregated_into_the_feature_matrix(
    registry, tmp_path, linkage_calls, aggregation, with_humid, n_columns
):
    datasets = _climate_datasets(with_humid=with_humid)
    path = process_cluster_labels(datasets, registry, aggregation, 2, str(tmp_path))

    assert path == str(tmp_path / f"cluster_labels_{aggregation}_2.csv")
    assert linkage_calls[0].shape == (10, n_columns)
    # every feature column is standardized before linking (constant ones become 0)
    np.testing.assert_allclose(linkage_calls[0].mean(axis=0), 0.0, atol=1e-5)
    east = (_valid_lon_index(registry) >= 2).astype(int)
    assert _same_partition(pd.read_csv(path)["cluster_label"], east)
    assert (tmp_path / "dendrogram.npy").exists()


def test_raw_climate_route_warns_about_the_retired_time_limit(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_TIME_STEPS", "6")
    with pytest.warns(UserWarning, match="MAX_TIME_STEPS"):
        process_cluster_labels(_climate_datasets(), registry, "yearly", 2, str(tmp_path))


# ---------------------------------------------------------------------------
# perform_hierarchical_clustering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("route", "method"),
    [
        ("raw", "hierarchical"),
        ("features", "hierarchical_precomputed"),
        ("distance", "hierarchical_distance_matrix"),
        ("linkage", "hierarchical_precomputed_linkage"),
    ],
)
def test_perform_hierarchical_clustering_reports_the_route_it_took(
    registry, tmp_path, route, method
):
    X, _ = _two_group_features(registry)
    kwargs = {
        "raw": {},
        "features": {"precomputed_features": X},
        "distance": {"precomputed_distance_matrix": squareform(pdist(X))},
        "linkage": {"precomputed_linkage": scipy_linkage(X, "complete")},
    }[route]
    out_dir = tmp_path / "not" / "yet" / "there"

    result = perform_hierarchical_clustering(
        _climate_datasets(), registry, n_clusters=2, output_dir=str(out_dir), **kwargs
    )

    assert result["method"] == method
    assert result["n_clusters"] == 2
    df = pd.read_csv(result["labels_csv"])
    assert len(df) == 10
    assert df["cluster_label"].nunique() == 2


def test_perform_hierarchical_clustering_defaults_to_monthly_aggregation(registry, tmp_path):
    result = perform_hierarchical_clustering(
        _climate_datasets(), registry, n_clusters=2, output_dir=str(tmp_path)
    )
    assert os.path.basename(result["labels_csv"]) == "cluster_labels_monthly_2.csv"
