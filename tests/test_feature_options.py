"""Feature options added in 0.7.0 (review decision D2, findings 2.10, 3.19).

The corrected aridity index and the constant-column-safe correlation filter became the
defaults in 0.8.0; the old behaviour stays reachable by explicit options.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from _synthetic import write_synthetic_inputs

from climclusterpy.data.loader import create_test_data
from climclusterpy.features import compute_kg_diagnostic_features, remove_correlated_features
from climclusterpy.features.assemble import build_feature_table


@pytest.fixture
def three_soils(tmp_path):
    paths = write_synthetic_inputs(str(tmp_path))
    codes = np.ones((8, 8), "int32")
    codes[:4] = 2
    codes[0, :2] = 3  # a rare class of 2 cells
    with xr.open_dataset(paths.soil_code) as ds:
        out = ds.load()
    out["soil_code"] = (("latitude", "longitude"), codes)
    out.to_netcdf(paths.soil_code, mode="w")
    return create_test_data(paths, n_cells=64)


def _table(datasets, registry, **kw):
    df, cols, _ = build_feature_table(
        datasets,
        registry,
        climate_variables=["tas", "pr"],
        correlation_threshold=0.9,
        pca_variance_threshold=0.95,
        pca_contrib_threshold=0.01,
        **kw,
    )
    return df, cols


SOIL = ["soil_code_1", "soil_code_2", "soil_code_3"]


def test_onehot_default_is_zscore(three_soils):
    df, _ = _table(*three_soils)
    rare = df.loc[df["soil_code_3"] > 0, "soil_code_3"].to_numpy()
    p = 2 / 64
    assert np.allclose(rare, np.sqrt((1 - p) / p), rtol=1e-5)  # the value the review computed


def test_onehot_none_keeps_zero_and_one(three_soils):
    df, _ = _table(*three_soils, onehot_scaling="none")
    assert set(np.unique(df[SOIL].to_numpy())) == {0.0, 1.0}
    assert df[SOIL].sum(axis=1).eq(1).all()


def test_onehot_block_weighs_as_one_feature(three_soils):
    df, _ = _table(*three_soils, onehot_scaling="block")
    block = df[SOIL].to_numpy()
    assert np.allclose(block.mean(axis=0), 0, atol=1e-9)
    assert block.var(axis=0).sum() == pytest.approx(1.0)


def test_onehot_scaling_leaves_climate_columns_alone(three_soils):
    a, cols = _table(*three_soils)
    b, _ = _table(*three_soils, onehot_scaling="block")
    climate = [c for c in cols if not c.startswith("soil_code")]
    pd.testing.assert_frame_equal(a[climate], b[climate])


def test_unknown_onehot_scaling_is_refused(three_soils):
    with pytest.raises(ValueError, match="onehot_scaling"):
        _table(*three_soils, onehot_scaling="minmax")


def test_aridity_index_default_and_peel():
    # 400 mm per year at 25 degC, spread evenly: arid by the climate-zone rules
    T = np.full((1, 12), 25.0)
    P = np.full((1, 12), 400.0 / 12)
    lat = np.array([10.0])
    default = compute_kg_diagnostic_features(T, P, lat)["kg_diag_aridity_index"][0]
    old = compute_kg_diagnostic_features(T, P, lat, aridity_index="climclusterpy-0.6")[
        "kg_diag_aridity_index"
    ][0]
    assert old == pytest.approx(400 - (2 * 25 + 28))  # +322: the formula of 0.7.0 and earlier
    assert default == pytest.approx(400 - 10 * (2 * 25 + 14))  # -240: arid, the new default
    # summer-heavy precipitation raises the threshold
    P_summer = np.array([[0, 0, 0, 60, 60, 70, 70, 60, 60, 0, 10, 10]], float)
    v = compute_kg_diagnostic_features(T, P_summer, lat, aridity_index="peel2007")
    assert v["kg_diag_aridity_index"][0] == pytest.approx(400 - 10 * (2 * 25 + 28))
    with pytest.raises(ValueError, match="aridity_index"):
        compute_kg_diagnostic_features(T, P, lat, aridity_index="cm")


def _correlated_with_constant():
    rng = np.random.default_rng(1)
    base = rng.normal(size=200)
    noise = rng.normal(size=200)
    return pd.DataFrame(
        {
            # a and b correlate above the threshold; b also correlates with c, a does not
            "a": base + 0.05 * rng.normal(size=200),
            "b": base + 0.05 * rng.normal(size=200) + 0.3 * noise,
            "c": noise,
            "const": np.ones(200),
        }
    )


def test_constant_column_decides_the_removal_with_the_old_rule():
    df = _correlated_with_constant()
    cols = ["a", "b", "c", "const"]
    old = {"protected_cols": [], "ignore_constant": False}
    _, removed, _ = remove_correlated_features(df, cols, threshold=0.8, **old)
    # NaN mean correlations: the later feature of the pair goes, whatever its correlations
    assert removed == ["b"]
    # without the constant column the documented rule removes the same one here; check a
    # case where the order decides: put b first
    cols_b_first = ["b", "a", "c", "const"]
    _, removed, _ = remove_correlated_features(df, cols_b_first, threshold=0.8, **old)
    assert removed == ["a"]


def test_ignore_constant_is_the_default_and_applies_the_documented_rule():
    df = _correlated_with_constant()
    for cols in (["a", "b", "c", "const"], ["b", "a", "c", "const"]):
        _, removed, _ = remove_correlated_features(df, cols, threshold=0.8, protected_cols=[])
        # b has the higher mean absolute correlation (it also follows c), so b goes
        assert removed == ["b"]
        _, removed_without, _ = remove_correlated_features(
            df, [c for c in cols if c != "const"], threshold=0.8, protected_cols=[]
        )
        assert removed == removed_without


def test_create_clusters_validates_feature_options_first(tmp_path):
    from climclusterpy import create_clusters

    with pytest.raises(ValueError, match="aridity_index"):
        create_clusters(str(tmp_path / "missing"), 3, aridity_index="x")


def test_missing_categorical_value_is_an_error(three_soils):
    """A categorical static field without a value in a cell to cluster raises (1.9)."""
    datasets, registry = three_soils
    ds = datasets["soil_code"].copy(deep=True)
    values = ds["soil_code"].values.astype(float)
    values[3, 3] = np.nan
    ds["soil_code"] = (ds["soil_code"].dims, values)
    with pytest.raises(ValueError, match="'soil_code' has no value in 1"):
        _table(dict(datasets, soil_code=ds), registry)


def test_swapped_layout_paths_are_refused(tmp_path):
    """A precipitation file given as temperature is refused, not renamed (3.12)."""
    from dataclasses import replace

    from climclusterpy.data.loader import load_climate_and_soil_data

    paths = write_synthetic_inputs(str(tmp_path))
    swapped = replace(paths, temperature=paths.precipitation, precipitation=paths.temperature)
    with pytest.raises(ValueError, match="may be swapped"):
        load_climate_and_soil_data(swapped)


# --------------------------------------------------------------------------- saved metrics
# A metric trained on features built one way must not be applied to features built another
# way: the aridity index keeps its column name when its formula changes.


def _metric(feature_names, provenance):
    from climclusterpy.clustering.lmnn.saved import from_transform

    return from_transform(
        np.eye(len(feature_names)), feature_names=feature_names, provenance=provenance
    )


def _features(names, options=None):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(30, len(names))), columns=names)
    if options is not None:
        df.attrs["feature_options"] = options
    return df


NAMES = ["tas_mean_annual", "kg_diag_aridity_index", "pr_mean_annual"]
NEW = {
    "onehot_scaling": "zscore",
    "aridity_index": "peel2007",
    "correlation_ignores_constant": True,
}
OLD = {
    "onehot_scaling": "zscore",
    "aridity_index": "climclusterpy-0.6",
    "correlation_ignores_constant": False,
}


def test_build_feature_table_records_its_options(three_soils):
    df, _ = _table(*three_soils)
    assert df.attrs["feature_options"] == NEW
    df, _ = _table(*three_soils, aridity_index="climclusterpy-0.6")
    assert df.attrs["feature_options"]["aridity_index"] == "climclusterpy-0.6"


def test_metric_with_other_recorded_options_is_refused():
    from climclusterpy import cluster_matrix

    metric = _metric(NAMES, {"climclusterpy_version": "0.8.0", "feature_options": OLD})
    with pytest.raises(ValueError, match=r"aridity_index='climclusterpy-0\.6'"):
        cluster_matrix(_features(NAMES, NEW), 3, learned_metric=metric)
    # built the same way: accepted
    assert cluster_matrix(_features(NAMES, OLD), 3, learned_metric=metric).n_clusters == 3


def test_metric_saved_by_an_old_version_warns_about_the_aridity_index(tmp_path):
    from climclusterpy import cluster_matrix, load_metric

    metric = _metric(NAMES, {"climclusterpy_version": "0.7.0"})
    metric = load_metric(metric.save(str(tmp_path / "m")))  # the record survives saving
    with pytest.warns(UserWarning, match=r"saved by climclusterpy 0\.7\.0.*climclusterpy-0\.6"):
        cluster_matrix(_features(NAMES, NEW), 3, learned_metric=metric)
    # the old options given explicitly: nothing to warn about
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cluster_matrix(_features(NAMES, OLD), 3, learned_metric=metric)
    # no aridity index among the features: nothing changes under an unchanged name
    other = _metric(["a", "b"], {"climclusterpy_version": "0.7.0"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cluster_matrix(_features(["a", "b"], NEW), 3, learned_metric=other)


def test_create_clusters_records_options_and_checks_a_saved_metric(tmp_path):
    from climclusterpy import create_clusters, load_clusters, load_metric

    paths = write_synthetic_inputs(str(tmp_path / "in"))
    first = create_clusters(paths, 4, output_dir=str(tmp_path / "a"), n_jobs=1)
    assert first.diagnostics["feature_options"] == NEW
    assert load_clusters(str(tmp_path / "a")).diagnostics["feature_options"] == NEW
    cols = list(first.feature_columns)
    saved = _metric(cols, {"feature_options": OLD}).save(str(tmp_path / "metric"))
    with pytest.raises(ValueError, match="trained on features built with"):
        create_clusters(paths, 4, output_dir=str(tmp_path / "b"), n_jobs=1, learned_metric=saved)
    assert load_metric(saved).provenance["when_saved"]["feature_options"] == OLD
