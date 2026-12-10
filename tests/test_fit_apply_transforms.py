"""Fitting and applying a saved PCA or encoder are separate steps (review decision D5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climclusterpy.features import (
    apply_block_pca,
    apply_block_pca_compression,
    apply_categorical_encoder,
    fit_block_pca,
    fit_categorical_encoder,
)

TAS = [f"tas_month_{m:02d}" for m in range(1, 13)]
PR = [f"pr_month_{m:02d}" for m in range(1, 13)]


def _table(n, seed):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, 1))
    data = {c: base[:, 0] * (i + 1) + rng.normal(size=n) for i, c in enumerate(TAS)}
    data.update({c: rng.gamma(2, 30, n) for c in PR})
    return pd.DataFrame(data)


def test_fit_then_apply_equals_the_combined_call(tmp_path):
    hist = _table(200, 0)
    fit_block_pca(hist, TAS, PR, save_dir=str(tmp_path / "pca"))
    a, info_a = apply_block_pca(hist, TAS, PR, str(tmp_path / "pca"))
    b, info_b = apply_block_pca_compression(hist, TAS, PR, cache_dir=str(tmp_path / "pca"))
    pd.testing.assert_frame_equal(a[sorted(a.columns)], b[sorted(b.columns)])
    assert info_a["n_tas_pcs"] == info_b["n_tas_pcs"]


def test_apply_uses_the_fitted_transform_on_other_data(tmp_path):
    hist, fut = _table(200, 0), _table(150, 1)
    pcas = fit_block_pca(hist, TAS, PR)
    out, info = apply_block_pca(fut, TAS, PR, pcas)
    assert len(out) == 150
    expected = pcas["pca_tas"].transform(fut[TAS].to_numpy(np.float32))[:, 0]
    expected /= np.sqrt(pcas["pca_tas"].explained_variance_[0])
    np.testing.assert_allclose(out["tas_month_PC1"], expected, rtol=1e-5)


def test_apply_refuses_other_columns_and_missing_files(tmp_path):
    hist = _table(200, 0)
    fit_block_pca(hist, TAS, PR, save_dir=str(tmp_path / "pca"))
    renamed = hist.rename(columns={c: c.replace("tas", "t2m") for c in TAS})
    with pytest.raises(ValueError, match="fitted on the columns"):
        apply_block_pca(renamed, [c.replace("tas", "t2m") for c in TAS], PR, str(tmp_path / "pca"))
    with pytest.raises(FileNotFoundError):
        apply_block_pca(hist, TAS, PR, str(tmp_path / "nothing"))
    with pytest.raises(FileExistsError):
        fit_block_pca(hist, TAS, PR, save_dir=str(tmp_path / "pca"))


def test_combined_call_refuses_a_pca_of_another_width(tmp_path):
    hist = _table(200, 0)
    fit_block_pca(hist, TAS, PR, save_dir=str(tmp_path / "pca"))
    with pytest.raises(ValueError, match="fitted on 12 columns"):
        apply_block_pca_compression(hist, TAS[:6], PR, cache_dir=str(tmp_path / "pca"))


def test_encoder_fit_and_apply(tmp_path):
    enc = fit_categorical_encoder(np.array([1, 2, 2, 5, np.nan]), "soil_code")
    df = apply_categorical_encoder(np.array([5, 1, np.nan]), enc, "soil_code")
    assert list(df.columns) == ["soil_code_1", "soil_code_2", "soil_code_5"]
    np.testing.assert_array_equal(df.to_numpy(), [[0, 0, 1], [1, 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match=r"\[7\]"):
        apply_categorical_encoder(np.array([7, 1]), enc, "soil_code")
    assert (
        apply_categorical_encoder(np.array([7]), enc, "soil_code", allow_unseen=True).sum().sum()
        == 0
    )
    with pytest.raises(ValueError, match="fitted on 'soil_code'"):
        apply_categorical_encoder(np.array([1]), enc, "landcover")
    path = tmp_path / "enc.pkl"
    fit_categorical_encoder(np.array([1, 2]), "soil_code", save_path=str(path))
    assert list(apply_categorical_encoder(np.array([2]), str(path)).columns) == [
        "soil_code_1",
        "soil_code_2",
    ]
