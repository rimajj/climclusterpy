"""The tutorial scripts in ``examples/`` run as written, after a plain installation.

Each script is copied alone into an empty folder and run there with the test interpreter,
so it can import nothing from the repository except the installed package. It must exit
without an error and write its files into ``./tutorial_output`` of that folder.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import climclusterpy as ccp

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SCRIPTS = sorted(p.name for p in EXAMPLES.glob("example_*.py"))
NEEDS_TORCH = {"example_2_cluster_lmnn.py"}


def test_every_tutorial_script_is_covered():
    assert SCRIPTS == [
        "example_0_one_call_roundtrip.py",
        "example_1_cluster_euclidean.py",
        "example_2_cluster_lmnn.py",
        "example_3_supervision.py",
        "example_4_reconstruct.py",
    ]
    assert not (EXAMPLES / "_synthetic.py").exists()


def _run(script: str, folder: Path) -> str:
    shutil.copy(EXAMPLES / script, folder / script)
    env = dict(os.environ)
    # The package as the tests see it (installed, or the source tree on PYTHONPATH), and
    # nothing else of the repository.
    env["PYTHONPATH"] = str(Path(ccp.__file__).resolve().parent.parent)
    done = subprocess.run(
        [sys.executable, script],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0, f"{script} failed:\n{done.stdout}\n{done.stderr}"
    assert "Traceback" not in done.stderr
    return done.stdout


@pytest.mark.parametrize(
    "script",
    [pytest.param(s, marks=pytest.mark.lmnn) if s in NEEDS_TORCH else s for s in SCRIPTS],
)
def test_tutorial_script_runs_as_written(script, tmp_path):
    if script in NEEDS_TORCH and importlib.util.find_spec("torch") is None:
        pytest.skip("needs torch (the [lmnn] extra)")
    out = _run(script, tmp_path)
    assert (tmp_path / "tutorial_output" / "input" / "temperature.nc").exists()
    if script.startswith("example_0"):
        assert "Reduced grid: 6 clusters" in out
        assert (tmp_path / "tutorial_output/reconstructed/model_output_reconstructed.nc").exists()
    elif script.startswith("example_1"):
        labels = pd.read_csv(tmp_path / "tutorial_output/tutorial1_clusters.csv")
        assert len(labels) == 64
        assert sorted(labels["cluster_label"].unique()) == [1, 2, 3, 4, 5, 6]
    elif script.startswith("example_2"):
        for name in ("clusters_by_zones", "clusters_by_output"):
            assert (tmp_path / "tutorial_output" / name / "climclusterpy_run.json").exists()
    elif script.startswith("example_3"):
        assert "Cfa" in out
        assert len(list((tmp_path / "tutorial_output/labels").glob("*.csv"))) == 2
    elif script.startswith("example_4"):
        path = tmp_path / "tutorial_output/reconstructed/model_output_reconstructed.nc"
        with xr.open_dataset(path) as ds:
            assert np.isfinite(ds["vegc"].values).all()


def test_example_model_output_matches_the_example_grid(tmp_path):
    example = ccp.write_example_inputs(str(tmp_path / "input"), n_lat=5, n_lon=7)
    folder = ccp.write_example_model_output(str(tmp_path / "out"), n_lat=5, n_lon=7, n_years=3)
    assert sorted(os.listdir(folder)) == ["height.nc", "vegc.nc"]
    with xr.open_dataset(example.paths["soil_code"]) as grid:
        for name in ("vegc", "height"):
            with xr.open_dataset(os.path.join(folder, f"{name}.nc")) as ds:
                assert ds[name].dims == ("time", "latitude", "longitude")
                assert ds[name].sizes["time"] == 3
                assert ds[name].attrs["units"]
                np.testing.assert_array_equal(ds["latitude"], grid["latitude"])
                np.testing.assert_array_equal(ds["longitude"], grid["longitude"])
                assert np.isfinite(ds[name].values).all()
    again = ccp.write_example_model_output(str(tmp_path / "again"), n_lat=5, n_lon=7, n_years=3)
    with xr.open_dataset(os.path.join(folder, "vegc.nc")) as a:
        with xr.open_dataset(os.path.join(again, "vegc.nc")) as b:
            xr.testing.assert_identical(a, b)
    with pytest.raises(ValueError, match="at least 1"):
        ccp.write_example_model_output(str(tmp_path / "bad"), n_years=0)


def test_example_model_output_feeds_the_trait_reader(tmp_path):
    from climclusterpy.data import DataPaths, load_climate_and_soil_data
    from climclusterpy.features import build_trait_features_df

    example = ccp.write_example_inputs(str(tmp_path / "input"))
    folder = ccp.write_example_model_output(str(tmp_path / "out"))
    _, registry = load_climate_and_soil_data(DataPaths(**example.paths))
    table = build_trait_features_df(folder, registry, traits=["vegc", "height"])
    assert list(table.columns) == ["cell_id", "latitude", "longitude", "vegc", "height"]
    assert len(table) == 64
    assert table[["vegc", "height"]].notna().all().all()


def test_tutorial_2_without_torch_prints_a_hint_and_exits_cleanly(tmp_path):
    shutil.copy(EXAMPLES / "example_2_cluster_lmnn.py", tmp_path / "t2.py")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(ccp.__file__).resolve().parent.parent)
    # ``sys.modules["torch"] = None`` makes ``import torch`` raise ImportError.
    code = "import sys, runpy; sys.modules['torch'] = None; runpy.run_path('t2.py', run_name='__main__')"
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert 'pip install "climclusterpy[lmnn]"' in done.stdout
    assert "Traceback" not in done.stderr
    assert not (tmp_path / "tutorial_output").exists()
