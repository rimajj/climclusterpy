"""The run record survives a move and missing forcing files (findings 2.19, 3.27, 3.28)."""

from __future__ import annotations

import json
import os
import shutil

import pandas as pd
import pytest

from climclusterpy import (
    SupervisionResult,
    create_clusters,
    load_clusters,
    reconstruct_original_grid,
)
from climclusterpy.api import RUN_RECORD, _save_run_record


@pytest.fixture
def run(synthetic_paths, synthetic_dir, tmp_path):
    return create_clusters(synthetic_dir, 4, output_dir=str(tmp_path / "run"), n_jobs=1)


def test_outside_supervision_table_is_copied_and_survives_a_move(run, tmp_path):
    outside = tmp_path / "elsewhere" / "labels.csv"
    outside.parent.mkdir()
    table = run.labels.copy()
    table.to_csv(outside, index=False)
    run.supervision = SupervisionResult(
        labels=table, kind="given", n_classes=4, labels_csv=str(outside)
    )
    _save_run_record(run)
    with open(os.path.join(run.output_dir, RUN_RECORD)) as fh:
        record = json.load(fh)
    assert record["supervision"]["labels_csv"] == "supervision/labels.csv"
    assert "\\\\" not in json.dumps(record["netcdf_files"])
    moved = tmp_path / "moved"
    shutil.move(run.output_dir, moved)
    shutil.rmtree(outside.parent)
    loaded = load_clusters(str(moved))
    assert len(loaded.supervision.labels) == len(table)


def test_forcing_files_may_be_deleted_after_conversion(run, tmp_path):
    for path in run.cluster_files:
        os.remove(path)
    with pytest.warns(UserWarning, match="reconstruction does not need them"):
        loaded = load_clusters(run.output_dir)
    pd.testing.assert_frame_equal(loaded.labels, run.labels, check_dtype=True)


def test_broken_record_names_the_file(run):
    path = os.path.join(run.output_dir, RUN_RECORD)
    with open(path) as fh:
        record = json.load(fh)
    del record["compact_map_csv"]
    with open(path, "w") as fh:
        json.dump(record, fh)
    with pytest.raises(ValueError, match="compact_map_csv"):
        load_clusters(run.output_dir)
    with open(path, "w") as fh:
        fh.write("{not json")
    with pytest.raises(ValueError, match=RUN_RECORD):
        reconstruct_original_grid(run.cluster_files[0], clusters=run.output_dir)
