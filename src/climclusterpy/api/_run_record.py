"""The run record of a finished run and :func:`load_clusters`, which reads it back."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from ._common import _SAMPLED_CELL_CHOICES
from ._results import CreateClustersResult, SupervisionResult

#: The file in a create_clusters output folder that :func:`load_clusters` reads.
RUN_RECORD = "climclusterpy_run.json"


#: The saved original-grid description beside it (see :meth:`DataRegistry.save`).
ORIGINAL_GRID_FILE = "original_grid.nc"


def _json_safe(value):
    """``value`` with numpy scalars unwrapped and anything JSON cannot hold dropped."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            v = _json_safe(v)
            if v is not _DROP:
                out[str(k)] = v
        return out
    if isinstance(value, (list, tuple)):
        items = [_json_safe(v) for v in value]
        return [v for v in items if v is not _DROP]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 1000 else _DROP
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return _DROP


_DROP = object()


def _save_run_record(result: CreateClustersResult) -> None:
    """Write what :func:`load_clusters` needs to rebuild ``result`` in a later session.

    Paths are stored relative to the output folder, with ``/`` on every system, so the folder
    can be moved or copied to another machine as a whole. A supervision table from outside
    the folder is copied into ``<output_dir>/supervision/`` first, so that it moves with it
    (finding 2.19; before, it was stored as a ``..`` path, which raised on Windows across
    drives and pointed nowhere after a move). The record is written to a temporary name and
    renamed, so a failure never leaves a half-written one.
    """
    import datetime
    import json
    import shutil
    from pathlib import PurePath

    from .. import __version__

    out = os.path.abspath(result.output_dir)

    def inside(path) -> bool:
        try:
            return not os.path.relpath(os.path.abspath(path), out).startswith("..")
        except ValueError:  # Windows: another drive
            return False

    def rel(path):
        if path is None:
            return None
        if not inside(path):
            return PurePath(os.path.abspath(path)).as_posix()
        return PurePath(os.path.relpath(os.path.abspath(path), out)).as_posix()

    supervision_csv = None if result.supervision is None else result.supervision.labels_csv
    if (
        supervision_csv is not None
        and os.path.exists(supervision_csv)
        and not inside(supervision_csv)
    ):
        target = os.path.join(out, "supervision", os.path.basename(supervision_csv))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(supervision_csv, target)
        supervision_csv = target

    result.registry.save(os.path.join(out, ORIGINAL_GRID_FILE))
    selected_csv = None
    if result.selected_cells is not None:
        selected_csv = os.path.join(out, f"selected_cells_{result.n_clusters}.csv")
        result.selected_cells.to_csv(selected_csv, index=False)
    record = {
        "format": "climclusterpy create_clusters run",
        "climclusterpy_version": __version__,
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_clusters": result.n_clusters,
        "mode": result.mode,
        "cell_selection": result.cell_selection,
        "placement": result.placement,
        "cells_per_cluster": result.cells_per_cluster,
        "patches_per_cell": result.patches_per_cell,
        "netcdf_files": {k: rel(v) for k, v in result.netcdf_files.items()},
        "labels_csv": rel(result.labels_csv),
        "id_mapping_csv": rel(result.id_mapping_csv),
        "compact_map_csv": rel(result.compact_map_csv),
        "distributed_mapping_csv": rel(result.distributed_mapping_csv),
        "learned_metric_dir": rel(result.learned_metric_dir),
        "selected_cells_csv": rel(selected_csv),
        "original_grid": ORIGINAL_GRID_FILE,
        "feature_columns": list(result.feature_columns),
        "supervision": None
        if result.supervision is None
        else {
            "kind": result.supervision.kind,
            "n_classes": result.supervision.n_classes,
            "labels_csv": rel(supervision_csv),
        },
        "diagnostics": _json_safe(result.diagnostics),
    }
    final = os.path.join(out, RUN_RECORD)
    with open(final + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    os.replace(final + ".tmp", final)


def load_clusters(output_dir: str) -> CreateClustersResult:
    """Reload the result of an earlier :func:`create_clusters` (or :func:`create_regions`) run.

    The vegetation-model run between clustering and reconstruction usually takes days, so
    this is how a later Python session gets back everything
    :func:`reconstruct_original_grid` needs -- the mapping files, the per-cell labels and the
    original-grid description -- from the run's output folder alone::

        clusters = load_clusters("./clusters_2000")
        full = reconstruct_original_grid("vegc.nc", clusters=clusters)

    ``reconstruct_original_grid(..., clusters="./clusters_2000")`` does the same in one step.

    Parameters
    ----------
    output_dir : str
        The ``output_dir`` the run wrote to. It holds ``climclusterpy_run.json`` (written by
        every run since version 0.3.0) and ``original_grid.nc``. The folder may have been moved:
        paths are resolved relative to it.

    Returns
    -------
    CreateClustersResult
        As the original call returned it, except that ``supervision`` carries only the
        label table (``labels`` is re-read from its CSV when it still exists) and
        ``diagnostics`` only what could be stored as JSON.

    Raises
    ------
    FileNotFoundError
        If the folder, its run record, or a file the record names is missing.
    """
    import json

    from ..data.registry import DataRegistry

    out = os.path.abspath(output_dir)
    record_path = os.path.join(out, RUN_RECORD)
    if not os.path.exists(record_path):
        if not os.path.isdir(out):
            raise FileNotFoundError(f"No such folder: {out}")
        raise FileNotFoundError(
            f"{out} has no {RUN_RECORD}. It is written by create_clusters/create_regions since "
            "climclusterpy 0.3.0; for an older run, pass the pieces to reconstruct_original_grid "
            "directly: registry=DataRegistry.from_soil_code(<the soil_code input>), "
            "id_mapping_csv= and compact_map_csv= (both in that folder)."
        )
    try:
        with open(record_path, encoding="utf-8") as fh:
            record = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{record_path} is not a readable run record ({e}).") from e
    required_keys = (
        "labels_csv",
        "netcdf_files",
        "id_mapping_csv",
        "compact_map_csv",
        "n_clusters",
        "mode",
        "original_grid",
    )
    missing_keys = [k for k in required_keys if k not in record]
    if missing_keys or not (record.get("cell_selection") or record.get("representative")):
        raise ValueError(
            f"{record_path} lacks the entries {missing_keys or ['cell_selection']}; it was not "
            "written by create_clusters/create_regions, or it was edited."
        )

    def path(rel, required=True):
        if rel is None:
            return None
        # Records written on Windows before 0.7.0 used backslashes.
        rel = rel.replace("\\", "/")
        full = os.path.normpath(os.path.join(out, rel))
        if required and not os.path.exists(full):
            raise FileNotFoundError(f"{RUN_RECORD} names {rel}, which is missing from {out}.")
        return full

    labels_csv = path(record["labels_csv"])
    labels = pd.read_csv(labels_csv)
    if "cluster_label" not in labels.columns:
        raise ValueError(f"{labels_csv} has no 'cluster_label' column; it is not a labels table.")
    # The types create_clusters returned (finding 3.27).
    labels["cluster_label"] = labels["cluster_label"].astype(np.int32)
    for c in ("latitude", "longitude"):
        if c in labels.columns:
            labels[c] = labels[c].astype(np.float32)
    # Reconstruction needs the mapping tables, the labels and the original grid; the forcing
    # files may have been converted and deleted (finding 3.27).
    netcdf_files = {}
    gone = []
    for name, rel_path in record["netcdf_files"].items():
        full = path(rel_path, required=name.startswith("__"))
        if not name.startswith("__") and not os.path.exists(full):
            gone.append(name)
        netcdf_files[name] = full
    if gone:
        warnings.warn(
            f"{len(gone)} reduced-grid NetCDF file(s) of {out} are missing ({', '.join(gone[:5])}"
            f"{', ...' if len(gone) > 5 else ''}); reconstruction does not need them.",
            UserWarning,
            stacklevel=2,
        )
    selected = path(record.get("selected_cells_csv"), required=False)
    supervision = None
    if record.get("supervision"):
        sup = record["supervision"]
        sup_csv = path(sup.get("labels_csv"), required=False)
        sup_labels = pd.read_csv(sup_csv) if sup_csv and os.path.exists(sup_csv) else pd.DataFrame()
        supervision = SupervisionResult(
            labels=sup_labels, kind=sup["kind"], n_classes=sup["n_classes"], labels_csv=sup_csv
        )
    cell_selection_saved = record.get("cell_selection") or record["representative"]
    return CreateClustersResult(
        netcdf_files=netcdf_files,
        labels=labels,
        labels_csv=labels_csv,
        id_mapping_csv=path(record["id_mapping_csv"]),
        compact_map_csv=path(record["compact_map_csv"]),
        registry=DataRegistry.load(path(record["original_grid"])),
        n_clusters=int(record["n_clusters"]),
        mode=record["mode"],
        cell_selection=cell_selection_saved,
        output_dir=out,
        supervision=supervision,
        feature_columns=list(record.get("feature_columns", [])),
        diagnostics=dict(record.get("diagnostics", {})),
        cells_per_cluster=int(record.get("cells_per_cluster", 1)),
        patches_per_cell=record.get("patches_per_cell"),
        selected_cells=pd.read_csv(selected) if selected and os.path.exists(selected) else None,
        distributed_mapping_csv=path(record.get("distributed_mapping_csv")),
        learned_metric_dir=path(record.get("learned_metric_dir"), required=False),
        # Records from before the placement choice existed: the drawn choices were always
        # written at their own position, medoid/centroid at the cluster's centre latitude.
        placement=record.get("placement")
        or ("native" if cell_selection_saved in _SAMPLED_CELL_CHOICES else "cluster_center"),
    )
