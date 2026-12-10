"""Back to the original grid: :func:`reconstruct_original_grid` and :func:`draw_cells`."""

from __future__ import annotations

import os

import pandas as pd

from ._common import _SAMPLED_CELL_CHOICES, _limits_threads
from ._results import CreateClustersResult, ReconstructResult
from ._run_record import ORIGINAL_GRID_FILE, load_clusters
from ._validate import _resolve_cell_selection


def draw_cells(
    labels: pd.DataFrame,
    cell_selection: str | None = None,
    *,
    cells_per_cluster: int | None = None,
    seed: int | None = 0,
    representative: str | None = None,
) -> pd.DataFrame:
    """Draw the cells that a random cell choice would simulate, without building a grid.

    The same draw :func:`create_clusters` and :func:`create_regions` make for
    ``cell_selection="random"`` or ``"distributed"``: for the same label table (same rows, same
    order) and the same ``seed`` it returns the same cells as their ``selected_cells``. Use it
    to inspect a draw before building a grid, to draw several seeds cheaply, or to emulate a
    choice on model output you already have for every cell.

    Parameters
    ----------
    labels : pandas.DataFrame
        One row per cell with ``cell_id``, ``cluster_label``, ``latitude`` and ``longitude`` —
        the ``cluster_labels_<K>.csv`` a build writes. Rows with a missing or negative
        ``cluster_label`` are dropped, as the builds drop them.
    cell_selection : {"random", "distributed"}
        ``"random"``: one member per cluster. ``"distributed"``: ``cells_per_cluster`` members
        per cluster; a cluster with fewer members has every member repeated as often as fits,
        plus a random remainder.
    cells_per_cluster : int, optional
        ``"distributed"`` only, and required there.
    seed : int, optional
        Seeds the draw (default 0, the default of :func:`create_clusters` too). ``None``
        draws afresh on every call.

    representative : str, optional
        Deprecated former name of ``cell_selection`` (same values), which raises a
        :class:`DeprecationWarning`. Giving both is an error.

    Returns
    -------
    pandas.DataFrame
        ``cluster_label, cell_id, latitude, longitude, slot, is_repeated``, clusters in
        ascending label order. ``slot`` numbers a cluster's drawn cells from 0; ``is_repeated``
        marks a cell drawn from a cluster smaller than ``cells_per_cluster``.
    """
    from ..timeseries.distributed import draw_distributed_cells
    from ..timeseries.representative import draw_random_cells

    cell_selection = _resolve_cell_selection(cell_selection, representative, None, "draw_cells")
    if cell_selection not in _SAMPLED_CELL_CHOICES:
        raise ValueError(
            f"draw_cells draws cells for cell_selection='random' or 'distributed'; got "
            f"{cell_selection!r}. 'medoid' and 'centroid' are computed, not drawn."
        )
    missing = {"cell_id", "cluster_label", "latitude", "longitude"} - set(labels.columns)
    if missing:
        raise ValueError(f"labels is missing column(s) {sorted(missing)}")
    frame = labels.copy()
    frame["cluster_label"] = pd.to_numeric(frame["cluster_label"], errors="coerce")
    frame = frame.dropna(subset=["cluster_label"])
    frame["cluster_label"] = frame["cluster_label"].astype(int)
    frame = frame[frame["cluster_label"] >= 0]
    clusters = sorted(frame["cluster_label"].unique())

    if cell_selection == "distributed":
        if cells_per_cluster is None or int(cells_per_cluster) < 1:
            raise ValueError(
                "cell_selection='distributed' needs cells_per_cluster >= 1: how many member "
                "cells of each cluster to draw."
            )
        drawn = draw_distributed_cells(clusters, frame, int(cells_per_cluster), seed)
        drawn = drawn.rename(columns={"cell_index_in_cluster": "slot"})
    else:
        if cells_per_cluster not in (None, 1):
            raise ValueError(
                f"cells_per_cluster only applies to cell_selection='distributed'; got "
                f"{cells_per_cluster!r} with 'random', which draws one cell per cluster."
            )
        drawn = draw_random_cells(clusters, frame, seed)
        drawn["slot"] = 0
        drawn["is_repeated"] = False
    drawn["cluster_label"] = drawn["cluster_label"].astype(int)
    drawn["cell_id"] = drawn["cell_id"].astype(int)
    cols = ["cluster_label", "cell_id", "latitude", "longitude", "slot", "is_repeated"]
    return drawn[cols].reset_index(drop=True)


@_limits_threads
def reconstruct_original_grid(
    model_output,
    clusters: CreateClustersResult | None = None,
    *,
    registry=None,
    id_mapping_csv: str | None = None,
    compact_map_csv: str | None = None,
    output_dir: str | None = None,
    kind: str | None = None,
    distributed_mapping_csv: str | None = None,
    labels_csv: str | None = None,
    aggregate: str = "mean",
) -> ReconstructResult:
    """Project model output from the reduced grid back onto the full original grid.

    Every original cell inherits the value of the cluster it belongs to, so a
    simulation run on ``n_clusters`` cells becomes a full-resolution field. Cells
    are placed by ID through the mapping CSVs, never by coordinate matching.

    Parameters
    ----------
    model_output : str or sequence of str
        The NetCDF(s) the vegetation model produced on the reduced grid — a single
        file, several files, or a directory of them.
    clusters : CreateClustersResult or str, optional
        The result of :func:`create_clusters`, or the ``output_dir`` it wrote to (which is
        read with :func:`load_clusters` -- the way back in a later session). Supplying it is
        the one-liner path: the registry and both mapping CSVs come from it.
    registry : DataRegistry, optional
        Original-grid description. Required when ``clusters`` is not given; get it with
        :meth:`DataRegistry.load` (``original_grid.nc`` in the run's folder) or
        :meth:`DataRegistry.from_soil_code` (the soil-code input that was clustered).
    id_mapping_csv, compact_map_csv : str, optional
        The ``cluster_id_mapping_{K}.csv`` and ``cluster_compact_map_{K}.csv``
        written when the reduced grid was built. Required when ``clusters`` is not
        given.
    output_dir : str, optional
        Where to write the reconstructed NetCDFs. Defaults to a
        ``reconstructed/`` directory beside the input.
    kind : {"output", "distributed"}, optional
        ``"output"`` for a grid with one simulated cell per cluster -- model output, or
        the reduced-grid NetCDFs this package wrote -- and ``"distributed"`` for a
        ``cell_selection="distributed"`` grid. Default: ``"distributed"`` when
        ``clusters`` was built that way (or only ``distributed_mapping_csv`` is given),
        otherwise ``"output"``.
    distributed_mapping_csv, labels_csv : str, optional
        Needed for ``kind="distributed"``; taken from ``clusters`` when given.
    aggregate : {"mean", "median"}, optional
        ``kind="distributed"`` only: how a cluster's simulated cells are combined
        into the value every member receives. ``"mean"`` (default) matches what the
        vegetation model does across the patches inside one cell, so 25 cells × 1
        patch compares directly with 1 cell × 25 patches. ``"median"`` reproduces the
        reconstruction the method was originally published with.

    Returns
    -------
    ReconstructResult
        ``.files`` maps each input to its reconstructed output; ``.path`` is a
        shortcut when there is exactly one.

    Raises
    ------
    ValueError
        If neither ``clusters`` nor the explicit registry/mapping arguments are
        given, no NetCDF is found at ``model_output``, or the inputs do not belong
        together: the two mapping files describe different grids, the model output
        was produced on another reduced grid (values where this grid has no cluster,
        or cluster cells missing from it), or the registry is not the grid that was
        clustered. Nothing is written in that case.
    FileNotFoundError
        If a mapping file or the model output is missing.

    Examples
    --------
    >>> full = reconstruct_original_grid(  # doctest: +SKIP
    ...     "vegc_2000_clusters.nc", clusters=clusters
    ... )
    >>> full.path                                                   # doctest: +SKIP
    './clusters_2000/reconstructed/vegc_2000_clusters_reconstructed.nc'
    """
    if kind not in (None, "output", "distributed"):
        raise ValueError(f"Unknown reconstruction kind: {kind!r}. Use 'output' or 'distributed'.")
    if isinstance(clusters, (str, os.PathLike)):
        clusters = load_clusters(str(clusters))
    if clusters is not None and not isinstance(clusters, CreateClustersResult):
        raise TypeError(
            "clusters= takes the result of create_clusters/create_regions/load_clusters or the "
            f"path of the run's output folder; got {type(clusters).__name__}."
        )
    if clusters is not None:
        registry = registry if registry is not None else clusters.registry
        id_mapping_csv = id_mapping_csv or clusters.id_mapping_csv
        compact_map_csv = compact_map_csv or clusters.compact_map_csv
        labels_csv = labels_csv or clusters.labels_csv
        distributed_mapping_csv = distributed_mapping_csv or clusters.distributed_mapping_csv
        if kind is None:
            kind = "distributed" if clusters.cell_selection == "distributed" else "output"
    if kind is None:
        kind = "distributed" if distributed_mapping_csv is not None else "output"

    if kind == "distributed":
        if registry is None or distributed_mapping_csv is None or labels_csv is None:
            raise ValueError(
                "Reconstructing a distributed grid needs clusters=<CreateClustersResult> or "
                "registry=, distributed_mapping_csv= and labels_csv=."
            )
    else:
        if aggregate != "mean":
            raise ValueError(
                f"aggregate={aggregate!r} only applies to a distributed grid (several cells per "
                f"cluster); kind={kind!r} has one cell per cluster, so there is nothing to combine."
            )
        if registry is None or id_mapping_csv is None or compact_map_csv is None:
            if clusters is not None:
                missing = [
                    n
                    for n, v in (
                        ("id_mapping_csv", id_mapping_csv),
                        ("compact_map_csv", compact_map_csv),
                    )
                    if v is None
                ]
                raise ValueError(
                    f"The clusters given have no {' and no '.join(missing)}; they are written "
                    "by create_clusters/create_regions next to the reduced grid. Pass the "
                    "run's output folder (or its load_clusters result) as clusters=."
                )
            raise ValueError(
                "reconstruct_original_grid needs either clusters=<CreateClustersResult> or all "
                "of registry=, id_mapping_csv= and compact_map_csv=."
            )

    from ..data.loader import list_netcdf_files

    if isinstance(model_output, (str, os.PathLike)):
        path = str(model_output)
        if os.path.isdir(path):
            import glob

            inputs = sorted(list_netcdf_files(path) + glob.glob(os.path.join(path, "*.nc4")))
        else:
            inputs = [path]
    else:
        inputs = [str(p) for p in model_output]

    if not inputs:
        raise ValueError(f"No NetCDF files found at {model_output!r} to reconstruct.")

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(inputs[0])), "reconstructed")
    os.makedirs(output_dir, exist_ok=True)

    if isinstance(model_output, (str, os.PathLike)) and os.path.isdir(str(model_output)):
        # The folder create_clusters wrote holds the saved description of the original grid,
        # which is not model output.
        inputs = [p for p in inputs if os.path.basename(p) != ORIGINAL_GRID_FILE]
    by_output: dict[str, list[str]] = {}
    for source in inputs:
        stem = os.path.splitext(os.path.basename(source))[0]
        by_output.setdefault(os.path.join(output_dir, f"{stem}_reconstructed.nc"), []).append(
            source
        )
    clashes = {out: srcs for out, srcs in by_output.items() if len(srcs) > 1}
    if clashes:
        out, srcs = next(iter(clashes.items()))
        raise ValueError(
            f"{len(srcs)} inputs would be written to the same file {out}: {srcs}. The output is "
            "named after the input file, so reconstruct files of the same name in separate "
            "calls with a different output_dir= each."
        )

    # Every file is written under a temporary name first and renamed only when all of them
    # succeeded, so an input that does not fit leaves nothing behind (finding 3.26).
    files: dict[str, str] = {}
    parts: dict[str, str] = {}
    try:
        for source in inputs:
            stem = os.path.splitext(os.path.basename(source))[0]
            final = os.path.join(output_dir, f"{stem}_reconstructed.nc")
            part = final + ".part"
            parts[part] = final
            try:
                _reconstruct_file(
                    source,
                    registry,
                    id_mapping_csv=id_mapping_csv,
                    compact_map_csv=compact_map_csv,
                    output_path=part,
                    kind=kind,
                    distributed_mapping_csv=distributed_mapping_csv,
                    labels_csv=labels_csv,
                    aggregate=aggregate,
                )
            except (ValueError, FileNotFoundError) as e:
                if len(inputs) > 1 and source not in str(e):
                    raise type(e)(f"{source}: {e} Nothing was written.") from e
                raise
            files[source] = final
    except BaseException:
        for part in parts:
            if os.path.exists(part):
                os.remove(part)
        raise
    for part, final in parts.items():
        os.replace(part, final)
    return ReconstructResult(files=files, output_dir=output_dir, kind=kind)


def _reconstruct_file(
    model_output: str,
    registry,
    *,
    id_mapping_csv: str | None,
    compact_map_csv: str | None,
    output_path: str,
    kind: str,
    distributed_mapping_csv: str | None,
    labels_csv: str | None,
    aggregate: str,
) -> str:
    """One file of :func:`reconstruct_original_grid`: returns the path written."""
    from ..grid.reconstruct import reconstruct_from_distributed, reconstruct_output_netcdf

    if kind == "distributed":
        return reconstruct_from_distributed(
            cluster_file_path=model_output,
            distributed_mapping_csv=distributed_mapping_csv,
            output_dir=None,
            registry=registry,
            labels_csv=labels_csv,
            aggregate=aggregate,
            output_path=output_path,
        )
    return reconstruct_output_netcdf(
        clustered_nc=model_output,
        registry=registry,
        id_mapping_csv=id_mapping_csv,
        compact_map_csv=compact_map_csv,
        output_path=output_path,
    )
