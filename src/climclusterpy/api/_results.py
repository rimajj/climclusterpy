"""The result classes the public functions return."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ClusterResult:
    """Result of :func:`cluster_matrix`.

    Attributes
    ----------
    labels : numpy.ndarray
        Cluster label per cell, shape ``(n_cells,)``, 1-indexed (``1..n_clusters``)
        to match SciPy ``fcluster``.
    n_clusters : int
        Number of clusters requested.
    mode : str
        ``"euclidean"`` or ``"lmnn"``.
    linkage : numpy.ndarray or None
        SciPy linkage matrix ``Z`` of shape ``(n_cells - 1, 4)`` (both modes are
        agglomerative, so this is always populated).
    metadata : pandas.DataFrame or None
        Cell metadata (``cell_id``/``latitude``/``longitude`` where available)
        carried through from a DataFrame input, aligned row-for-row with ``labels``.
    diagnostics : dict
        Mode-specific diagnostics (e.g. LMNN training info); empty for Euclidean.
    distance_matrix : numpy.ndarray or None
        The dense ``(n_cells, n_cells)`` **learned** distance matrix, populated
        only for a per-cell LMNN mode called with
        ``return_distance_matrix=True``. This is what medoid selection needs: a
        medoid is the cluster member minimising total distance *under the learned
        metric*, so it cannot be recovered from ``labels`` and ``linkage`` alone.
        ``None`` otherwise -- it is memory-heavy (``n_cells²`` float64).
    model : object or None
        The **trained metric network** itself (a ``torch.nn.Module``), populated
        only for a per-cell LMNN mode called with ``return_model=True``. It is
        what makes "did these two trainings produce the same metric?" an
        answerable question from outside the library: two learned distance
        matrices can be compared, but a difference between them cannot be
        attributed without the weights. Returned rather than written, so the
        caller decides on persistence (``torch.save(res.model.state_dict(), …)``).
        ``None`` otherwise.
    """

    labels: np.ndarray
    n_clusters: int
    mode: str
    linkage: np.ndarray | None = None
    metadata: pd.DataFrame | None = None
    diagnostics: dict = field(default_factory=dict)
    distance_matrix: np.ndarray | None = None
    model: object | None = None

    def to_frame(self) -> pd.DataFrame:
        """Return a DataFrame of the metadata (if any) plus a ``cluster_label`` column."""
        if self.metadata is not None:
            out = self.metadata.reset_index(drop=True).copy()
        else:
            out = pd.DataFrame({"cell_id": np.arange(len(self.labels))})
        out["cluster_label"] = self.labels
        return out


@dataclass
class SupervisionResult:
    """Result of :func:`compute_supervision`: the label signal that LMNN trains on.

    Attributes
    ----------
    labels : pandas.DataFrame
        Canonical per-cell label table with columns
        ``cell_id, latitude, longitude, cluster_label``.
    kind : str
        ``"koppen_geiger"``, ``"ecoregions"`` or ``"output"`` -- or ``"given"`` for labels
        handed to ``create_clusters(supervision=)`` as a table, CSV or array.
    n_classes : int
        Number of distinct supervision classes.
    labels_csv : str or None
        Path to the on-disk labels CSV the generator wrote.
    """

    labels: pd.DataFrame
    kind: str
    n_classes: int
    labels_csv: str | None = None

    @property
    def y(self) -> np.ndarray:
        """The raw ``cluster_label`` values (KG codes / ECO_IDs / 1..K), shape ``(n_cells,)``."""
        return self.labels["cluster_label"].to_numpy()

    @property
    def encoded_y(self) -> np.ndarray:
        """``y`` factorized to contiguous integers ``0..n_classes-1``.

        The torch LMNN trainers (lowrank/diagonal) require contiguous integer classes,
        and KG/ecoregion codes are non-contiguous, so this is the form to feed them.
        """
        return pd.factorize(self.labels["cluster_label"])[0]


@dataclass
class CreateClustersResult:
    """The result of :func:`create_clusters`: the files, labels, mappings and grid description.

    Attributes
    ----------
    netcdf_files : dict
        ``{variable: path}`` — the cluster NetCDFs on the reduced grid. These are
        the files the vegetation model runs on.
    labels : pandas.DataFrame
        Per-cell assignment: ``cell_id, latitude, longitude, cluster_label``, one
        row per valid cell of the *original* grid.
    labels_csv : str
        Path the label table was written to.
    id_mapping_csv : str or None
        ``cluster_id_mapping_{K}.csv`` — links each reduced-grid cell back to the
        original cells it stands for. Required for reconstruction. ``None`` for
        ``cell_selection="distributed"``, whose map is ``distributed_mapping_csv``.
    compact_map_csv : str or None
        ``cluster_compact_map_{K}.csv`` — the row map needed for correct longitude
        slicing when the reduced grid is large relative to the original one.
        ``None`` if the grid writer did not produce it.
    registry : DataRegistry
        Registry for the original grid, carried so reconstruction needs no
        re-loading.
    n_clusters : int
        Number of clusters actually produced.
    mode : str
        ``"euclidean"`` or ``"lmnn"``.
    cell_selection : str
        How each cluster's cell(s) were chosen: ``"medoid"``, ``"centroid"``,
        ``"random"`` or ``"distributed"``.
    placement : str
        Where each cell was written: ``"native"`` (at the latitude of the cell whose
        climate it carries; longitudes are packed, except for ``"distributed"``, which
        keeps both coordinates) or ``"cluster_center"`` (the pre-0.3.0 layout for
        medoid/centroid, at the cluster's centre latitude). ``slot_sources`` lists every
        written cell's position and the position of its source cell.
    output_dir : str
        Directory holding all of the above.
    cells_per_cluster : int
        Real cells written per cluster: 1, except ``cells_per_cluster`` for
        ``cell_selection="distributed"``.
    patches_per_cell : int
        What to set as the vegetation model's patch count (LPJmL's ``npatch``) for
        this grid: the ``npatch`` budget divided by ``cells_per_cluster``.
    selected_cells : pandas.DataFrame
        Which original cells stand for each cluster: ``cluster_label, cell_id,
        latitude, longitude, slot`` — one row per written cell (``slot`` counts
        within the cluster, so a small cluster's repeated cells are visible).
    distributed_mapping_csv : str or None
        ``cluster_distributed_mapping_{K}.csv`` — where each distributed slot sits on
        the written grid. Only for ``cell_selection="distributed"``.
    supervision : SupervisionResult or None
        The label signal the metric was trained on (LMNN mode only).
    feature_columns : list of str
        Feature columns that survived filtering and were clustered on.
    features : pandas.DataFrame or None
        The per-cell feature table the cells were clustered on: ``cell_id, latitude,
        longitude`` followed by ``feature_columns`` (standardized, de-correlated, PCA-filtered),
        one row per valid cell in the order of ``labels``. Use it to cut one tree at several
        cluster counts with :func:`cluster_matrix`, or to inspect the features. ``None`` when
        no feature table was built (a drawn cell choice from :func:`create_regions`) and for a
        result read back by :func:`load_clusters`.
    diagnostics : dict
        Mode-specific diagnostics (LMNN training info, feature counts, timings).
    learned_metric_dir : str or None
        Where the distance metric this run trained was saved (``<output_dir>/learned_metric``);
        :func:`load_metric` reads it back, and ``create_clusters(learned_metric=...)`` applies
        it to a new run without training again. ``None`` when no metric was trained here.
    """

    netcdf_files: dict[str, str]
    labels: pd.DataFrame
    labels_csv: str
    id_mapping_csv: str | None
    compact_map_csv: str | None
    registry: object
    n_clusters: int
    mode: str
    cell_selection: str
    output_dir: str
    supervision: SupervisionResult | None = None
    feature_columns: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    cells_per_cluster: int = 1
    patches_per_cell: int | None = None
    selected_cells: pd.DataFrame | None = None
    distributed_mapping_csv: str | None = None
    placement: str = "native"
    learned_metric_dir: str | None = None
    features: pd.DataFrame | None = None

    @property
    def cluster_files(self) -> list[str]:
        """The written cluster NetCDF paths (without the mapping-CSV entries)."""
        return [p for k, p in sorted(self.netcdf_files.items()) if not k.startswith("__")]

    @property
    def slot_sources(self) -> pd.DataFrame:
        """Where every written cell sits, and where its data comes from: one row per slot.

        Columns ``slot, cluster_label, cell_id, source_latitude, source_longitude,
        grid_latitude, grid_longitude, at_source``. ``source_*`` is the original cell whose
        climate, soil depth and static fields the slot carries (with ``"medoid"`` and
        ``"centroid"`` the soil code of the LPJmL layout is the most common one of the
        slot's cluster, not the source cell's); ``grid_*`` is where the slot sits in the
        written reduced-grid files; ``at_source`` is False where the two differ.

        **Why it matters.** Anything that finds a cell's data *by coordinate* -- a NetCDF
        input of the model, a lookup of your own -- reads the place at ``grid_*``, which is
        right only where ``at_source`` is True. With ``cell_selection="distributed"`` that is
        every slot except the repeats of a region with fewer cells than draws (each repeat sits
        at the next free longitude; 2 317 of 16 850 slots at 674 regions x 25 on the global
        half-degree grid). With ``"medoid"``/``"centroid"``/``"random"`` the cells are packed
        into rows, so the latitude is the source's but the longitude generally is not.
        :func:`subset_inputs` writes each slot's *source* values at its grid position, which is
        the safe way to bring any other input onto the reduced grid.

        Raises :class:`ValueError` for a ``placement="cluster_center"`` grid, which records no
        per-slot position.
        """
        return _slot_sources(self)

    @property
    def representative(self) -> str:
        """Deprecated former name of :attr:`cell_selection`."""
        warnings.warn(
            "CreateClustersResult.representative is deprecated; use .cell_selection.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cell_selection

    def __repr__(self) -> str:
        return (
            f"CreateClustersResult(n_clusters={self.n_clusters}, n_cells={len(self.labels)}, "
            f"mode={self.mode!r}, cell_selection={self.cell_selection!r}, "
            f"placement={self.placement!r}, "
            f"cells_per_cluster={self.cells_per_cluster}, patches_per_cell={self.patches_per_cell}, "
            f"{len(self.cluster_files)} NetCDF files in {self.output_dir!r})"
        )


@dataclass
class ReconstructResult:
    """Result of :func:`reconstruct_original_grid`.

    Attributes
    ----------
    files : dict
        ``{source_file: reconstructed_path}`` for every input reconstructed.
    output_dir : str
        Directory the reconstructed NetCDFs were written to.
    kind : str
        Which reconstruction path ran: ``"output"``, ``"cluster"`` or
        ``"distributed"``.
    """

    files: dict[str, str]
    output_dir: str
    kind: str

    @property
    def path(self) -> str:
        """The single reconstructed file, when exactly one input was given."""
        if len(self.files) != 1:
            raise ValueError(
                f"{len(self.files)} files were reconstructed; use .files instead of .path."
            )
        return next(iter(self.files.values()))


def _slot_sources(result: CreateClustersResult) -> pd.DataFrame:
    columns = [
        "slot",
        "cluster_label",
        "cell_id",
        "source_latitude",
        "source_longitude",
        "grid_latitude",
        "grid_longitude",
    ]
    if result.distributed_mapping_csv is not None:
        m = pd.read_csv(result.distributed_mapping_csv)
        table = pd.DataFrame(
            {
                "slot": m["cell_index"],
                "cluster_label": m["cluster_label"],
                "cell_id": m["cell_id"],
                "source_latitude": m["original_latitude"],
                "source_longitude": m["original_longitude"],
                "grid_latitude": m["grid_latitude"],
                "grid_longitude": m["grid_longitude"],
            }
        )
    else:
        placement = result.netcdf_files.get("__placement__")
        if placement is None or not os.path.exists(placement):
            raise ValueError(
                "This reduced grid records no per-slot position: it was built with "
                "placement='cluster_center', the layout before 0.3.0. Rebuild it with the "
                "default placement='native' to get slot_sources."
            )
        from ..io.subset import _lattice

        _, lon_axis = _lattice(result)
        placed = pd.read_csv(placement)
        source_ids = (
            result.selected_cells.drop_duplicates("cluster_label").set_index("cluster_label")[
                "cell_id"
            ]
            if result.selected_cells is not None
            else None
        )
        rows = []
        for r in placed.itertuples(index=False):
            for j in range(int(r.n_repeat)):
                rows.append(
                    (
                        int(r.cluster_label),
                        None if source_ids is None else int(source_ids.loc[r.cluster_label]),
                        float(r.source_lat),
                        float(r.source_lon),
                        float(r.grid_lat),
                        float(lon_axis[int(r.column_start) + j]),
                    )
                )
        table = pd.DataFrame(rows, columns=columns[1:])
        table.insert(0, "slot", np.arange(len(table)))
    lon_s = table["source_longitude"].where(
        table["source_longitude"] < 180, table["source_longitude"] - 360
    )
    lon_g = table["grid_longitude"].where(
        table["grid_longitude"] < 180, table["grid_longitude"] - 360
    )
    table["at_source"] = np.isclose(table["source_latitude"], table["grid_latitude"], atol=1e-4) & (
        np.isclose(lon_s, lon_g, atol=1e-4)
    )
    return table[[*columns, "at_source"]].reset_index(drop=True)
