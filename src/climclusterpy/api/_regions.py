""":func:`create_regions`: clusters given by a partition instead of a clustering."""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

from ._common import _SAMPLED_CELL_CHOICES, _limits_threads, logger
from ._inputs import (
    _check_before_run,
    _generic_feature_defaults,
    _input_spec,
    _load_input,
    _resolve_climate_variables,
    _source_spacing,
)
from ._reduced_grid import (
    _check_static_placement,
    _extra_static_fields,
    _finalize_reduced_grid,
    _resolve_candidate_cells,
    _resolve_cell_budget,
    _resolve_write_fields,
    _write_cluster_labels_csv,
)
from ._results import CreateClustersResult, SupervisionResult
from ._supervision import _aligned_supervision_labels, compute_supervision
from ._validate import (
    _refuse_without_effect,
    _require_feature_options,
    _require_fraction,
    _require_installed,
    _require_koppen_rules,
    _require_n_jobs,
    _require_seed,
    _resolve_cell_selection,
    _resolve_placement,
)

#: The column names a multi-K labels table uses, one per cut: ``cluster_k674`` and so on.
_CUT_COLUMN = re.compile(r"^cluster_k(\d+)$")


def _choose_partition_column(frame, column, fraction, n_cells: int, source: str):
    """``frame`` with the chosen cut in ``cluster_label``, and a description of the choice.

    A labels table holds either one partition (``cluster_label``) or several cuts of one
    dendrogram (``cluster_k7``, ``cluster_k21``, ...). ``column`` names the cut; ``fraction``
    takes the cut whose region count is nearest ``fraction * n_cells``.
    """
    if column is not None and fraction is not None:
        raise ValueError("Pass column= or fraction= to pick the partition's column, not both.")
    if column is not None:
        if column not in frame.columns:
            raise ValueError(f"{source} has no column {column!r}; it has {list(frame.columns)}.")
        chosen, why = column, f"column {column!r}"
    elif fraction is not None:
        _require_fraction("fraction", fraction)
        cuts = [c for c in frame.columns if _CUT_COLUMN.match(str(c)) or c == "cluster_label"]
        if not cuts:
            raise ValueError(
                f"fraction= picks one of a table's cluster_k<N> columns (or cluster_label), and "
                f"{source} has none; it has {list(frame.columns)}."
            )
        wanted = fraction * n_cells
        counts = {c: int(frame[c].nunique(dropna=True)) for c in cuts}
        # Nearest region count; on a tie the finer cut, which is the more faithful one.
        chosen = min(cuts, key=lambda c: (abs(counts[c] - wanted), -counts[c]))
        why = (
            f"column {chosen!r}, {counts[chosen]} regions = "
            f"{100.0 * counts[chosen] / n_cells:.3f} % of {n_cells} cells, the nearest of "
            f"{sorted(counts.values())} to fraction={fraction:g}"
        )
        logger.debug("Partition from %s: %s", source, why)
    else:
        if "cluster_label" in frame.columns:
            return frame, None
        cuts = [c for c in frame.columns if _CUT_COLUMN.match(str(c))]
        if cuts:
            raise ValueError(
                f"{source} holds several cuts ({cuts}) and no 'cluster_label' column. Pick one "
                "with column='<name>', or with fraction=<share of cells> for the cut nearest "
                "that many regions."
            )
        raise ValueError(
            f"{source} has no 'cluster_label' column (it has {list(frame.columns)}). That is the "
            "column name every climclusterpy partition table uses, including the ones "
            "compute_supervision writes. Name another column with column='<name>'."
        )
    keep = [c for c in frame.columns if c != "cluster_label" or c == chosen]
    picked = frame[keep].rename(columns={chosen: "cluster_label"})
    return picked, why


def _whole_number_labels(labels, source: str) -> np.ndarray:
    """Region labels as given, after checking that they are whole numbers from 0 upwards.

    The grid writers number regions with integers; text, fractions, negative numbers and
    missing values were dropped, truncated or merged further down without a message.
    """
    values = np.asarray(labels)
    numeric = pd.to_numeric(pd.Series(values.ravel()), errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(numeric) | (numeric < 0) | (numeric != np.floor(numeric))
    bad |= numeric > np.iinfo(np.int32).max
    if bad.any():
        examples = list(dict.fromkeys(str(v) for v in values.ravel()[bad]))[:5]
        raise ValueError(
            f"{source}: region labels must be whole numbers from 0 to {np.iinfo(np.int32).max}; "
            f"{int(bad.sum())} label(s) are not, e.g. {examples}. Number the regions first, for "
            "example with pandas.factorize(labels)[0], and keep the table of names."
        )
    return values


def _region_labels(
    partition,
    features_df: pd.DataFrame,
    *,
    climate_df,
    registry,
    ecoregions_shapefile: str | None,
    ecoregion_id_column: str,
    cold_threshold: float,
    output_dir: str,
    ecoregion_min_cells: int = 0,
    koppen_rules: str = "peel2007",
    column: str | None = None,
    fraction: float | None = None,
) -> tuple[np.ndarray, SupervisionResult | None, str]:
    """Coerce whatever the caller passed as ``partition`` into labels in ``features_df`` row order.

    Returns ``(labels, supervision_or_None, description)``. Four input forms, in precedence order:
    a :class:`SupervisionResult`, one of the two literals ``"koppen_geiger"`` / ``"ecoregions"``
    (computed here), a path to a labels CSV, a DataFrame, or a bare array.

    Every form that carries a ``cell_id`` is aligned **by** ``cell_id`` rather than by row order.
    That is not defensiveness: :func:`~climclusterpy.supervision.koppen_geiger.assign_cells_to_koppen_geiger`
    drops cells it cannot classify, so a Köppen–Geiger table is routinely *shorter* than the grid,
    and a length check would pass on a table that is silently misaligned. A bare array is the one
    form with nothing to align on, so it is length-checked and documented as positional.
    """
    if isinstance(partition, os.PathLike):
        partition = os.fspath(partition)
    if (column is not None or fraction is not None) and not (
        isinstance(partition, pd.DataFrame)
        or (isinstance(partition, str) and partition not in {"koppen_geiger", "ecoregions"})
    ):
        raise ValueError(
            "column= and fraction= pick a column of a labels table (a CSV path or a DataFrame); "
            f"they have no effect on partition={_short_repr(partition)}."
        )
    if isinstance(partition, SupervisionResult):
        return (
            _aligned_supervision_labels(partition, features_df),
            partition,
            f"{partition.kind} ({partition.n_classes} classes, supplied)",
        )

    if isinstance(partition, str) and partition in {"koppen_geiger", "ecoregions"}:
        if partition == "koppen_geiger":
            supervision = compute_supervision(
                "koppen_geiger",
                features=climate_df,
                cold_threshold=cold_threshold,
                koppen_rules=koppen_rules,
                output_dir=os.path.join(output_dir, "partition"),
            )
        else:
            if not ecoregions_shapefile:
                raise ValueError(
                    "partition='ecoregions' needs ecoregions_shapefile=<path to "
                    "Ecoregions2017.shp or equivalent>. The polygons are external data; the "
                    "package does not ship them."
                )
            supervision = compute_supervision(
                "ecoregions",
                registry=registry,
                ecoregions_shapefile=ecoregions_shapefile,
                ecoregion_id_column=ecoregion_id_column,
                ecoregion_min_cells=ecoregion_min_cells,
                output_dir=os.path.join(output_dir, "partition"),
            )
        return (
            _aligned_supervision_labels(supervision, features_df),
            supervision,
            f"{supervision.kind} ({supervision.n_classes} classes, computed here)",
        )

    if isinstance(partition, str):
        if not os.path.exists(partition):
            raise ValueError(
                f"partition={partition!r} is neither 'koppen_geiger', 'ecoregions', nor an "
                "existing labels CSV."
            )
        frame = pd.read_csv(partition)
        source = f"labels CSV {os.path.basename(partition)}"
    elif isinstance(partition, pd.DataFrame):
        frame, source = partition, "labels DataFrame"
    else:
        y = np.asarray(partition)
        if y.ndim != 1:
            raise ValueError(f"partition array must be 1-D; got shape {y.shape}.")
        if len(y) != len(features_df):
            raise ValueError(
                f"partition has {len(y)} labels for {len(features_df)} valid grid cells. A bare "
                "array is matched POSITIONALLY and there is nothing to align on — pass a "
                "DataFrame or CSV with a 'cell_id' column if the orders may differ."
            )
        return _whole_number_labels(y, "partition"), None, f"array of {len(y)} labels (positional)"

    frame, chosen = _choose_partition_column(frame, column, fraction, len(features_df), source)
    if chosen is not None:
        source = f"{source}, {chosen}"
    if "cell_id" not in frame.columns:
        if len(frame) != len(features_df):
            raise ValueError(
                f"{source} has {len(frame)} rows for {len(features_df)} valid grid cells and no "
                "'cell_id' column to align on."
            )
        return _whole_number_labels(frame["cluster_label"].to_numpy(), source), None, source

    duplicated = frame["cell_id"][frame["cell_id"].duplicated()]
    if len(duplicated):
        raise ValueError(
            f"{source} names {duplicated.nunique()} cell id(s) more than once (e.g. "
            f"{duplicated.iloc[0]}); each cell must have one region."
        )
    merged = features_df[["cell_id"]].merge(
        frame[["cell_id", "cluster_label"]], on="cell_id", how="left", validate="one_to_one"
    )
    if merged["cluster_label"].isna().any():
        n_missing = int(merged["cluster_label"].isna().sum())
        raise ValueError(
            f"{source} covers only {len(merged) - n_missing} of {len(merged)} valid grid cells "
            f"({n_missing} without a label). Every cell must belong to a region, or the reduced "
            "grid silently describes a smaller grid than the one you will reconstruct onto."
        )
    return _whole_number_labels(merged["cluster_label"].to_numpy(), source), None, source


def _short_repr(value) -> str:
    text = repr(value) if isinstance(value, str) else type(value).__name__
    return text if len(text) <= 60 else text[:57] + "..."


def _feature_space_medoids(
    X: np.ndarray, labels: np.ndarray, candidates: np.ndarray | None = None
) -> dict[int, int]:
    """``{label: row index}`` — each region's medoid under the plain Euclidean feature distance.

    The same rule :func:`~climclusterpy.clustering.medoid.select_medoids` applies, and literally
    that function: the distance block is built per region and handed to it, so the definition of a
    medoid lives in one place. What differs is that no global ``n x n`` matrix is ever formed —
    on a 67 420-cell grid that matrix is 18 GB, which is the memory wall this route exists to
    avoid. Peak memory here is the largest single region squared.
    """
    from scipy.spatial.distance import pdist, squareform

    from ..clustering.medoid import select_medoids

    medoids: dict[int, int] = {}
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        if members.size == 1:
            medoids[int(label)] = int(members[0])
            continue
        block = squareform(pdist(X[members]))
        inner = select_medoids(
            block,
            np.zeros(members.size, dtype=int),
            None if candidates is None else candidates[members],
        )[0]
        medoids[int(label)] = int(members[inner])
    return medoids


@_limits_threads
def create_regions(
    climate_input=None,
    partition=None,
    *,
    climate=None,
    static=None,
    land_mask=None,
    grid=None,
    column: str | None = None,
    fraction: float | None = None,
    ecoregions_shapefile: str | None = None,
    ecoregion_id_column: str = "ECO_ID",
    ecoregion_min_cells: int = 0,
    cold_threshold: float = 0.0,
    koppen_rules: str = "peel2007",
    cell_selection: str | None = None,
    placement: str = "native",
    output_dir: str = "./climregion_output",
    n_repeat: int = 1,
    npatch: int = 250,
    cells_per_cluster: int | None = None,
    seed: int | None = 0,
    climate_variables=None,
    correlation_threshold: float = 0.9,
    pca_variance_threshold: float = 0.95,
    pca_contrib_threshold: float = 0.01,
    onehot_scaling: str = "zscore",
    aridity_index: str = "peel2007",
    correlation_ignores_constant: bool = True,
    min_grid_spacing: float | None = None,
    n_jobs: int = -1,
    preload_climate: bool = True,
    overwrite: bool = True,
    write_fields=None,
    representative: str | None = None,
    drop_leap_days: bool = False,
    candidate_cells=None,
) -> CreateClustersResult:
    """Build a reduced grid from an existing map of regions, without learning a distance or clustering.

    This is the cheapest route the package offers, and the one to reach for when there is no
    historic run of the model to supervise a distance with and no appetite for the clustering step
    either. An existing categorical map — a Köppen–Geiger climate classification, a published
    ecoregion map, a management-unit or country layer of your own — *is* the partition. Every cell
    keeps the class the map gives it, one selected cell is chosen per class, and the result
    is the same :class:`CreateClustersResult` :func:`create_clusters` returns, so
    :func:`reconstruct_original_grid` consumes it unchanged.

    **The number of regions comes from the map; it is counted, not requested.** To get, say,
    1 % of the cells from a saved table that holds several cuts of one dendrogram (columns
    ``cluster_k7`` … ``cluster_k21320``), pass ``fraction=0.01`` and the cut nearest that many
    regions is used and reported, or name the cut with ``column="cluster_k674"``.

    What it does **not** do is as important as what it does. No metric is trained, so there is no
    seed, no supervision signal, no rank and no training time. No dendrogram is built, so there is
    no :math:`O(n^2)` distance matrix and no memory ceiling from one. On the global half-degree
    land grid that is the difference between an 18 GB array and none at all.

    The feature table and the cell extraction still read the climate input. Run this as a
    batch job on a compute node, not on a login node (see "Memory, time and threads" in the
    installation guide). The exception is a saved label table with
    ``cell_selection="distributed"`` and ``write_fields`` naming no climate field: then no
    climate is read at all and the call takes seconds.

    Parameters
    ----------
    climate_input : GenericInputs, DataPaths, dict or str, optional
        As :func:`create_clusters`; or describe the input with ``climate=``, ``static=``,
        ``land_mask=`` and ``grid=``, as there.
    partition : SupervisionResult, str, pandas.DataFrame or array-like
        The map. One of:

        * a :class:`SupervisionResult` — what :func:`compute_supervision` returns;
        * ``"koppen_geiger"`` — derive the 30 Köppen–Geiger classes from ``climate_input`` itself
          and use them. Nothing external is needed, and because the classification is a function
          of climate alone it can be recomputed under a future climate;
        * ``"ecoregions"`` — rasterise ``ecoregions_shapefile`` onto the grid and use the polygons;
        * a path to a labels CSV with ``cell_id`` and ``cluster_label`` columns -- or with
          another label column, or several (``cluster_k7``, ``cluster_k21``, ...), picked with
          ``column`` or ``fraction``;
        * a :class:`pandas.DataFrame` with the same columns;
        * a 1-D array of labels, one per valid grid cell, matched **positionally**.

        There is deliberately no ``n_clusters`` parameter. The number of regions is a property of
        the map, it is *counted* rather than requested, and a map whose classes do not all occur
        on your grid simply has fewer. Compare :attr:`CreateClustersResult.n_clusters` against what
        you expected rather than asserting it up front.
    column : str, optional
        A labels table only (CSV path or DataFrame): the column holding the region labels, when
        it is not ``cluster_label`` -- e.g. ``"cluster_k674"`` in a table with one column per
        cut. Give this or ``fraction``, not both.
    fraction : float, optional
        A labels table only: use the cut whose number of regions is nearest ``fraction`` times
        the number of valid cells, among the table's ``cluster_k<N>`` columns (and
        ``cluster_label``). ``fraction=0.01`` on the 67 420-cell half-degree land grid picks
        ``cluster_k674``. The chosen column and its share are logged and recorded in
        ``diagnostics["partition_source"]``.
    ecoregions_shapefile : str, optional
        ``partition="ecoregions"`` only, and required there: path to the ecoregion polygons
        (e.g. the WWF/RESOLVE ``Ecoregions2017.shp``; the package does not ship them). Needs
        the ``[ecoregions]`` extra. Each land cell gets the polygon its centre falls in or on,
        and a cell in no polygon gets the nearest one. A labels CSV already present in
        ``<output_dir>/partition`` is reused only when it was made from the same grid,
        shapefile and settings. Ignored for every other ``partition``.
    ecoregion_id_column : str, optional
        ``partition="ecoregions"`` only: the attribute column of the shapefile that holds the
        region id (default ``"ECO_ID"``). Its values become the region labels, so they must
        be numbers that convert to integers.
    ecoregion_min_cells : int, optional
        ``partition="ecoregions"`` only: merge every ecoregion with fewer cells than this into
        the nearest larger one, as ``create_clusters`` does for its training classes (see
        :func:`climclusterpy.supervision.merge_small_ecoregions`). Default ``0``: the map is
        used as it is, one region per ecoregion.
    cold_threshold : float, optional
        ``partition="koppen_geiger"`` only: the coldest-month mean temperature, in °C, that
        separates temperate (C) from continental (D) climates (default 0.0; -3.0 is the
        other common convention). A cell is temperate when its coldest month is warmer
        than this. Ignored for every other ``partition``.
    koppen_rules : str, optional
        ``partition="koppen_geiger"`` only: ``"peel2007"`` (default since 0.7.0; Peel et al.
        2007 as used by Beck et al. 2018, 2023) or ``"climclusterpy-0.6"`` (the rules of 0.6
        and earlier). See :func:`climclusterpy.supervision.classify_koppen_from_features`.
    cell_selection : str, optional
        How each region's one cell is chosen. ``"centroid"`` (the default) takes the member nearest
        its region's centroid in feature space — :math:`O(nd)`, no distance matrix, and the choice
        that keeps this route cheap end to end. ``"medoid"`` takes the member minimising the sum of
        distances to the other members of its region, which is the rule :func:`create_clusters`
        uses for a learned metric; here the distance is the plain Euclidean one on the same
        features, computed one region at a time, so peak memory is the largest region squared.
        ``"random"`` and ``"distributed"`` draw cells instead of computing them, as
        in :func:`create_clusters`: one random member, or ``cells_per_cluster`` random members
        each run with ``npatch // cells_per_cluster`` patches. They are sampling designs — the point is that nothing about the region has to be summarised to
        pick them — so with these two **no feature table is built** (unless the partition is
        ``"koppen_geiger"``, which is computed from climate). On a daily global forcing that is
        the difference between minutes and hours.
    placement : {"native", "cluster_center"}, optional
        As :func:`create_clusters`: where a ``"centroid"`` or ``"medoid"`` cell is written.
        ``"native"`` (default) puts it at the latitude of the cell whose climate it carries,
        with the longitudes of a row packed side by side;
        ``"cluster_center"`` is the layout before 0.3.0, kept to reproduce earlier grids.
    output_dir : str, optional
        Where the NetCDFs, label table and mapping CSVs are written (default
        ``"./climregion_output"``; created if missing). A partition computed here
        (``"koppen_geiger"`` or ``"ecoregions"``) is written to its ``partition``
        subfolder.
    n_repeat : int, optional
        As :func:`create_clusters`: copies of the one chosen cell written per region
        (default 1). Must be 1 with ``cell_selection="distributed"``.
    npatch, cells_per_cluster, seed : int, optional
        As :func:`create_clusters`: the patch budget per region (default 250), the member
        cells per region for ``"distributed"`` (required there, must divide ``npatch``), and
        the seed of the cell draw of ``"random"``/``"distributed"`` (default 0, so the same
        call draws the same cells; ``None`` draws afresh). Nothing else here is random, so
        with ``"centroid"`` or ``"medoid"`` it changes nothing.
    climate_variables : sequence of str, optional
        Climate variables to summarize into features, from ``"tas"``, ``"pr"``, ``"rsds"``,
        ``"rlds"``, ``"hurs"`` and ``"spei"``. Defaults to ``("tas", "pr", "rsds", "rlds",
        "hurs")``, leaving out ``"hurs"`` when the input has no humidity file. An unknown
        name, or ``"hurs"`` without a humidity file, raises :class:`ValueError`, as in
        :func:`create_clusters`. Not used when no feature table is built (see
        ``cell_selection``).
    correlation_threshold, pca_variance_threshold, pca_contrib_threshold : float, optional
        Feature-filtering thresholds, as in :func:`create_clusters` (defaults 0.9, 0.95 and
        0.01): drop features correlated above ``correlation_threshold``, keep components
        explaining ``pca_variance_threshold`` of variance, and drop features contributing
        less than ``pca_contrib_threshold``. Each must be a fraction in ``(0, 1]``
        (``[0, 1]`` for ``pca_contrib_threshold``).
    onehot_scaling, aridity_index, correlation_ignores_constant : optional
        Feature options, as in :func:`create_clusters` (defaults ``"zscore"``, ``"peel2007"``
        and ``True``; ``aridity_index="climclusterpy-0.6"`` and
        ``correlation_ignores_constant=False`` reproduce the features of 0.7.0 and earlier).
    min_grid_spacing : float, optional
        As :func:`create_clusters`: ``placement="cluster_center"`` only, the minimum latitude
        spacing of the reduced grid, in degrees (default 0.1); must be positive. Refused
        under ``placement="native"``.
    n_jobs : int, optional
        As :func:`create_clusters`: workers for reading the cells (default ``-1``: the cores
        of the job).
    preload_climate : bool, optional
        As :func:`create_clusters`: kept for compatibility; it only decides whether
        double-precision input is written in single precision (default ``True``).
    overwrite : bool, optional
        As :func:`create_clusters`: recompute and overwrite existing outputs in
        ``output_dir`` (default ``True``). ``False`` keeps a NetCDF that an identical earlier run wrote (same cells, same values: an interrupted run can be resumed) and raises for any other existing file.
    write_fields : sequence of str, optional
        As :func:`create_clusters`: write only these input fields (default all of them).
        ``write_fields=("soil_code",)`` with ``cell_selection="distributed"`` builds the grid
        and the mapping without reading any climate. A static field of your own input works
        the same way, for example ``write_fields=("soil",)``.

    representative : str, optional
        Deprecated former name of ``cell_selection`` (same values), which raises a
        :class:`DeprecationWarning`. Giving both is an error.
    drop_leap_days : bool, optional
        Daily input on a standard calendar contains 29 February, which LPJmL and other models
        with a 365-day year cannot read. By default the written files keep the input's
        calendar and all days, and the run warns once. With ``True`` the written climate files
        have no 29 February and a 365-day (``noleap``) calendar. The clusters do not change:
        the features already skip 29 February. Monthly input and input on a 365-day calendar
        are written as they are.
    candidate_cells : xarray.DataArray or array of bool, optional
        Restrict which cells may be chosen to stand for a cluster. Either a 2-D field on the
        input's latitude and longitude (true or non-zero = may be chosen; missing = may not),
        or one value per cell in ``cell_id`` order. For example
        ``xarray.open_dataset("landfrac.nc")["landfrac"] >= 0.05`` keeps cells with very
        little land from representing others. Every cell still belongs to its cluster and is
        reconstructed; only the choice of the simulated cell changes. With ``"centroid"`` and
        ``"medoid"`` the best candidate is taken, with ``"random"`` and ``"distributed"``
        the draw is among candidates (a cluster with few candidates then repeats them). A
        cluster without any candidate falls back to all its members, with a warning.
        Default ``None``: every cell may be chosen.

    Returns
    -------
    CreateClustersResult
        With ``mode="regions"``, ``n_clusters`` set to the number of regions actually found, and
        ``supervision`` carrying the map when one was computed or supplied.

    Raises
    ------
    ValueError
        On an unknown ``cell_selection``; an invalid ``npatch`` / ``cells_per_cluster`` /
        ``n_repeat`` combination; ``partition="ecoregions"`` without ``ecoregions_shapefile``; a string ``partition``
        that is neither a known name nor an existing file; a labels table without a
        ``cluster_label`` column, or one that leaves any valid cell unlabelled; a bare array
        of the wrong length; or more regions than valid cells.
    ImportError
        For ``partition="ecoregions"`` without the ``[ecoregions]`` extra.

    Notes
    -----
    **This is not a cheaper version of supervising a learned distance with the same map.** Passing
    a Köppen–Geiger map to :func:`create_clusters` as supervision trains a distance to agree with
    those zones and then clusters the grid into however many clusters you ask for; the zones
    themselves are never the partition. Here they are. The two answer different questions and, on
    the global grid, give materially different accuracy.

    **The regions of a published map are not balanced.** A clustering produces clusters sized by
    the algorithm; a map produces whatever the cartographers drew. In the WWF/RESOLVE Ecoregions
    2017 layer on a half-degree land grid, 31 of the 815 regions present are a single grid cell —
    which those cells then reconstruct exactly, for no reason connected to the method — while
    ECO_ID 0, "rock and ice", is one region of 2 112 cells stretching from Patagonia to northern
    Greenland. Read the class-size distribution in ``diagnostics`` before reading the score.

    Examples
    --------
    >>> from climclusterpy import create_regions, reconstruct_original_grid
    >>> regions = create_regions("climate/", "koppen_geiger", output_dir="reduced_grid/")
    >>> regions.n_clusters                                        # doctest: +SKIP
    30
    >>> # run the vegetation model on reduced_grid/, then:
    >>> full = reconstruct_original_grid("model_out/", clusters=regions)   # doctest: +SKIP
    """
    climate_input = _input_spec(climate_input, climate, static, land_mask, grid, "create_regions")
    if partition is None:
        raise TypeError(
            "create_regions() needs partition= (the region map: 'koppen_geiger', "
            "'ecoregions', a label table, or an array of labels)."
        )
    cell_selection = _resolve_cell_selection(
        cell_selection, representative, "centroid", "create_regions"
    )
    if cell_selection not in {"centroid", "medoid", *_SAMPLED_CELL_CHOICES}:
        raise ValueError(
            "cell_selection must be 'centroid', 'medoid', 'random' or 'distributed'; got "
            f"{cell_selection!r}. There is no 'auto' here because there is no learned metric to "
            "fall back from — the choice is always available and is always the caller's."
        )
    cells_per_cluster, patches_per_cell = _resolve_cell_budget(
        cell_selection, npatch, cells_per_cluster, n_repeat
    )
    _require_koppen_rules(koppen_rules)
    _require_feature_options(onehot_scaling, aridity_index, correlation_ignores_constant)
    _require_fraction("correlation_threshold", correlation_threshold)
    _require_fraction("pca_variance_threshold", pca_variance_threshold)
    _require_fraction("pca_contrib_threshold", pca_contrib_threshold, allow_zero=True)
    min_grid_spacing = _resolve_placement(
        placement, cell_selection, min_grid_spacing, "create_regions"
    )
    _require_n_jobs(n_jobs)
    _require_seed(seed)
    is_koppen = isinstance(partition, str) and partition == "koppen_geiger"
    is_ecoregions = isinstance(partition, str) and partition == "ecoregions"
    if not is_ecoregions:
        _refuse_without_effect(
            "create_regions",
            f"for partition={_short_repr(partition)} (they configure partition='ecoregions')",
            {
                "ecoregions_shapefile": (ecoregions_shapefile, None),
                "ecoregion_id_column": (ecoregion_id_column, "ECO_ID"),
                "ecoregion_min_cells": (ecoregion_min_cells, 0),
            },
        )
    else:
        _require_installed("geopandas", "partition='ecoregions'", "ecoregions")
    if not is_koppen:
        _refuse_without_effect(
            "create_regions",
            f"for partition={_short_repr(partition)} (they configure partition='koppen_geiger')",
            {"cold_threshold": (cold_threshold, 0.0), "koppen_rules": (koppen_rules, "peel2007")},
        )
    if cell_selection in _SAMPLED_CELL_CHOICES and not is_koppen:
        _refuse_without_effect(
            "create_regions",
            f"with cell_selection={cell_selection!r}, which builds no feature table",
            {
                "climate_variables": (climate_variables, None),
                "correlation_threshold": (correlation_threshold, 0.9),
                "pca_variance_threshold": (pca_variance_threshold, 0.95),
                "pca_contrib_threshold": (pca_contrib_threshold, 0.01),
                "onehot_scaling": (onehot_scaling, "zscore"),
                "aridity_index": (aridity_index, "peel2007"),
                "correlation_ignores_constant": (correlation_ignores_constant, True),
            },
        )

    from ..data.registry import require_valid_cell_alignment
    from ..features.assemble import build_feature_table

    datasets, registry = _load_input(climate_input)
    os.makedirs(output_dir, exist_ok=True)  # only once the input could be read
    candidates = _resolve_candidate_cells(candidate_cells, registry)
    _check_before_run(datasets, registry, None, climate_input, drop_leap_days=drop_leap_days)
    _resolve_write_fields(write_fields, datasets)  # fail before the expensive part
    static_fields = _extra_static_fields(climate_input, datasets, write_fields)
    _check_static_placement(static_fields, placement)
    if cell_selection != "distributed" and placement == "native":
        _source_spacing(registry)  # an uneven or non-square lattice fails now, not after hours

    # A drawn cell choice compares nothing, so it needs no summary of the climate. The feature
    # table is the expensive step on a daily global forcing, so it is skipped unless the
    # partition itself is computed from climate (Köppen–Geiger); the partition is then aligned
    # on the registry's own cell ids, which is all the other partition forms need.
    needs_features = cell_selection not in _SAMPLED_CELL_CHOICES or (
        isinstance(partition, str) and partition == "koppen_geiger"
    )
    if needs_features:
        _agg_defaults, _static_defaults, _categorical_defaults = _generic_feature_defaults(
            climate_input
        )
        features_df, feature_columns, climate_df = build_feature_table(
            datasets,
            registry,
            climate_variables=_resolve_climate_variables(
                climate_variables, datasets, climate_input
            ),
            correlation_threshold=correlation_threshold,
            pca_variance_threshold=pca_variance_threshold,
            pca_contrib_threshold=pca_contrib_threshold,
            variable_aggregations=_agg_defaults or None,
            static_variables=_static_defaults,
            categorical_vars=_categorical_defaults,
            onehot_scaling=onehot_scaling,
            aridity_index=aridity_index,
            correlation_ignores_constant=correlation_ignores_constant,
        )
        features_df = require_valid_cell_alignment(features_df, registry, "The feature table")
    else:
        lats, lons = registry.get_valid_lat_lon()
        features_df = pd.DataFrame(
            {"cell_id": registry.get_valid_original_ids(), "latitude": lats, "longitude": lons}
        )
        feature_columns, climate_df = [], None
    X = features_df[feature_columns].to_numpy(dtype=float)

    labels, supervision, partition_source = _region_labels(
        partition,
        features_df,
        climate_df=climate_df,
        registry=registry,
        ecoregions_shapefile=ecoregions_shapefile,
        ecoregion_id_column=ecoregion_id_column,
        ecoregion_min_cells=ecoregion_min_cells,
        cold_threshold=cold_threshold,
        koppen_rules=koppen_rules,
        output_dir=output_dir,
        column=column,
        fraction=fraction,
    )
    labels = np.asarray(labels)
    region_ids, region_sizes = np.unique(labels, return_counts=True)
    n_regions = int(region_ids.size)
    if n_regions < 1:
        raise ValueError(f"{partition_source} produced no regions at all.")
    if n_regions > X.shape[0]:
        raise ValueError(
            f"{partition_source} has {n_regions} regions for {X.shape[0]} valid grid cells. The "
            "reduced grid cannot have more cells than the original."
        )

    diagnostics: dict = {
        "n_cells": int(X.shape[0]),
        "n_features": len(feature_columns),
        "partition_source": partition_source,
        "n_regions": n_regions,
        # The distribution, not just the count. A published map is unbalanced by nature and the
        # size of its smallest and largest regions changes what a reconstruction score means.
        "region_size_min": int(region_sizes.min()),
        "region_size_median": float(np.median(region_sizes)),
        "region_size_max": int(region_sizes.max()),
        "n_single_cell_regions": int((region_sizes == 1).sum()),
        "cell_selection": cell_selection,
        "feature_table_built": bool(needs_features),
    }
    if needs_features:
        from ..features.assemble import feature_options

        diagnostics["feature_options"] = feature_options(
            onehot_scaling, aridity_index, correlation_ignores_constant
        )

    labels_frame, labels_csv = _write_cluster_labels_csv(registry, labels, n_regions, output_dir)

    representative_cells = None
    if cell_selection == "medoid":
        medoids = _feature_space_medoids(X, labels, candidates)
        representative_cells = pd.DataFrame(
            {
                "cluster_label": list(medoids),
                "latitude": [features_df["latitude"].iloc[i] for i in medoids.values()],
                "longitude": [features_df["longitude"].iloc[i] for i in medoids.values()],
            }
        )

    return _finalize_reduced_grid(
        datasets=datasets,
        registry=registry,
        features_df=features_df,
        feature_columns=feature_columns,
        labels=labels,
        labels_frame=labels_frame,
        labels_csv=labels_csv,
        n_clusters=n_regions,
        representative_cells=representative_cells,
        resolved_cell_selection=cell_selection,
        mode="regions",
        supervision=supervision,
        diagnostics=diagnostics,
        output_dir=output_dir,
        n_repeat=n_repeat,
        npatch=npatch,
        min_grid_spacing=min_grid_spacing,
        overwrite=overwrite,
        n_jobs=n_jobs,
        preload_climate=preload_climate,
        cells_per_cluster=cells_per_cluster,
        patches_per_cell=patches_per_cell,
        write_fields=write_fields,
        seed=seed if cell_selection in _SAMPLED_CELL_CHOICES else None,
        placement=placement,
        static_fields=static_fields,
        drop_leap_days=drop_leap_days,
        candidates=candidates,
    )
