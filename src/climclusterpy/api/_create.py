""":func:`create_clusters`."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from ..clustering.lmnn.saved import LearnedMetric, load_metric
from ._common import _SAMPLED_CELL_CHOICES, _limits_threads
from ._inputs import (
    _check_before_run,
    _generic_feature_defaults,
    _input_spec,
    _load_input,
    _resolve_climate_variables,
    _source_spacing,
)
from ._metric import (
    _check_metric_feature_options,
    _cluster_with_learned_metric,
    _metric_summary,
    _save_trained_metric,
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
from ._supervision import _aligned_supervision_labels, _resolve_supervision, _supervision_for_lmnn
from ._validate import (
    _check_lmnn_kwargs,
    _check_lmnn_mode,
    _clusters_for_fraction,
    _produced_clusters,
    _refuse_without_effect,
    _require_feature_options,
    _require_fraction,
    _require_installed,
    _require_koppen_rules,
    _require_linkage,
    _require_n_clusters,
    _require_n_jobs,
    _require_seed,
    _resolve_cell_selection,
    _resolve_placement,
)


def _check_create_clusters_arguments(
    *,
    learned_metric,
    locally_weighted,
    supervision_source,
    cell_selection,
    lmnn_mode,
    lmnn_k,
    rank,
    lmnn_kwargs,
    linkage_method,
    supervision_linkage,
    supervision_granularity,
    include_dominant_type,
    ecoregion_min_cells,
    ecoregion_id_column,
    koppen_rules,
    n_jobs,
    seed,
) -> None:
    """Every check of :func:`create_clusters` that needs only the arguments (finding 3.6).

    Runs before any input is read, so a mistake in the call is reported in a second and not
    after hours of feature building. Arguments that belong to another mode are refused only
    when set to something other than their default (decision D6).
    """
    _require_linkage("linkage_method", linkage_method)
    _require_linkage("supervision_linkage", supervision_linkage)
    _require_n_jobs(n_jobs)
    _require_seed(seed)
    if (
        isinstance(ecoregion_min_cells, bool)
        or not isinstance(ecoregion_min_cells, (int, np.integer))
        or ecoregion_min_cells < 0
    ):
        raise ValueError(
            f"ecoregion_min_cells must be a whole number of 0 or more; got {ecoregion_min_cells!r}."
        )
    trait_only = {
        "supervision_granularity": (supervision_granularity, None),
        "supervision_linkage": (supervision_linkage, "complete"),
        "include_dominant_type": (include_dominant_type, True),
    }
    ecoregion_only = {
        "ecoregion_min_cells": (ecoregion_min_cells, 10),
        "ecoregion_id_column": (ecoregion_id_column, "ECO_ID"),
    }
    koppen_only = {"koppen_rules": (koppen_rules, "peel2007")}
    if learned_metric is None and not locally_weighted:
        _refuse_without_effect(
            "create_clusters",
            "without locally_weighted=True (Euclidean clustering trains no metric)",
            {
                "lmnn_k": (lmnn_k, None),
                "lmnn_mode": (lmnn_mode, "lowrank"),
                **trait_only,
                **ecoregion_only,
                **koppen_only,
            },
        )
    elif learned_metric is not None:
        _refuse_without_effect(
            "create_clusters",
            "with learned_metric= (it uses a metric that is already trained)",
            {"lmnn_mode": (lmnn_mode, "lowrank"), **trait_only, **ecoregion_only, **koppen_only},
        )
        kind = getattr(learned_metric, "kind", None)
        if cell_selection == "medoid" and kind == "global":
            raise ValueError(
                "cell_selection='medoid' needs a per-cell distance; a 'global' learned metric "
                "clusters the transformed features directly. Use cell_selection='centroid' "
                "(or 'auto')."
            )
    else:
        unused = {
            "koppen_geiger": {**trait_only, **ecoregion_only},
            "ecoregions": {**trait_only, **koppen_only},
            "traits": {**ecoregion_only, **koppen_only},
            "given": {**trait_only, **ecoregion_only, **koppen_only},
        }[supervision_source]
        why = {
            "koppen_geiger": "with Köppen–Geiger supervision",
            "ecoregions": "with ecoregion supervision",
            "traits": "with trait supervision",
            "given": "with supervision labels given as a table",
        }[supervision_source]
        _refuse_without_effect("create_clusters", why, unused)
        if supervision_source == "ecoregions":
            _require_installed("geopandas", "supervision='ecoregions'", "ecoregions")
        _check_lmnn_kwargs(
            lmnn_kwargs,
            {
                "mode": None,
                "linkage_method": None,
                "k": None,
                "rank": None,
                "seed": None,
                "return_distance_matrix": None,
                "return_model": None,
            },
        )
        from ..clustering.lmnn.train import check_lmnn_options

        check_lmnn_options(lmnn_mode, k=lmnn_k, rank=rank, **dict(lmnn_kwargs or {}))
    per_cell = (locally_weighted and learned_metric is None and lmnn_mode != "global") or (
        learned_metric is not None and getattr(learned_metric, "kind", None) != "global"
    )
    if cell_selection == "medoid" and not per_cell:
        raise ValueError(
            "cell_selection='medoid' needs a learned distance matrix, which only a "
            "per-cell lmnn_mode ('lowrank', 'diagonal') with "
            "locally_weighted=True produces. Euclidean clustering and "
            "lmnn_mode='global' have no such matrix — use cell_selection='centroid' "
            "(or 'auto', which falls back automatically)."
        )


@_limits_threads
def create_clusters(
    climate_input=None,
    n_clusters: int | None = None,
    *,
    climate=None,
    static=None,
    land_mask=None,
    grid=None,
    fraction: float | None = None,
    locally_weighted: bool = False,
    learned_metric=None,
    supervision=None,
    supervision_data=None,
    include_dominant_type: bool = True,
    supervision_granularity: int | None = None,
    ecoregions_shapefile: str | None = None,
    ecoregion_id_column: str = "ECO_ID",
    ecoregion_min_cells: int = 10,
    koppen_rules: str = "peel2007",
    lmnn_mode: str = "lowrank",
    lmnn_k: int | None = None,
    rank: int | None = None,
    seed: int | None = 0,
    lmnn_kwargs: dict | None = None,
    linkage_method: str = "complete",
    supervision_linkage: str = "complete",
    cell_selection: str | None = None,
    placement: str = "native",
    output_dir: str = "./climcluster_output",
    n_repeat: int = 1,
    npatch: int = 250,
    cells_per_cluster: int | None = None,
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
    """Turn a climate grid into a model-ready cluster grid in one call.

    Runs the whole reduction: load the input, summarize it into ecological features,
    optionally learn a distance metric from supervision, cluster the cells, pick a
    selected cell per cluster, and write the reduced-grid NetCDFs plus the
    mapping CSVs that :func:`reconstruct_original_grid` needs to undo it.

    This step reads the whole climate input. Run it as a batch job on a compute node, not
    on a login node: a global half-degree grid with daily forcing for 119 years needs about
    35 GB of memory and a few minutes per climate field (see "Memory, time and threads" in
    the installation guide).

    Parameters
    ----------
    climate_input : GenericInputs, DataPaths, dict or str, optional
        The input as one object, instead of ``climate=`` and the arguments after it: a
        :class:`~climclusterpy.GenericInputs` (the same description, built beforehand), or
        the fixed file layout LPJmL-FIT reads -- a :class:`~climclusterpy.data.DataPaths`, a
        mapping of its field names to paths, or a directory holding ``temperature.nc``,
        ``precipitation.nc``, ``short_wave_radiation.nc``, ``long_wave_radiation.nc``,
        ``soil_code.nc``, ``soil_depth.nc`` (and optionally ``humid.nc``), in which the soil
        code defines the land cells.
    n_clusters : int, optional
        Number of clusters (the paper's ``K``) — i.e. how many cells the reduced
        grid will have. Give this or ``fraction``, not both.
    climate : dict, optional
        The climate fields, ``{name: path}``, e.g. ``{"temperature": "tas.nc",
        "precipitation": "pr.nc"}``: at least one, under any names, each a NetCDF with a
        ``time`` dimension. A value may be a :class:`~climclusterpy.ClimateField` instead of
        a path, to name the variable inside the file or how it is averaged. A field
        recognised as temperature, precipitation, short- or long-wave radiation or humidity
        (by its name or its variable's, e.g. ``tas``, ``pr``, ``rsds``) gets that variable's
        features, unit handling and Köppen–Geiger use; any other field is summarised by its
        annual mean (or sum, see ``ClimateField``), its spread and its monthly cycle. Same as passing
        ``GenericInputs(climate=..., static=..., land_mask=..., grid=...)`` as
        ``climate_input``.
    static : dict, optional
        With ``climate``: fields without a time axis (soil, elevation, land cover, …),
        ``{name: (path, kind)}`` with ``kind`` ``"categorical"`` (a class code, one-hot
        encoded) or ``"continuous"`` (a measurement), or a
        :class:`~climclusterpy.StaticField`. They are clustered on with the climate and
        written to the reduced grid under their own names.
    land_mask : str or tuple, optional
        With ``climate``: a NetCDF marking the cells to cluster (non-zero and not missing);
        ``(path, variable)`` when the file holds several variables.
    grid : str or pandas.DataFrame, optional
        With ``climate``, and used only without ``land_mask``: the model's own cell list, a
        CSV (or table) with ``lat`` and ``lon`` columns. With neither, the cells are those
        where every field has data.
    fraction : float, optional
        The number of clusters as a share of the input's valid (land) cells, in ``(0, 1]``:
        ``fraction=0.01`` on the 67 420-cell half-degree land grid is ``n_clusters=674``
        (rounded to the nearest whole number, at least 1). It counts clusters, not the cells
        the model then runs: with ``cell_selection="distributed"`` each cluster is run on
        ``cells_per_cluster`` cells. The number used is logged and kept in ``diagnostics``.
    locally_weighted : bool, optional
        ``False`` (default) clusters under plain Euclidean distance: no supervision,
        no training, no optional dependencies. ``True`` learns a locally-weighted
        LMNN metric first, so ecologically meaningful directions in feature space
        count for more. Needs the ``[lmnn]`` extra. The trained metric is saved to
        ``<output_dir>/learned_metric`` (see :attr:`CreateClustersResult.learned_metric_dir`).
    learned_metric : LearnedMetric or str, optional
        Cluster under a metric trained earlier instead of training one: a :class:`LearnedMetric`
        from :func:`load_metric`, or a path it accepts (the ``learned_metric`` folder of an
        earlier run, or a ``model.pth``). Nothing is trained, so ``supervision``,
        ``supervision_data``, ``lmnn_k``, ``rank`` and ``lmnn_kwargs`` are refused, and
        ``lmnn_mode`` and the training use of ``seed`` are ignored. The input's features must be exactly the
        ones the metric was trained on -- same number and, when the metric records them, the
        same names in the same order -- or it raises; a metric that records no names (a bare
        ``model.pth``) is checked on the number only, with a warning.

        **What is guaranteed.** Same features, same metric, same ``linkage_method`` and
        ``n_clusters``: the labels are the ones the metric was deployed with, provided the
        distances are computed on the same kind of device (a GPU and a CPU differ in the last
        bits of float32 arithmetic, which can flip a near-tied merge). Checked on the published
        global metric, see the changelog. **What is not.** The package standardises each
        feature against the input it is given, so the features of another climate or another
        region are on that input's own scale, not the training one's; applying a metric there
        is legitimate but no longer a reproduction. To transfer a metric to a new climate on
        the training scale, build the feature matrix yourself and use
        :func:`cluster_matrix` with ``learned_metric=``.
    supervision : str or sequence of str, optional
        ``locally_weighted=True`` only: what the learned distance is taught to reproduce.

        * ``"koppen_geiger"`` — Köppen–Geiger climate classes computed from the climate
          input itself; no extra data.
        * ``"ecoregions"`` — the polygons of ``ecoregions_shapefile`` (needs the
          ``[ecoregions]`` extra); no model output.
        * a model-output trait such as ``"biomass"``, or several, such as ``("sla",
          "wooddens", "height", "biomass")`` — clustered from ``supervision_data``, which is
          then required. Common aliases are accepted, so ``"biomass"`` matches a ``vegc``
          file.

        * labels you already have — a :class:`SupervisionResult` (e.g. from
          :func:`compute_supervision`), a table or ``.csv`` file with ``cell_id`` and
          ``cluster_label`` columns (matched to the grid by ``cell_id``), or an array of
          labels in the order of the grid's land cells. Nothing is recomputed, so cached
          labels (such as a Köppen–Geiger map that must not be re-derived) are used as they
          are.

        Default ``None``: those four traits when ``supervision_data`` is given,
        Köppen–Geiger otherwise.
    supervision_data : str, optional
        Trait ``supervision`` only, and required there: the vegetation-model output to
        learn from, as either a directory of per-trait NetCDFs or a prepared per-cell CSV
        (auto-detected).
    include_dominant_type : bool, optional
        Trait supervision: also use the categorical ``dominant_type`` trait when the input
        has it (default ``True``).
    supervision_granularity : int, optional
        How many supervision classes to form from the traits. Defaults to roughly
        one class per 316 cells, clamped to ``[30, 674]`` — 213 classes for the
        global 67,420-cell grid.
    ecoregions_shapefile : str, optional
        ``supervision="ecoregions"`` only, and required there: the polygon shapefile. A cell
        gets the polygon its centre falls in, or the nearest one.
    ecoregion_id_column : str, optional
        ``supervision="ecoregions"`` only: the attribute holding the region id (default
        ``"ECO_ID"``).
    ecoregion_min_cells : int, optional
        ``supervision="ecoregions"`` only: an ecoregion with fewer cells than this on the grid
        is merged into the nearest larger one, preferring the same biome and realm within
        1,500 km (see :func:`climclusterpy.supervision.merge_small_ecoregions`), because
        metric learning needs several same-class neighbours for every cell. Default 10, which
        turns the 815 Ecoregions2017 regions on the global half-degree land grid into 623
        classes. ``0`` keeps one class per ecoregion.
    koppen_rules : str, optional
        ``supervision="koppen_geiger"`` only: the climate-zone rule set. ``"peel2007"``
        (default since 0.7.0) is the definition of Peel et al. (2007), used unchanged by Beck
        et al. (2018, 2023) for the current standard maps; ``"climclusterpy-0.6"`` reproduces
        the training classes of 0.6 and earlier. See
        :func:`climclusterpy.supervision.classify_koppen_from_features`.
    lmnn_mode : str, optional
        Which distance is learned (see :mod:`climclusterpy.clustering.lmnn`):

        * ``"lowrank"`` (default) — a low-rank Mahalanobis metric for every cell, which
          also captures how features interact; the form the published results use.
          The training settings are the package's own defaults (batch 128, weight decay
          1e-4, patience 10; see Methods), not those of the published studies; set them
          with ``lmnn_kwargs``.
        * ``"global"`` — one linear metric for the whole grid.
        * ``"diagonal"`` — a **diagonal** metric for every cell (one weight per feature,
          no interactions), from the same trainer and loss as ``"lowrank"``.

        ``"local"`` and ``"enhanced"`` were removed in 0.6.0 and raise :class:`ValueError`.
    lmnn_k : int or None, optional
        Number of target neighbours per cell during metric learning (default 5).
        Not accepted by ``"lowrank"`` and ``"diagonal"``, which derive ``k`` per anchor.
    rank : int or None, optional
        ``lmnn_mode="lowrank"`` and ``"global"``: the rank of the learned metric, i.e.
        how many directions in feature space it can stretch. Default ``None``: with
        ``"lowrank"`` 16, or the number of features if that is smaller -- the setting of
        the published global application (16 on 25 features); with ``"global"`` the full
        rank, one direction per feature. Raises with ``"diagonal"``, which has one weight
        per feature and no rank.
    seed : int or None, optional
        Seed for every random number generator metric learning draws from, **and** for
        the cell draw of ``cell_selection="random"`` / ``"distributed"``. Default ``0``,
        so two identical calls give identical clusters and cells, at any ``n_jobs``.
        ``None`` draws afresh on every call. It changes nothing where nothing is random:
        Euclidean clustering with a computed cell (medoid or centroid), or a ``learned_metric``.
    lmnn_kwargs : dict, optional
        Extra keyword arguments forwarded to the LMNN trainer. An unknown key
        raises :class:`TypeError` instead of being silently dropped.
    linkage_method : str, optional
        SciPy linkage method for the agglomerative cut (default ``"complete"``).
    supervision_linkage : str, optional
        Linkage method for the **supervision** dendrogram -- the one that turns
        continuous traits into ``supervision_granularity`` classes. Default
        ``"complete"``, as in the published results. ``"average"`` (the default before
        0.4.0) chains badly on these traits: one giant class persists even at very high
        granularity, so it gives weaker supervision. Distinct from ``linkage_method``,
        which cuts the cells under the learned metric.
    cell_selection : str, optional
        Which real cell(s) stand for each cluster:

        * ``"medoid"`` — the member with the smallest total distance to the others,
          in the learned metric. The written cell carries this member's climate and soil
          depth; the soil code of the LPJmL layout is the most common one of the cluster
          (as in the published runs). The same holds for ``"centroid"``;
        * ``"centroid"`` — the member nearest the cluster mean in feature space;
        * ``"auto"`` (default) — medoid when a learned metric is available, centroid
          otherwise;
        * ``"random"`` — one member drawn at random; no cell is computed.
          The drawn cell keeps its own soil and is placed at its own latitude;
        * ``"distributed"`` — ``cells_per_cluster`` members drawn at random, each
          written at its own position on the source grid and each run with
          ``npatch // cells_per_cluster`` patches. No cell is computed,
          and the cluster's result is the mean (or median) of its cells, taken by
          :func:`reconstruct_original_grid`. A cluster smaller than
          ``cells_per_cluster`` has every member repeated (plus a random remainder).

        Every choice costs the model the same ``npatch`` patches per cluster, so
        their results are comparable. See the "Choosing the cells" how-to.
    placement : {"native", "cluster_center"}, optional
        Where a ``"medoid"`` or ``"centroid"`` cell is written on the reduced grid
        (``"random"`` always uses the ``"native"`` layout, and ``"distributed"`` writes
        each drawn cell at its own latitude and longitude):

        * ``"native"`` (default) — at the latitude of the cell whose climate it carries, on
          the source grid's own latitude spacing, so the model computes day length for the
          latitude that climate came from. The longitude is not kept: the cells of one
          latitude row are packed side by side. Cut any further model input with
          :func:`subset_inputs`, which accounts for this.
        * ``"cluster_center"`` — at the latitude of the member nearest the cluster's median
          absolute latitude, on a lattice searched with ``min_grid_spacing``. This was the
          only layout before 0.3.0; keep it to reproduce an earlier grid. That member is
          usually not the one whose climate is written there: across 26 real cluster sets,
          17–100 % of clusters ended up away from their own climate's latitude, by up to
          107°, some in the other hemisphere — up to 9.5 hours of day length.
    output_dir : str, optional
        Where the NetCDFs, label table, and mapping CSVs are written.
    n_repeat : int, optional
        Copies of the one chosen cell written per cluster (default 1). Not used with
        ``cell_selection="distributed"``.
    npatch : int, optional
        The patch budget per cluster (default 250). With one cell per cluster that
        cell runs all of it; with ``"distributed"`` it is split evenly, and
        :attr:`CreateClustersResult.patches_per_cell` says what to set as the
        vegetation model's patch count. Recorded in every NetCDF's attributes.
    cells_per_cluster : int, optional
        ``cell_selection="distributed"`` only, and required there: how many member
        cells per cluster to simulate. Must divide ``npatch``.
    climate_variables : sequence of str, optional
        Climate variables to summarize. Defaults to ``("tas", "pr", "rsds", "rlds",
        "hurs")``. Add ``"spei"`` for drought diagnostics — that needs the
        ``[spei]`` extra (``pyet``).
    correlation_threshold, pca_variance_threshold, pca_contrib_threshold : float, optional
        Feature-filtering thresholds: drop features correlated above
        ``correlation_threshold``, keep components explaining
        ``pca_variance_threshold`` of variance, and drop features contributing less
        than ``pca_contrib_threshold``.
    onehot_scaling : {"zscore", "none", "block"}, optional
        How the 0/1 columns of a categorical static field (the soil code) are scaled.
        ``"zscore"`` (default, as in 0.6 and the published runs) standardizes them like every
        other feature, so a rare class gets large values (82 for a class of 10 cells among
        67,420) and splits off first. ``"none"`` keeps 0 and 1; ``"block"`` centres them and
        scales each field so that it weighs as much as one standardized feature. See
        :func:`climclusterpy.features.build_feature_table`.
    aridity_index : {"peel2007", "climclusterpy-0.6"}, optional
        How the feature ``kg_diag_aridity_index`` is computed. ``"peel2007"`` (default since
        0.8.0) subtracts the arid threshold of the climate-zone rules in mm.
        ``"climclusterpy-0.6"`` (the default of 0.7.0 and earlier, used by the published
        runs) subtracts Köppen's threshold in cm from precipitation in mm, so the feature is
        nearly a copy of annual precipitation; pass it to reproduce features of those
        versions. A metric trained on one does not fit the other (see ``learned_metric``).
    correlation_ignores_constant : bool, optional
        ``True`` (default since 0.8.0): the correlation filter ignores the
        undefined correlations of a feature with the same value in every cell, so the
        documented rule applies. ``False`` (the default of 0.7.0 and earlier): such a feature
        makes the filter drop the later feature of each correlated pair regardless of its
        correlations; pass it to reproduce feature tables of those versions. Without a
        constant feature both give the same table.
    min_grid_spacing : float, optional
        ``placement="cluster_center"`` only: minimum latitude spacing of the reduced grid,
        in degrees (default 0.1). Larger values give a coarser, much less memory-hungry
        output grid. Refused under ``placement="native"``, whose spacing
        is the source grid's.
    n_jobs : int, optional
        Workers for reading the cells. The default ``-1`` means
        ``CLIMCLUSTERPY_NUM_THREADS`` if set, else the cores of the Slurm job
        (``SLURM_CPUS_PER_TASK``), else the CPUs the process may use.
    preload_climate : bool, optional
        Kept for compatibility. The climate is no longer loaded whole: only the selected
        cells are read, block by block. The argument now only decides the precision of
        double-precision input in the written files: single precision with ``True``
        (default), unchanged with ``False``.
    overwrite : bool, optional
        Recompute and overwrite existing outputs in ``output_dir`` (default
        ``True``). ``False`` keeps a NetCDF that an identical earlier run wrote (same cells, same values: an interrupted run can be resumed) and raises for any other existing file.
    write_fields : sequence of str, optional
        Write only these input fields for the reduced grid (default ``None``: all of them),
        named as the input names them (``"soil_code"``, ``"temperature"``, ...). The label
        table and the mapping CSVs are always written, so the result still reconstructs.
        This is for a model that reads its inputs from the original files through the mapping
        (see :func:`subset_inputs`) and needs only the grid: ``write_fields=("soil_code",)``
        with ``cell_selection="distributed"`` reads and writes no climate at all, which on
        a daily global forcing is the difference between an hour and seconds. The same works
        with a static field of your own input, for example ``write_fields=("soil",)``. With
        every cell choice, a field that is not written is not read either, and its series is
        not checked for gaps. An unknown name raises :class:`ValueError`.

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
        The written NetCDFs, the per-cell labels, the mapping CSVs, and the registry
        — everything :func:`reconstruct_original_grid` needs.

    Raises
    ------
    ValueError
        On an unknown ``cell_selection``/``lmnn_mode``, an input that cannot be
        resolved, or supervision that does not cover the grid.
    ImportError
        For ``locally_weighted=True`` without the ``[lmnn]`` extra.

    Notes
    -----
    Cells are tracked by ``cell_id`` throughout, and the trait/supervision tables
    are checked cell-by-cell against the grid rather than by row count — a
    same-length but differently-ordered input is an error, not a silent
    mis-assignment.

    Examples
    --------
    >>> clusters = create_clusters(                                  # doctest: +SKIP
    ...     climate={"temperature": "tas.nc", "precipitation": "pr.nc"},
    ...     static={"soil": ("soil.nc", "categorical")},
    ...     n_clusters=2000,
    ... )
    >>> sorted(clusters.netcdf_files)                                 # doctest: +SKIP
    ['__id_mapping__', '__placement__', 'precipitation', 'soil', 'temperature']

    The same input built beforehand, or the LPJmL-FIT file layout:

    >>> spec = GenericInputs(climate={"temperature": "tas.nc"})       # doctest: +SKIP
    >>> clusters = create_clusters(spec, n_clusters=2000)             # doctest: +SKIP
    >>> clusters = create_clusters("/data/lpjml_input", n_clusters=2000)  # doctest: +SKIP
    """
    climate_input = _input_spec(climate_input, climate, static, land_mask, grid, "create_clusters")
    cell_selection = _resolve_cell_selection(
        cell_selection, representative, "auto", "create_clusters"
    )
    if cell_selection not in {"auto", "medoid", "centroid", *_SAMPLED_CELL_CHOICES}:
        raise ValueError(
            "cell_selection must be 'auto', 'medoid', 'centroid', 'random' or "
            f"'distributed'; got {cell_selection!r}."
        )
    _check_lmnn_mode(lmnn_mode, rank)
    _require_koppen_rules(koppen_rules)
    _require_feature_options(onehot_scaling, aridity_index, correlation_ignores_constant)
    if (n_clusters is None) == (fraction is None):
        raise TypeError(
            "create_clusters() needs exactly one of n_clusters= (a number of clusters) and "
            f"fraction= (a share of the valid cells); got n_clusters={n_clusters!r}, "
            f"fraction={fraction!r}."
        )
    if fraction is None:
        n_clusters = _require_n_clusters(n_clusters)
    else:
        _require_fraction("fraction", fraction)
    _require_fraction("correlation_threshold", correlation_threshold)
    _require_fraction("pca_variance_threshold", pca_variance_threshold)
    _require_fraction("pca_contrib_threshold", pca_contrib_threshold, allow_zero=True)
    min_grid_spacing = _resolve_placement(
        placement, cell_selection, min_grid_spacing, "create_clusters"
    )
    cells_per_cluster, patches_per_cell = _resolve_cell_budget(
        cell_selection, npatch, cells_per_cluster, n_repeat
    )
    draws_cells = cell_selection in _SAMPLED_CELL_CHOICES

    from ..data.registry import require_valid_cell_alignment
    from ..features.assemble import build_feature_table, feature_options

    # Metric-learning arguments are meaningless without a metric to learn. Reject
    # them rather than accept-and-ignore: a caller who passes rank= and gets no
    # learned metric has been told the wrong thing about their own run. seed= is the
    # exception: it has a default, and where nothing is random it changes nothing.
    supervision_source = None
    if learned_metric is not None:
        training_only = [
            name
            for name, value in (
                ("supervision", supervision),
                ("supervision_data", supervision_data),
                ("supervision_granularity", supervision_granularity),
                ("ecoregions_shapefile", ecoregions_shapefile),
                ("lmnn_k", lmnn_k),
                ("rank", rank),
                ("lmnn_kwargs", lmnn_kwargs),
            )
            if value is not None
        ]
        if training_only:
            raise ValueError(
                f"{', '.join(training_only)} configure training a metric; learned_metric= uses "
                "one that is already trained, so they would have no effect. Drop them."
            )
        if not isinstance(learned_metric, LearnedMetric):
            learned_metric = load_metric(learned_metric)
    elif not locally_weighted:
        ignored = [
            name
            for name, value in (
                ("rank", rank),
                ("lmnn_kwargs", lmnn_kwargs),
                ("supervision", supervision),
                ("supervision_data", supervision_data),
                ("ecoregions_shapefile", ecoregions_shapefile),
            )
            if value is not None
        ]
        if ignored:
            raise ValueError(
                f"{', '.join(ignored)} require locally_weighted=True; Euclidean "
                "clustering trains no metric, so they would have no effect. Either "
                "set locally_weighted=True or drop them."
            )
    else:
        supervision_source, supervision_trait_names = _resolve_supervision(
            supervision, supervision_data, ecoregions_shapefile
        )
    _check_create_clusters_arguments(
        learned_metric=learned_metric,
        locally_weighted=locally_weighted,
        supervision_source=supervision_source
        if locally_weighted and learned_metric is None
        else None,
        cell_selection=cell_selection,
        lmnn_mode=lmnn_mode,
        lmnn_k=lmnn_k,
        rank=rank,
        lmnn_kwargs=lmnn_kwargs,
        linkage_method=linkage_method,
        supervision_linkage=supervision_linkage,
        supervision_granularity=supervision_granularity,
        include_dominant_type=include_dominant_type,
        ecoregion_min_cells=ecoregion_min_cells,
        ecoregion_id_column=ecoregion_id_column,
        koppen_rules=koppen_rules,
        n_jobs=n_jobs,
        seed=seed,
    )

    datasets, registry = _load_input(climate_input)
    os.makedirs(output_dir, exist_ok=True)  # only once the input could be read
    candidates = _resolve_candidate_cells(candidate_cells, registry)
    if fraction is not None:
        n_clusters = _clusters_for_fraction(fraction, len(registry.get_valid_original_ids()))
    _check_before_run(datasets, registry, n_clusters, climate_input, drop_leap_days=drop_leap_days)
    _resolve_write_fields(write_fields, datasets)  # fail before the expensive part
    static_fields = _extra_static_fields(climate_input, datasets, write_fields)
    _check_static_placement(static_fields, placement)
    if cell_selection != "distributed" and placement == "native":
        _source_spacing(registry)  # an uneven or non-square lattice fails now, not after hours

    _agg_defaults, _static_defaults, _categorical_defaults = _generic_feature_defaults(
        climate_input
    )
    features_df, feature_columns, climate_df = build_feature_table(
        datasets,
        registry,
        climate_variables=_resolve_climate_variables(climate_variables, datasets, climate_input),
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
    X = features_df[feature_columns].to_numpy(dtype=float)

    n_cells = X.shape[0]
    if n_clusters > n_cells:
        raise ValueError(
            f"n_clusters ({n_clusters}) exceeds the number of valid grid cells ({n_cells}). "
            "The reduced grid cannot have more cells than the original."
        )

    diagnostics: dict = {
        "n_cells": n_cells,
        "n_features": len(feature_columns),
    }
    if fraction is not None:
        diagnostics["fraction"] = float(fraction)
    supervision_result: SupervisionResult | None = None
    distance_matrix = None

    learned_metric_dir = None
    used_options = feature_options(onehot_scaling, aridity_index, correlation_ignores_constant)
    diagnostics["feature_options"] = used_options
    if learned_metric is not None:
        _check_metric_feature_options(learned_metric, used_options, feature_columns)
        if learned_metric.feature_names is None:
            warnings.warn(
                "The learned metric records no feature names, so only their number "
                f"({learned_metric.n_features}) could be checked against this input's "
                f"{len(feature_columns)} features, not their identity or order.",
                UserWarning,
                stacklevel=2,
            )
        want_medoid = cell_selection in {"auto", "medoid"} and learned_metric.kind != "global"
        labels, _Z, distance_matrix = _cluster_with_learned_metric(
            X,
            n_clusters,
            learned_metric,
            linkage_method=linkage_method,
            feature_names=feature_columns,
            keep_distances="condensed" if want_medoid else False,
        )
        diagnostics["learned_metric"] = _metric_summary(learned_metric)
        mode = "lmnn"
    elif locally_weighted:
        supervision_result = _supervision_for_lmnn(
            source=supervision_source,
            traits=supervision_trait_names,
            supervision_data=supervision_data,
            ecoregions_shapefile=ecoregions_shapefile,
            ecoregion_id_column=ecoregion_id_column,
            ecoregion_min_cells=ecoregion_min_cells,
            include_dominant_type=include_dominant_type,
            supervision_granularity=supervision_granularity,
            features_df=features_df,
            climate_df=climate_df,
            registry=registry,
            linkage_method=supervision_linkage,
            output_dir=output_dir,
            koppen_rules=koppen_rules,
        )
        y = _aligned_supervision_labels(supervision_result, features_df)
        diagnostics["supervision_kind"] = supervision_result.kind
        diagnostics["n_supervision_classes"] = supervision_result.n_classes

        from ..clustering.lmnn.pipeline import run_lmnn_clustering

        # Medoids need the learned distance matrix; 'global' mode never builds one,
        # so asking for it there would raise. Fall through to centroid instead.
        want_medoid = cell_selection in {"auto", "medoid"} and lmnn_mode != "global"
        extra = _check_lmnn_kwargs(
            lmnn_kwargs,
            {
                "mode": lmnn_mode,
                "linkage_method": linkage_method,
                "k": lmnn_k,
                "rank": rank,
                "seed": seed,
                "return_distance_matrix": want_medoid,
                "return_model": lmnn_mode != "global",
            },
        )
        lmnn_result = run_lmnn_clustering(
            X,
            y,
            n_clusters,
            mode=lmnn_mode,
            linkage_method=linkage_method,
            k=lmnn_k,
            rank=rank,
            seed=seed,
            # The medoids read the matrix in the condensed form the linkage needs anyway,
            # so the square matrix never outlives the linkage (finding 3.1).
            return_distance_matrix="condensed" if want_medoid else False,
            return_model=lmnn_mode != "global",
            **extra,
        )
        labels = np.asarray(lmnn_result.labels)
        distance_matrix = lmnn_result.distance_matrix
        lmnn_result.distance_matrix = None
        diagnostics["lmnn"] = lmnn_result.diagnostics
        learned_metric_dir = _save_trained_metric(
            lmnn_result,
            feature_columns,
            output_dir,
            {
                "trained_by": "create_clusters",
                "feature_options": used_options,
                "lmnn_mode": lmnn_mode,
                "seed": seed,
                "supervision_kind": supervision_result.kind,
                "n_supervision_classes": supervision_result.n_classes,
            },
        )
        diagnostics["supervision_linkage"] = supervision_linkage
        diagnostics["seed"] = seed
        mode = "lmnn"
    else:
        from scipy.cluster.hierarchy import fcluster

        from ..clustering.hierarchical import compute_dendrogram

        Z = compute_dendrogram(X, method=linkage_method, metric="euclidean")
        labels = np.asarray(fcluster(Z, n_clusters, criterion="maxclust"))
        mode = "euclidean"

    n_clusters = _produced_clusters(labels, n_clusters)
    labels_frame, labels_csv = _write_cluster_labels_csv(registry, labels, n_clusters, output_dir)

    # Medoids need a distance matrix; without one (Euclidean mode, or an LMNN mode
    # that did not return it) fall back to nearest-to-centroid in feature space.
    if cell_selection == "medoid" and distance_matrix is None:
        raise ValueError(
            "cell_selection='medoid' needs a learned distance matrix, which only a "
            "per-cell lmnn_mode ('lowrank', 'diagonal') with "
            "locally_weighted=True produces. Euclidean clustering and "
            "lmnn_mode='global' have no such matrix — use cell_selection='centroid' "
            "(or 'auto', which falls back automatically)."
        )
    use_medoid = distance_matrix is not None and cell_selection in {"auto", "medoid"}

    representative_cells = None
    if use_medoid:
        from ..clustering.medoid import select_medoids

        medoids = select_medoids(distance_matrix, labels, candidates)
        representative_cells = pd.DataFrame(
            {
                "cluster_label": list(medoids),
                "latitude": [features_df["latitude"].iloc[i] for i in medoids.values()],
                "longitude": [features_df["longitude"].iloc[i] for i in medoids.values()],
            }
        )
    # The distances are not needed any more: free them before the extraction reads the climate.
    distance_matrix = None
    if draws_cells:
        representative_cells = None
        resolved_cell_selection = cell_selection
    else:
        resolved_cell_selection = "medoid" if use_medoid else "centroid"

    return _finalize_reduced_grid(
        datasets=datasets,
        registry=registry,
        features_df=features_df,
        feature_columns=feature_columns,
        labels=labels,
        labels_frame=labels_frame,
        labels_csv=labels_csv,
        n_clusters=n_clusters,
        representative_cells=representative_cells,
        resolved_cell_selection=resolved_cell_selection,
        mode=mode,
        supervision=supervision_result,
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
        seed=seed if draws_cells else None,
        placement=placement,
        learned_metric_dir=learned_metric_dir,
        static_fields=static_fields,
        drop_leap_days=drop_leap_days,
        candidates=candidates,
    )
