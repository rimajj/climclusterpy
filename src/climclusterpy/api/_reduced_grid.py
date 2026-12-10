"""Writing the reduced grid: cell choice, extraction and the files the model reads."""

from __future__ import annotations

import os
import tempfile
import warnings

import numpy as np
import pandas as pd

from ._common import _SAMPLED_CELL_CHOICES, _SOIL_FIELDS, logger
from ._inputs import _source_spacing, _static_names
from ._results import CreateClustersResult, SupervisionResult
from ._run_record import _save_run_record
from ._validate import _require_n_clusters


def _write_cluster_labels_csv(
    registry, labels: np.ndarray, n_clusters: int, output_dir: str
) -> tuple[pd.DataFrame, str]:
    """Write the canonical per-cell label table and return it with its path."""
    lats, lons = registry.get_valid_lat_lon()
    frame = pd.DataFrame(
        {
            "cell_id": registry.get_valid_original_ids(),
            "latitude": lats,
            "longitude": lons,
            "cluster_label": np.asarray(labels).reshape(-1),
        }
    )
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"cluster_labels_with_coords_nr_of_clusters_{n_clusters}.csv")
    frame.to_csv(path, index=False)
    return frame, path


def _resolve_cell_budget(
    cell_selection: str, npatch: int, cells_per_cluster: int | None, n_repeat: int
) -> tuple[int, int]:
    """``(cells_per_cluster, patches_per_cell)`` for a cell choice, or a ValueError saying why not.

    ``npatch`` is the patch budget per cluster. A single-cell choice spends it all in one cell;
    ``"distributed"`` splits it evenly over ``cells_per_cluster`` cells, so every choice costs
    the vegetation model the same number of patches per cluster and the results are comparable.
    """
    _require_n_clusters(npatch, name="npatch (patches per cluster)")
    _require_n_clusters(n_repeat, name="n_repeat (copies of each chosen cell)")
    if cells_per_cluster is not None:
        _require_n_clusters(cells_per_cluster, name="cells_per_cluster")
    if cell_selection != "distributed":
        if cells_per_cluster is not None:
            raise ValueError(
                f"cells_per_cluster only applies to cell_selection='distributed'; got "
                f"cell_selection={cell_selection!r}, which writes one cell per cluster."
            )
        return 1, int(npatch)
    if cells_per_cluster is None:
        raise ValueError(
            "cell_selection='distributed' needs cells_per_cluster: how many member cells of "
            "each cluster to simulate. Each then runs npatch // cells_per_cluster patches, e.g. "
            "npatch=25, cells_per_cluster=25 -> 25 cells of 1 patch each."
        )
    if int(cells_per_cluster) < 1:
        raise ValueError(f"cells_per_cluster must be >= 1; got {cells_per_cluster}.")
    if n_repeat != 1:
        raise ValueError(
            "n_repeat applies to single-cell choices (it copies one cell's climate into several "
            "columns); cell_selection='distributed' already writes several different cells. "
            "Leave n_repeat=1."
        )
    if npatch % cells_per_cluster:
        raise ValueError(
            f"npatch={npatch} patches per cluster cannot be split evenly over "
            f"cells_per_cluster={cells_per_cluster} cells; choose values where cells_per_cluster "
            f"divides npatch (e.g. {cells_per_cluster} x {max(1, npatch // cells_per_cluster)} = "
            f"{cells_per_cluster * max(1, npatch // cells_per_cluster)})."
        )
    return int(cells_per_cluster), int(npatch) // int(cells_per_cluster)


def _load_extraction_inputs(datasets, registry, labels_csv: str):
    """The label table and the (lazily opened) climate fields every timeseries extractor reads."""
    from ..timeseries.representative import load_and_clean_cluster_labels

    df_labels = load_and_clean_cluster_labels(labels_csv, registry)

    # Any dataset with a time dimension is a climate input to carry through to the writer --
    # the fixed LPJmL set, "humid", or a custom name from a non-LPJmL input alike. soil_code
    # and soil_depth are static (no time dimension) and are never part of this dict.
    # Nothing is loaded here: the extractors read only the cells they chose.
    climate = {
        name: ds
        for name, ds in datasets.items()
        if name not in ("soil_code", "soil_depth")
        and any("time" in ds[v].dims for v in ds.data_vars)
    }
    return df_labels, climate


def _extract_cluster_timeseries(
    datasets,
    registry,
    labels_csv: str,
    *,
    features_df: pd.DataFrame,
    representative_cells: pd.DataFrame | None,
    n_jobs: int,
    preload_climate: bool,
    selection_method: str | None = None,
    seed: int | None = None,
    fields=None,
    candidates: np.ndarray | None = None,
):
    """Extract one representative timeseries per cluster, ready for NetCDF writing.

    Only the chosen cells are read, and only for the fields that will be written.
    """
    from ..timeseries.representative import draw_random_cells, extract_representative_cells

    df_labels, climate = _load_extraction_inputs(datasets, registry, labels_csv)
    if selection_method == "random" and candidates is not None:
        # Drawn here, from the candidates only; the extractor then uses the drawn cells.
        representative_cells = draw_random_cells(
            sorted(df_labels["cluster_label"].unique()),
            _candidate_members(df_labels, candidates),
            seed,
        )
    soil_code = datasets.get("soil_code")
    soil_depth = datasets.get("soil_depth")
    if selection_method is None:
        selection_method = (
            "precomputed_cells" if representative_cells is not None else "precomputed_features"
        )

    return extract_representative_cells(
        sorted(df_labels["cluster_label"].unique()),
        df_labels,
        climate,
        soil_code.to_dataframe().reset_index() if soil_code is not None else None,
        soil_depth.to_dataframe().reset_index() if soil_depth is not None else None,
        soil_code,
        soil_depth,
        n_jobs=n_jobs,
        selection_method=selection_method,
        features_df=features_df,
        representative_cells=representative_cells,
        seed=seed,
        fields=fields,
        # Double-precision input is written in single precision, as when the climate was
        # loaded whole (preload_climate=True did that cast).
        as_float32=preload_climate,
    )


def _stamp_cell_selection(paths, attrs: dict) -> None:
    """Write the cell-choice and patch arithmetic into each NetCDF's global attributes."""
    import netCDF4 as nc4

    for path in paths:
        with nc4.Dataset(path, "a") as ncf:
            for key, value in attrs.items():
                ncf.setncattr(key, value)


def _selected_cells_table(timeseries, labels_frame: pd.DataFrame) -> pd.DataFrame:
    """``cluster_label, cell_id, latitude, longitude, slot`` for every written cell."""
    dim = "cell" if "cell" in timeseries.dims else "cluster"
    table = pd.DataFrame(
        {
            "cluster_label": np.asarray(timeseries["cluster_label"].values).astype(int),
            "latitude": np.asarray(timeseries["latitude"].values, dtype=float),
            "longitude": np.asarray(timeseries["longitude"].values, dtype=float),
        }
    )
    if "cell_id" in timeseries and dim == "cell":
        table["cell_id"] = np.asarray(timeseries["cell_id"].values).astype(int)
        # The distributed extractor writes longitudes in [-180, 180]; report the source's.
        src = labels_frame.set_index("cell_id")
        table["latitude"] = src.loc[table["cell_id"], "latitude"].to_numpy()
        table["longitude"] = src.loc[table["cell_id"], "longitude"].to_numpy()
    else:
        key = labels_frame[["cell_id", "latitude", "longitude"]].copy()
        for c in ("latitude", "longitude"):
            # One side may be single, the other double precision: 47.1 is 47.09999847 as a
            # single, which rounds differently. Compare both as singles.
            key[c] = key[c].astype("float32").astype(float).round(5)
            table[c] = table[c].astype("float32").astype(float).round(5)
        table = table.merge(key, on=["latitude", "longitude"], how="left", validate="one_to_one")
        if table["cell_id"].isna().any():
            raise RuntimeError(
                f"{int(table['cell_id'].isna().sum())} written cell(s) could not be matched to "
                "a cell of the input grid by their coordinates. This is a bug in climclusterpy; "
                "please report it with the grid's latitude and longitude axes."
            )
        table["cell_id"] = table["cell_id"].astype(int)
        table["latitude"] = np.asarray(timeseries["latitude"].values, dtype=float)
        table["longitude"] = np.asarray(timeseries["longitude"].values, dtype=float)
    table["slot"] = table.groupby("cluster_label").cumcount()
    return table[["cluster_label", "cell_id", "latitude", "longitude", "slot"]]


def _require_complete_series(timeseries) -> None:
    """Refuse to write a model input whose chosen cells have gaps in their climate series.

    The feature summaries skip missing values, so a land cell missing some time steps
    clusters without complaint -- but if it is the cell chosen to stand for its cluster, the
    gap is copied into the model's forcing file, where the model cannot skip it.
    """
    gaps = []
    for name in timeseries.data_vars:
        if "time" not in timeseries[name].dims:
            continue
        da = timeseries[name]
        missing = da.isnull().any("time")
        n = int(missing.sum())
        if n:
            gaps.append(f"{name} ({n} of {missing.size})")
    if gaps:
        raise ValueError(
            "The cells chosen to stand for their clusters have missing values (NaN) in their "
            f"climate series: {', '.join(gaps)} chosen cells. The model cannot run on a "
            "forcing file with gaps. Fill the gaps in the input, or leave the affected cells "
            "out of the land mask; check_inputs(<input>) lists every land cell with a gap."
        )


def _resolve_write_fields(write_fields, datasets) -> frozenset[str] | None:
    """``write_fields`` checked against the fields the input actually has; ``None`` = all."""
    if write_fields is None:
        return None
    if isinstance(write_fields, str):
        write_fields = (write_fields,)
    fields = frozenset(str(f) for f in write_fields)
    unknown = sorted(fields - set(datasets))
    if unknown or not fields:
        raise ValueError(
            f"write_fields names {unknown or 'nothing'}; the input provides "
            f"{sorted(datasets)}. Pass a non-empty subset of those, or None for all of them."
        )
    return fields


def _carry_quantity_attrs(timeseries, datasets) -> None:
    """Give each extracted field the units and names of its input variable (finding 2.8).

    Extraction works on bare arrays, so the attributes are lost on the way; the written files
    hold the input's values and must say in which units.
    """
    from ..grid.build import quantity_attrs

    for name in timeseries.data_vars:
        source = datasets.get(name)
        if source is None:
            continue
        da = source[name] if name in source.data_vars else next(iter(source.data_vars.values()))
        attrs = quantity_attrs(da.attrs)
        if attrs:
            timeseries[name].attrs.update(attrs)


def _apply_leap_days(timeseries, drop_leap_days: bool):
    """``timeseries`` without 29 February on a 365-day calendar when asked; else unchanged."""
    if not drop_leap_days:
        return timeseries
    from ..data.calendar import drop_leap_days_from

    return drop_leap_days_from(timeseries)


def _only_fields(timeseries, fields, datasets):
    """``timeseries`` without the input fields that are not to be written.

    Only variables named after an input field are candidates; the bookkeeping the writers need
    (labels, coordinates, cell ids) is never dropped.
    """
    # The extractors always make soil_code/soil_depth columns, all-missing when the input has no
    # such field; written out they become a soil map of fill values (soil_code: -2147483648 at
    # every land cell) that a model reads without complaint. Never write a field nobody supplied.
    absent = [v for v in _SOIL_FIELDS if v in timeseries.data_vars and v not in datasets]
    if fields is None:
        return timeseries.drop_vars(absent)
    return timeseries.drop_vars(
        absent + [v for v in timeseries.data_vars if v in datasets and v not in fields]
    )


def _extra_static_fields(climate_input, datasets, write_fields) -> list[str]:
    """A generic input's own static fields (beyond the soil pair) that are to be written."""
    fields = _resolve_write_fields(write_fields, datasets)
    return [
        name
        for name in sorted(_static_names(climate_input))
        if name not in _SOIL_FIELDS and (fields is None or name in fields)
    ]


def _grid_anchor_field(fields, datasets, static_fields) -> str | None:
    """A static field to build the grid files around when no other field is to be written.

    The grid writers take the lattice and the file names from the fields they write
    themselves: the climate fields and the soil pair. When ``write_fields`` names only a
    generic input's own static fields, the first of them is handed to the writer so that a
    grid exists; :func:`_write_static_fields` then replaces that file with the exact cut
    (the field's own type and attributes).
    """
    if fields is None or not static_fields:
        return None
    for name in fields:
        if name in _SOIL_FIELDS:
            return None
        if any("time" in datasets[name][v].dims for v in datasets[name].data_vars):
            return None
    return static_fields[0]


def _with_anchor_field(timeseries, datasets, anchor: str | None):
    """``timeseries`` plus the anchor field's value at each chosen cell (see above)."""
    if anchor is None:
        return timeseries
    ds = datasets[anchor]
    values = ds[next(iter(ds.data_vars))].sel(
        latitude=timeseries["latitude"], longitude=timeseries["longitude"]
    )
    return timeseries.assign({anchor: (timeseries["latitude"].dims, np.asarray(values.values))})


def _check_static_placement(static_fields, placement: str) -> None:
    """Refuse, before any work, a layout that could not carry ``static_fields``."""
    if static_fields and placement == "cluster_center":
        raise ValueError(
            f"placement='cluster_center' cannot write the static field(s) {static_fields}: that "
            "layout records no source cell per grid position. Use the default "
            "placement='native', or leave them out of the output with write_fields= (they are "
            "still used for clustering)."
        )


def _write_static_fields(
    result, datasets, names, *, overwrite: bool, replace: str | None = None
) -> dict[str, str]:
    """Cut each named static field to the finished reduced grid, beside its climate files.

    Each grid position gets the value of the cell whose climate it carries, on the same lattice
    as the climate NetCDFs (:func:`~climclusterpy.io.subset.subset_inputs` does the cutting). The
    file is named like the climate files, with the field's name in front. ``replace`` names a
    field the grid writer has already written as a stand-in (:func:`_grid_anchor_field`); its
    file is replaced whatever ``overwrite`` says.
    """
    from .._cache import fingerprint
    from ..grid.build import reusable_file, stamp_content_key
    from ..io.subset import _lattice, _subset_netcdf

    if not names:
        return {}
    # "<field><suffix>.nc": the suffix of any written field's file, e.g. "_4_clusters_…nc".
    field, path = next(
        (k, p)
        for k, p in result.netcdf_files.items()
        if not k.startswith("__") and p.endswith(".nc") and os.path.basename(p).startswith(k)
    )
    suffix = os.path.basename(path)[len(field) :]
    slots, lattice = result.slot_sources, _lattice(result)
    written = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            dst = os.path.join(result.output_dir, f"{name}{suffix}")
            # What the file is written from: the field's values and where each slot takes
            # them from. With overwrite=False an identical earlier file is reused, any other
            # refused, as for the climate files (finding 1.4).
            field_values = [np.asarray(v.values) for v in datasets[name].data_vars.values()]
            key = fingerprint(
                *field_values,
                slots[["slot", "cell_id", "grid_latitude", "grid_longitude"]].to_numpy(),
                name,
            )
            if not overwrite and name != replace and reusable_file(dst, key):
                written[name] = dst
                continue
            src = os.path.join(tmp, f"{name}.nc")
            datasets[name].to_netcdf(src)
            # Written beside the target and moved over it: the lattice was read from the
            # stand-in file, which may be the very file being replaced.
            _subset_netcdf(src, dst + ".part", slots, lattice, n_jobs=1)
            os.replace(dst + ".part", dst)
            stamp_content_key(dst, key)
            written[name] = dst
    return written


def _feature_table_for_result(features_df, feature_columns) -> pd.DataFrame | None:
    """The identifying columns plus the clustered feature columns, as a copy; ``None`` when no
    feature table was built.
    """
    if features_df is None or not feature_columns:
        return None
    ids = [c for c in ("cell_id", "latitude", "longitude") if c in features_df.columns]
    return features_df[ids + list(feature_columns)].reset_index(drop=True).copy()


def _resolve_candidate_cells(candidate_cells, registry) -> np.ndarray | None:
    """``candidate_cells`` as one boolean per valid cell, in ``cell_id`` order; ``None`` = all."""
    import xarray as xr

    if candidate_cells is None:
        return None
    lats, lons = registry.get_valid_lat_lon()
    n_cells = len(lats)
    if isinstance(candidate_cells, xr.DataArray):
        from ..data.coords import LAT_NAMES, LON_NAMES

        lat = next((n for n in LAT_NAMES if n in candidate_cells.dims), None)
        lon = next((n for n in LON_NAMES if n in candidate_cells.dims), None)
        if lat is None or lon is None or candidate_cells.ndim != 2:
            raise ValueError(
                "candidate_cells as a DataArray must be a 2-D field on the input's latitude "
                f"and longitude; got dimensions {candidate_cells.dims}."
            )
        try:
            picked = candidate_cells.sel(
                {lat: xr.DataArray(lats, dims="cell"), lon: xr.DataArray(lons, dims="cell")},
                method="nearest",
                tolerance=1e-4,
            )
        except KeyError as err:
            raise ValueError(
                "candidate_cells does not cover every cell of the input grid: it must be on "
                "the same latitude and longitude axes as the input."
            ) from err
        values = np.asarray(picked.values)
        mask = np.zeros(n_cells, dtype=bool)
        ok = ~pd.isna(values)
        mask[ok] = values[ok].astype(bool)
    else:
        mask = np.asarray(candidate_cells)
        if mask.ndim != 1 or mask.size != n_cells:
            raise ValueError(
                f"candidate_cells must be an xarray.DataArray on the input grid or one value "
                f"per cell in cell_id order ({n_cells} cells); got shape {mask.shape}."
            )
        mask = mask.astype(bool)
    if not mask.any():
        raise ValueError("candidate_cells allows no cell at all.")
    return mask


def _candidate_members(df_labels: pd.DataFrame, candidates: np.ndarray | None) -> pd.DataFrame:
    """The rows of ``df_labels`` a cell may be drawn from.

    These are the candidates of every cluster, or all its members when it has no candidate.
    Row order is kept.
    """
    if candidates is None:
        return df_labels
    allowed = candidates[df_labels["cell_id"].to_numpy(dtype=int)]
    has_any = pd.Series(allowed).groupby(df_labels["cluster_label"].to_numpy()).transform("any")
    return df_labels[allowed | ~has_any.to_numpy()]


def _centroid_cells(features_df: pd.DataFrame, labels: np.ndarray, candidates: np.ndarray):
    """The candidate nearest each cluster's mean in feature space, as a representative table.

    The rule of :func:`~climclusterpy.timeseries.select_representative_by_features`, with the
    choice restricted to candidate cells; the mean is still that of all members.
    """
    from ..features.assemble import METADATA_COLUMNS

    columns = [
        c
        for c in features_df.columns
        if c not in METADATA_COLUMNS and pd.api.types.is_numeric_dtype(features_df[c])
    ]
    X = features_df[columns].to_numpy(dtype=float)
    rows = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        distance = np.sqrt(((X[members] - np.nanmean(X[members], axis=0)) ** 2).sum(axis=1))
        if candidates[members].any():
            distance = np.where(candidates[members], distance, np.inf)
        rows.append(members[int(np.argmin(distance))])
    chosen = features_df.iloc[rows]
    return pd.DataFrame(
        {
            "cluster_label": np.unique(labels),
            "latitude": chosen["latitude"].to_numpy(),
            "longitude": chosen["longitude"].to_numpy(),
        }
    )


def _finalize_reduced_grid(
    *,
    datasets,
    registry,
    features_df: pd.DataFrame,
    feature_columns: list,
    labels: np.ndarray,
    labels_frame: pd.DataFrame,
    labels_csv: str,
    n_clusters: int,
    representative_cells: pd.DataFrame | None,
    resolved_cell_selection: str,
    mode: str,
    supervision: SupervisionResult | None,
    diagnostics: dict,
    output_dir: str,
    n_repeat: int,
    npatch: int,
    min_grid_spacing: float,
    overwrite: bool,
    n_jobs: int,
    preload_climate: bool,
    cells_per_cluster: int = 1,
    patches_per_cell: int | None = None,
    seed: int | None = None,
    placement: str = "native",
    write_fields=None,
    learned_metric_dir: str | None = None,
    static_fields: list[str] | tuple[str, ...] = (),
    drop_leap_days: bool = False,
    candidates: np.ndarray | None = None,
) -> CreateClustersResult:
    """The tail every reduced-grid route shares: timeseries, id mapping, NetCDFs, result.

    Factored out when :func:`create_regions` arrived, so the two public doors cannot drift. The
    round trip depends on the id mapping being created *before* the NetCDF write — the grid writer
    puts the compact map next to it and both CSVs are needed to reconstruct — and that ordering is
    the kind of thing a second copy loses within one release.

    The two drawn cell choices branch here, so both doors get them:

    * ``"random"`` draws one member per cluster and builds with
      :func:`~climclusterpy.grid.native.build_reduced_grid`, so the drawn cell is placed at its
      own latitude. Medoid and centroid do the same under ``placement="native"`` (the default
      since 0.3.0); ``"cluster_center"`` keeps the old centre-latitude lattice.
    * ``"distributed"`` draws ``cells_per_cluster`` members per cluster and writes each at its
      own position on the source grid (:func:`~climclusterpy.grid.distributed.write_distributed_grid`).
    """
    from ..grid.build import create_cluster_id_mapping, create_cluster_nc_files

    patches_per_cell = int(npatch) if patches_per_cell is None else int(patches_per_cell)
    diagnostics["cell_selection"] = resolved_cell_selection
    diagnostics["placement"] = placement
    diagnostics["cells_per_cluster"] = int(cells_per_cluster)
    diagnostics["drop_leap_days"] = bool(drop_leap_days)
    diagnostics["patches_per_cell"] = patches_per_cell
    if resolved_cell_selection in _SAMPLED_CELL_CHOICES:
        diagnostics["cell_selection_seed"] = seed
    stamp = {
        "cell_selection": resolved_cell_selection,
        "cell_placement": placement,
        "npatch_per_cluster": int(npatch),
        "cells_per_cluster": int(cells_per_cluster),
        "patches_per_cell": patches_per_cell,
    }
    if seed is not None:
        stamp["cell_selection_seed"] = int(seed)

    id_mapping_csv: str | None
    compact_map_csv: str | None
    distributed_mapping_csv: str | None = None
    fields = _resolve_write_fields(write_fields, datasets)
    if fields is not None:
        diagnostics["write_fields"] = sorted(fields)
    anchor = _grid_anchor_field(fields, datasets, list(static_fields))

    if candidates is not None:
        per_cluster = pd.Series(candidates).groupby(np.asarray(labels)).any()
        without = int((~per_cluster).sum())
        diagnostics["candidate_cells"] = {
            "n_candidates": int(candidates.sum()),
            "n_excluded": int((~candidates).sum()),
            "n_clusters_without_candidate": without,
        }
        if without:
            warnings.warn(
                f"{without} of {len(per_cluster)} clusters contain no candidate cell "
                "(candidate_cells); for these the cell is chosen among all members.",
                UserWarning,
                stacklevel=3,
            )
        if resolved_cell_selection == "centroid" and representative_cells is None:
            representative_cells = _centroid_cells(features_df, np.asarray(labels), candidates)

    if resolved_cell_selection == "distributed":
        from ..grid.distributed import write_distributed_grid
        from ..timeseries.distributed import extract_distributed_cells

        # Never preloaded: the extractor reads only the drawn cells, straight from the input
        # files where it can and in time chunks otherwise. Loading a whole field first would
        # hold its full grid in memory (35 GB for a daily global field).
        df_labels, climate = _load_extraction_inputs(datasets, registry, labels_csv)
        soil_code = datasets.get("soil_code")
        soil_depth = datasets.get("soil_depth")
        if fields is not None:
            # A field nobody asked for is not read at all: on a daily global forcing the
            # climate read is nearly all of the cost of a distributed grid.
            climate = {name: ds for name, ds in climate.items() if name in fields}
        if anchor is not None:
            climate = {anchor: datasets[anchor]}
        timeseries = extract_distributed_cells(
            sorted(df_labels["cluster_label"].unique()),
            _candidate_members(df_labels, candidates),
            climate,
            soil_code.to_dataframe().reset_index() if soil_code is not None else None,
            soil_depth.to_dataframe().reset_index() if soil_depth is not None else None,
            soil_code,
            soil_depth,
            cells_per_cluster=int(cells_per_cluster),
            n_jobs=n_jobs,
            seed=seed,
            preload=False,
        )
        _require_complete_series(timeseries)
        timeseries = _only_fields(timeseries, fields, datasets)
        timeseries = _apply_leap_days(timeseries, drop_leap_days)
        _carry_quantity_attrs(timeseries, datasets)
        netcdf_files = write_distributed_grid(
            timeseries,
            registry,
            output_dir,
            n_clusters=n_clusters,
            cluster_method=mode,
            extra_attrs=stamp,
            overwrite=overwrite,
        )
        distributed_mapping_csv = netcdf_files["__distributed_mapping__"]
        id_mapping_csv = compact_map_csv = None
    elif resolved_cell_selection == "random":
        from ..grid.native import build_reduced_grid

        timeseries = _extract_cluster_timeseries(
            datasets,
            registry,
            labels_csv,
            features_df=features_df,
            representative_cells=None,
            n_jobs=n_jobs,
            preload_climate=preload_climate,
            selection_method="random",
            seed=seed,
            fields=fields,
            candidates=candidates,
        )
        _require_complete_series(timeseries)
        timeseries = _only_fields(timeseries, fields, datasets)
        timeseries = _with_anchor_field(timeseries, datasets, anchor)
        timeseries = _apply_leap_days(timeseries, drop_leap_days)
        _carry_quantity_attrs(timeseries, datasets)
        netcdf_files = build_reduced_grid(
            timeseries,
            output_dir,
            source_spacing=_source_spacing(registry),
            labels_csv=labels_csv,
            n_repeat=n_repeat,
            npatch=patches_per_cell,
            timeseries_type="random",
            cluster_method=mode,
            overwrite=overwrite,
        )
        id_mapping_csv = netcdf_files["__id_mapping__"]
        compact_map_csv = os.path.join(output_dir, f"cluster_compact_map_{n_clusters}.csv")
    elif placement == "native":
        from ..grid.native import build_reduced_grid

        timeseries = _extract_cluster_timeseries(
            datasets,
            registry,
            labels_csv,
            features_df=features_df,
            representative_cells=representative_cells,
            n_jobs=n_jobs,
            preload_climate=preload_climate,
            fields=fields,
        )
        _require_complete_series(timeseries)
        timeseries = _only_fields(timeseries, fields, datasets)
        timeseries = _with_anchor_field(timeseries, datasets, anchor)
        timeseries = _apply_leap_days(timeseries, drop_leap_days)
        _carry_quantity_attrs(timeseries, datasets)
        netcdf_files = build_reduced_grid(
            timeseries,
            output_dir,
            source_spacing=_source_spacing(registry),
            labels_csv=labels_csv,
            n_repeat=n_repeat,
            npatch=npatch,
            timeseries_type="representative",
            aggregation_type="monthly",
            cluster_method=mode,
            overwrite=overwrite,
        )
        id_mapping_csv = netcdf_files["__id_mapping__"]
        compact_map_csv = os.path.join(output_dir, f"cluster_compact_map_{n_clusters}.csv")
    else:
        timeseries = _extract_cluster_timeseries(
            datasets,
            registry,
            labels_csv,
            features_df=features_df,
            representative_cells=representative_cells,
            n_jobs=n_jobs,
            preload_climate=preload_climate,
            fields=fields,
        )
        _require_complete_series(timeseries)
        timeseries = _only_fields(timeseries, fields, datasets)
        timeseries = _apply_leap_days(timeseries, drop_leap_days)
        _carry_quantity_attrs(timeseries, datasets)

        # Create the id mapping first so its path is known, and so the grid writer puts
        # the compact map next to it — both CSVs are needed to reconstruct.
        _, id_mapping_csv = create_cluster_id_mapping(
            n_clusters=n_clusters,
            n_repeat=n_repeat,
            labels_csv=labels_csv,
            output_dir=output_dir,
            cluster_labels_order=timeseries["cluster_label"].values.tolist(),
        )

        netcdf_files = create_cluster_nc_files(
            timeseries_dataset=timeseries,
            output_dir=output_dir,
            n_repeat=n_repeat,
            npatch=npatch,
            aggregation_type="monthly",
            timeseries_type="representative",
            parallel=False,
            labels_csv=labels_csv,
            id_mapping_csv=id_mapping_csv,
            cluster_method=mode,
            min_grid_spacing=min_grid_spacing,
            overwrite=overwrite,
        )
        compact_map_csv = os.path.join(output_dir, f"cluster_compact_map_{n_clusters}.csv")

    if compact_map_csv is not None and not os.path.exists(compact_map_csv):
        compact_map_csv = None

    _stamp_cell_selection(
        [p for k, p in netcdf_files.items() if not k.startswith("__") and p.endswith(".nc")],
        stamp,
    )
    selected_cells = _selected_cells_table(timeseries, labels_frame)
    if distributed_mapping_csv is not None:
        diagnostics["n_repeated_slots"] = int(
            selected_cells.duplicated(["cluster_label", "cell_id"]).sum()
        )

    result = CreateClustersResult(
        netcdf_files=netcdf_files,
        labels=labels_frame,
        labels_csv=labels_csv,
        id_mapping_csv=id_mapping_csv,
        compact_map_csv=compact_map_csv,
        registry=registry,
        n_clusters=int(pd.Series(labels).nunique()),
        mode=mode,
        cell_selection=resolved_cell_selection,
        output_dir=output_dir,
        supervision=supervision,
        feature_columns=feature_columns,
        diagnostics=diagnostics,
        cells_per_cluster=int(cells_per_cluster),
        patches_per_cell=patches_per_cell,
        selected_cells=selected_cells,
        distributed_mapping_csv=distributed_mapping_csv,
        placement=placement,
        learned_metric_dir=learned_metric_dir,
        features=_feature_table_for_result(features_df, feature_columns),
    )
    static_files = _write_static_fields(
        result, datasets, list(static_fields), overwrite=overwrite, replace=anchor
    )
    if static_files:
        _stamp_cell_selection(list(static_files.values()), stamp)
        result.netcdf_files.update(static_files)
    _save_run_record(result)
    written = sorted(k for k in result.netcdf_files if not k.startswith("__"))
    logger.info(
        f"Reduced grid: {result.n_clusters} clusters, {result.cells_per_cluster} cell(s) each "
        f"({result.cell_selection}); wrote {len(written)} NetCDF files ({', '.join(written)}) "
        f"and the mapping tables to {output_dir}"
    )
    return result
