"""Reading and checking the input (:func:`check_inputs`) before a run."""

from __future__ import annotations

import contextvars
import warnings

import numpy as np

from ._common import _DEFAULT_CLIMATE_VARIABLES, _KNOWN_CLIMATE_VARIABLES, _limits_threads, logger
from ._validate import _require_n_clusters


def _check_before_run(
    datasets,
    registry,
    n_clusters: int | None,
    climate_input=None,
    *,
    drop_leap_days: bool = False,
) -> None:
    """The cheap input checks, before any feature is built: raise on a problem, warn otherwise."""
    from ..data.checks import check_loaded_inputs

    report = check_loaded_inputs(
        datasets,
        registry,
        static_names=_static_names(climate_input),
        categorical_names=_generic_feature_defaults(climate_input)[2],
    )
    _log_input_summary(report)
    from ..data.calendar import LEAP_DAY_WARNING_START

    for w in report.warnings:
        if drop_leap_days and w.startswith(LEAP_DAY_WARNING_START):
            continue
        warnings.warn(w, UserWarning, stacklevel=3)
    report.raise_if_problems()
    if n_clusters is not None:
        _require_n_clusters(n_clusters, report.facts["grid"]["n_land_cells"])
    if drop_leap_days:
        _require_convertible_calendar(datasets, _static_names(climate_input))


def _require_convertible_calendar(datasets, static_names) -> None:
    """``drop_leap_days=True`` on a 360-day or all-leap daily calendar: refuse before the run."""
    from ..data.calendar import _OTHER_NON_365, calendar_name
    from ..features.climate import _time_step_days

    for name, ds in datasets.items():
        if name in static_names or ds is None or "time" not in ds.coords or not ds.data_vars:
            continue
        cal = calendar_name(ds["time"].values)
        step = _time_step_days(next(iter(ds.data_vars.values())))
        if cal in _OTHER_NON_365 and (step is None or step < 2.0):
            raise ValueError(
                f"drop_leap_days=True cannot convert the '{cal}' calendar of {name!r} to 365 "
                "days; it has no 29 February to remove. Resample the input to a standard or "
                "365-day calendar, or leave drop_leap_days off."
            )


def _log_input_summary(report) -> None:
    """One or two lines on what was read: the grid, the cells, the fields."""
    grid = report.facts.get("grid") or {}
    variables = report.facts.get("variables") or {}
    static = report.facts.get("static") or {}
    steps = {f"{f.get('n_time')} {f.get('step') or ''}".strip() for f in variables.values()}
    logger.info(
        f"Input: {grid.get('n_lat')} x {grid.get('n_lon')} grid, {grid.get('n_land_cells')} "
        f"cells to cluster; climate fields: {', '.join(variables) or 'none'}"
        + (f" ({' / '.join(sorted(steps))} time steps)" if steps else "")
        + (f"; static fields: {', '.join(static)}" if static else "")
    )
    for name, n in (report.facts.get("left_out") or {}).items():
        logger.info(
            f"  {n} cell(s) that have data in every other field have no {name} data and are "
            "left out"
        )


@_limits_threads
def check_inputs(
    climate_input=None,
    *,
    climate=None,
    static=None,
    land_mask=None,
    grid=None,
    n_clusters: int | None = None,
    climate_variables=None,
):
    """Check a gridded climate and static-field input before a long run and report any problems.

    Runs everything :func:`create_clusters` would check, plus a full scan for missing
    values, without building features or clustering. Use it before submitting a job::

        report = check_inputs(
            climate={"temperature": "tas.nc", "precipitation": "pr.nc"},
            static={"soil": ("soil.nc", "categorical")},
            n_clusters=2000,
        )
        print(report)          # grid, time axes, units, and every problem found
        report.ok              # False if create_clusters would refuse or go wrong

    What it checks:

    * the input resolves -- every required file present (see :func:`create_clusters`);
    * every field covers the grid that defines the cells (the land mask, the cell list, the
      first climate field, or for the LPJmL-FIT layout the ``soil_code`` file). A field that
      covers a larger area on the same cell centres is cut to the grid; a field that is
      shifted by less than half a cell is mapped from the nearest cell and reported under
      ``warnings``; the LPJmL-FIT layout requires the climate files on exactly the soil grid;
    * the climate files share one time axis (same dates, all daily or all monthly);
    * units, for the fields recognised as temperature, precipitation, radiation or humidity
      under any name: temperature in °C or K; precipitation in mm per time step (a flux is
      converted for the features when its units attribute says ``kg m-2 s-1`` or ``mm/s``,
      and is a problem when only its values suggest it); radiation in W m-2; humidity in %;
    * the static fields: the report lists each as categorical or continuous with its classes
      or value range, and counts the cells that are left out because a field has no data;
    * no missing values on the cells to be clustered in any input;
    * ``n_clusters``, if given, is a whole number between 1 and the number of land cells;
    * ``climate_variables``, if given, names known variables the input provides.

    Parameters
    ----------
    climate_input : GenericInputs, DataPaths, dict or str, optional
        As for :func:`create_clusters`.
    climate, static, land_mask, grid : optional
        As for :func:`create_clusters`: the input described directly, instead of
        ``climate_input``.
    n_clusters : int, optional
        The number of clusters you intend to ask for.
    climate_variables : sequence of str, optional
        As for :func:`create_clusters`.

    Returns
    -------
    InputCheck
        ``.ok``, ``.problems`` and ``.warnings`` (lists of plain sentences), and ``.facts``
        (grid size, resolution, land cells, time steps, units). ``print()`` it for a summary.
        It raises only for an argument of the wrong type; every problem with the *data* is
        reported in ``.problems``.

    Notes
    -----
    It reads every input in full once, which for a large daily dataset takes a while --
    but far less than a failed run.
    """
    from ..data.checks import InputCheck, check_loaded_inputs, full_missing_scan

    climate_input = _input_spec(climate_input, climate, static, land_mask, grid, "check_inputs")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            datasets, registry = _load_input(climate_input)
        except (FileNotFoundError, ValueError, OSError, KeyError) as e:
            return InputCheck(problems=[str(e)])

    report = check_loaded_inputs(
        datasets,
        registry,
        static_names=_static_names(climate_input),
        categorical_names=_generic_feature_defaults(climate_input)[2],
    )
    # What the loader warned about (a field mapped onto the grid from the nearest cell, for
    # example) belongs in the report, not only on the console.
    report.warnings += [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    if report.facts.get("grid", {}).get("n_land_cells"):
        report.problems += full_missing_scan(datasets, registry)
    if n_clusters is not None:
        try:
            _require_n_clusters(n_clusters, report.facts["grid"]["n_land_cells"])
        except ValueError as e:
            report.problems.append(str(e))
    if climate_variables is not None:
        try:
            _resolve_climate_variables(climate_variables, datasets, climate_input)
        except (ValueError, ImportError) as e:
            report.problems.append(str(e))
    try:
        _source_spacing(registry)
    except ValueError as e:
        # Only the one-cell-per-cluster grids need an even, square lattice; the distributed
        # grid keeps the input's own axes (finding 3.11).
        report.warnings.append(
            f"{e} (This concerns cell_selection 'medoid', 'centroid' and 'random' only.)"
        )
    return report


def _input_spec(climate_input, climate, static, land_mask, grid, function: str):
    """The input a public call describes: ``climate_input`` as given, or a GenericInputs
    built from the ``climate=``/``static=``/``land_mask=``/``grid=`` arguments.

    Exactly one of the two must be given; the spec arguments without ``climate=`` are refused
    rather than ignored.
    """
    from ..data.generic_input import GenericInputs

    spec_args = {"static": static, "land_mask": land_mask, "grid": grid}
    given = [k for k, v in spec_args.items() if v is not None]
    if climate is None:
        if given:
            raise ValueError(
                f"{function}: {', '.join(f'{k}=' for k in given)} describe the input together "
                "with climate=, which is missing. Pass climate={name: path, ...} as well."
            )
        if climate_input is None:
            raise TypeError(
                f"{function} needs an input: climate={{name: path, ...}} (plus static=, "
                "land_mask= or grid= as needed), a GenericInputs, or a DataPaths for the "
                "LPJmL-FIT file layout."
            )
        return climate_input
    if climate_input is not None:
        raise ValueError(
            f"{function}: give the input either as climate_input or as climate=/static=/"
            "land_mask=/grid=, not both."
        )
    return GenericInputs(climate=climate, static=static or {}, land_mask=land_mask, grid=grid)


#: Set by :func:`_check_arguments_only`: stop a public function where it would read input.
_ARGUMENTS_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "climclusterpy_arguments_only", default=False
)


class _ArgumentsChecked(Exception):
    """Raised by :func:`_load_input` under :func:`_check_arguments_only`."""


def _check_arguments_only(function, /, **kwargs) -> None:
    """Run ``function``'s checks of its arguments, stopping before any input is read.

    Used by ``climclu ... --dry-run`` so that a command line that would be refused is
    refused there too (finding 3.28). Raises whatever the function raises for its arguments.
    """
    token = _ARGUMENTS_ONLY.set(True)
    try:
        function(**kwargs)
    except _ArgumentsChecked:
        return
    finally:
        _ARGUMENTS_ONLY.reset(token)


def _load_input(climate_input):
    """Resolve and load ``climate_input``, dispatching to the generic path for a GenericInputs.

    Returns ``(datasets, registry)``, exactly as :func:`~climclusterpy.data.loader.load_climate_and_soil_data`
    does for a :class:`~climclusterpy.data.loader.DataPaths`/dict/directory input -- the two
    paths are interchangeable from here on.
    """
    if _ARGUMENTS_ONLY.get():
        raise _ArgumentsChecked
    from ..data.generic_input import GenericInputs, load_generic_inputs
    from ..data.loader import load_climate_and_soil_data, resolve_data_paths

    if isinstance(climate_input, GenericInputs):
        return load_generic_inputs(climate_input)
    paths = resolve_data_paths(climate_input)
    return load_climate_and_soil_data(paths)


def _static_names(climate_input) -> frozenset[str]:
    """The non-climate field names a GenericInputs spec declares, else empty.

    ``check_loaded_inputs``/``_check_before_run`` already treat ``{"soil_code",
    "soil_depth"}`` as static unconditionally -- this adds whatever a generic input's own
    ``static`` fields are called, so they aren't flagged for lacking a time dimension.
    """
    from ..data.generic_input import GenericInputs

    if isinstance(climate_input, GenericInputs):
        return frozenset(climate_input.static)
    return frozenset()


def _generic_feature_defaults(
    climate_input,
) -> tuple[dict[str, str], list[str] | None, frozenset[str]]:
    """``(variable_aggregations, static_variables, categorical_vars)`` a GenericInputs implies.

    Defaults (``{}``, ``None``, ``{"soil_code"}``) for anything that isn't a GenericInputs,
    so the LPJmL path's behavior (including ``summarize_soil_features``'s own
    ``["soil_depth", "soil_code"]`` default) is unaffected.
    """
    from ..data.generic_input import ClimateField, GenericInputs

    if not isinstance(climate_input, GenericInputs):
        return {}, None, frozenset({"soil_code"})
    aggregations = {
        name: f.aggregation
        for name, f in climate_input.climate.items()
        if isinstance(f, ClimateField) and f.aggregation
    }
    static_variables = list(climate_input.static)
    categorical = frozenset(
        name for name, f in climate_input.static.items() if f.kind == "categorical"
    )
    return aggregations, static_variables, categorical


def _resolve_climate_variables(climate_variables, datasets, climate_input=None) -> list[str]:
    """The climate variables to summarize: the caller's list, checked, or the defaults present."""
    from ..data.generic_input import GenericInputs

    if isinstance(climate_input, GenericInputs):
        # A generic input names its own climate fields -- there is no fixed known set to
        # check against, just the fields the spec actually declared. A field whose name
        # (or data) matches a known climate variable (temperature, say, named "temperature"
        # rather than "tas") dispatches under that variable's logical short code instead of
        # its own key, so it keeps that variable's unit handling -- see
        # resolve_variable_dispatch_names().
        from ..features.climate import resolve_variable_dispatch_names

        climate_datasets = {k: datasets[k] for k in climate_input.climate if k in datasets}
        dispatch_names = resolve_variable_dispatch_names(climate_datasets)
        known = sorted(set(dispatch_names.values()))
        if climate_variables is None:
            return known
        names = (
            [climate_variables] if isinstance(climate_variables, str) else list(climate_variables)
        )
        translated = [dispatch_names.get(n, n) for n in names]
        unknown = [n for n, t in zip(names, translated) if t not in known and t != "spei"]
        if unknown:
            raise ValueError(
                f"Unknown climate_variables {unknown}; this input provides {known} (and "
                "'spei' when tas, pr and rsds are among them)."
            )
        if "spei" in translated:
            _require_spei_inputs(known)
        return translated

    if climate_variables is None:
        # Humidity is an optional input: summarize it when it is there, say nothing when not.
        return [v for v in _DEFAULT_CLIMATE_VARIABLES if v != "hurs" or "humid" in datasets]
    names = [climate_variables] if isinstance(climate_variables, str) else list(climate_variables)
    unknown = [v for v in names if v not in _KNOWN_CLIMATE_VARIABLES]
    if unknown:
        raise ValueError(
            f"Unknown climate_variables {unknown}; the known ones are "
            f"{list(_KNOWN_CLIMATE_VARIABLES)} (tas = temperature, pr = precipitation, rsds/rlds "
            "= short/long-wave radiation, hurs = humidity, spei = drought index)."
        )
    if "hurs" in names and "humid" not in datasets:
        raise ValueError(
            "climate_variables asks for 'hurs' (humidity), but the input has no humid file."
        )
    if "spei" in names:
        _require_spei_inputs(["tas", "pr", "rsds"])
    return names


def _require_spei_inputs(available) -> None:
    """``"spei"`` needs tas, pr, rsds and the pyet package: say so before any work is done."""
    import importlib.util

    missing = [v for v in ("tas", "pr", "rsds") if v not in available]
    if missing:
        raise ValueError(
            f"climate_variables asks for 'spei', which needs temperature (tas), precipitation "
            f"(pr) and short-wave radiation (rsds); this input has no {missing}."
        )
    if importlib.util.find_spec("pyet") is None:
        raise ImportError(
            "climate_variables asks for 'spei', which needs the pyet package: "
            "pip install 'climclusterpy-base[spei]' (or climclusterpy[spei])."
        )


def _source_spacing(registry) -> float:
    """The original grid's cell size in degrees, read off its latitude axis.

    Taken from the axis's two ends, ``(last - first) / (n - 1)``, after checking that every
    step agrees with it. Before 0.3.0 it was the smallest gap between neighbours, which float32
    storage shrinks: 0.070297° instead of 0.0703125° on the 9 km German grid, enough to put
    every cell off its own lattice and stop the build.
    """
    grid = registry.get_original_grid()
    axis, what = np.sort(np.asarray(grid.latitudes, dtype=float)), "latitude"
    if axis.size < 2:
        axis, what = np.sort(np.asarray(grid.longitudes, dtype=float)), "longitude"
    if axis.size < 2:
        raise ValueError("Cannot infer the grid spacing of a one-cell grid.")
    step = (axis[-1] - axis[0]) / (axis.size - 1)
    steps = np.diff(axis)
    tolerance = 10.0**-5 + 8.0 * float(np.finfo(np.float32).eps) * float(np.max(np.abs(axis)))
    if np.any(np.abs(steps - step) > tolerance):
        raise ValueError(
            f"The input's {what} axis is not evenly spaced (steps from {steps.min():.6f}° to "
            f"{steps.max():.6f}°), so the reduced grid cannot be put on the input's own "
            "lattice. With cell_selection='medoid' or 'centroid', placement='cluster_center' "
            "searches for a lattice instead."
        )
    lons = np.sort(np.asarray(grid.longitudes, dtype=float))
    if what == "latitude" and lons.size >= 2:
        lon_step = (lons[-1] - lons[0]) / (lons.size - 1)
        lon_tol = 10.0**-5 + 8.0 * float(np.finfo(np.float32).eps) * float(np.max(np.abs(lons)))
        evenly = not np.any(np.abs(np.diff(lons) - lon_step) > lon_tol)
        if evenly and abs(lon_step - step) > max(tolerance, lon_tol):
            # The packed grid declares one cell size for both axes; the model would read
            # cells of the wrong area (finding 2.14).
            raise ValueError(
                f"The input's cells are not square ({step:g}° of latitude by {lon_step:g}° of "
                "longitude). The one-cell-per-cluster grids ('medoid', 'centroid', 'random') "
                "declare one cell size for both axes, so the model would see cells of the "
                "wrong area. Use cell_selection='distributed', which keeps the input's own "
                "axes, or regrid the input to square cells."
            )
    return float(step)
