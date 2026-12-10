"""Command-line interface for climclusterpy (the ``climclu`` command).

The CLI mirrors the public API of ``climclusterpy``. The headline commands do the
whole job:

* ``climclu create-clusters``  -> ``climclusterpy.create_clusters``
* ``climclu create-regions``   -> ``climclusterpy.create_regions`` (a map you already have)
* ``climclu reconstruct-grid`` -> ``climclusterpy.reconstruct_original_grid``

and the building blocks are there too:

* ``climclu cluster hierarchical`` -> ``climclusterpy.cluster_matrix``
* ``climclu supervision ...``      -> ``climclusterpy.compute_supervision``

Heavy/optional dependencies are only imported when a command that needs them runs.

Every action command takes ``--config FILE`` (YAML or JSON): its keys become the
defaults of the command's options, and anything given on the command line wins.
Top-level scalar keys apply to every command that has an option of that name; a
section named after the command (``create-clusters:``, ``reconstruct-grid:``) or
after a group (``cluster:``, ``supervision:``, optionally with a
nested subcommand section such as ``cluster: {hierarchical: {...}}``) applies to
that command only. Keys may use the option's flag spelling (``n-clusters``,
``linkage``) or its parameter name (``n_clusters``, ``linkage_method``).

Errors raised by the library for bad input (``ValueError``, ``FileNotFoundError``,
``ImportError``, ``TypeError``) are printed as a one-line ``Error: ...`` on stderr
with exit code 2. Pass ``--debug`` (``climclu --debug <command> ...``) or set
``CLIMCLUSTERPY_DEBUG=1`` to get the full traceback instead.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
from typing import Annotated

import click
import typer

from climclusterpy import _settings

DEBUG_ENV_VAR = _settings.DEBUG

# Library errors that mean "your input is wrong", reported as one line.
_USER_ERRORS = (ValueError, FileNotFoundError, ImportError, TypeError)

_LMNN_MODES = ["lowrank", "diagonal", "global"]
_CELL_SELECTIONS = ["auto", "medoid", "centroid", "random", "distributed"]
_LINKAGES = ["complete", "average", "single", "weighted", "centroid", "median", "ward"]


def _json_option(value: str | None, flag: str):
    """Parse a JSON option value, naming the flag when it is not valid JSON."""
    if value is None:
        return None
    import json

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as e:
        raise click.BadParameter(f"not valid JSON ({e}).", param_hint=flag) from e
    if not isinstance(parsed, dict):
        raise click.BadParameter("must be a JSON object, {...}.", param_hint=flag)
    return parsed


def _note_deprecated_representative(value) -> None:
    """Python hides the DeprecationWarning on the command line, so say it here."""
    if value is not None:
        typer.echo(
            "Note: --representative is deprecated and will be removed; use --cell-selection.",
            err=True,
        )


def _deprecated_cell_selection_option():
    """The old ``--representative`` spelling: hidden, same values, warns when used."""
    return typer.Option(
        None,
        "--representative",
        click_type=click.Choice(_CELL_SELECTIONS),
        hidden=True,
        help="Deprecated name of --cell-selection.",
    )


app = typer.Typer(
    help="Climate clustering CLI (climclusterpy).", pretty_exceptions_show_locals=False
)


@app.callback()
def _root(
    debug: bool = typer.Option(
        False,
        "--debug",
        help=f"Show the full Python traceback on an error (same as {DEBUG_ENV_VAR}=1).",
    ),
):
    """Climate clustering CLI (climclusterpy)."""


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _debug_enabled() -> bool:
    if _settings.debug():
        return True
    ctx = click.get_current_context(silent=True)
    return bool(ctx is not None and ctx.find_root().params.get("debug"))


def _friendly_errors(func):
    """Turn a library input error into ``Error: <message>`` on stderr, exit code 2."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except _USER_ERRORS as exc:
            if _debug_enabled():
                raise
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=2) from None

    return wrapper


def _renamed_option(value, old_value, name: str, old_name: str):
    """The value of an option that also has a deprecated former name; warn when that is used."""
    if old_value is None:
        return value
    if value is not None:
        _fail(f"{old_name} is the deprecated former name of {name}; give {name} only.")
    typer.echo(
        f"Warning: {old_name} is deprecated and will be removed in a later release; use {name}.",
        err=True,
    )
    return old_value


def _fail(message: str, code: int = 2) -> None:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=code)


def _supervision_choice(value: str | None):
    """``--supervision``: one name as given, a comma-separated list as a tuple of traits."""
    if value is None:
        return None
    names = _split_list(value)
    return names[0] if len(names) == 1 else tuple(names)


def _split_list(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def _read_config_file(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise click.BadParameter(f"config file not found: {path}")
    import yaml

    text = p.read_text(encoding="utf-8")
    try:
        if p.suffix.lower() in {".yml", ".yaml"}:
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text) if text.strip() else {}
    except (ValueError, yaml.YAMLError) as exc:  # JSONDecodeError is a ValueError
        raise click.BadParameter(f"could not read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise click.BadParameter(f"{path} must hold a mapping of option names to values")
    return data


def _option_lookup(command: click.Command) -> dict[str, tuple[click.Parameter, bool]]:
    """Map every accepted config-key spelling to ``(parameter, negated)``.

    ``negated`` is True for the off-switch of a flag pair (``--euclidean`` beside
    ``--locally-weighted``): ``euclidean: true`` in a config sets the parameter to False.
    """
    lookup: dict[str, tuple[click.Parameter, bool]] = {}
    for param in command.params:
        if param.name in {"config", "dry_run"}:
            continue
        lookup[param.name] = (param, False)
        for opt in param.opts:
            if opt.startswith("--"):
                lookup[opt[2:].replace("-", "_")] = (param, False)
        for opt in getattr(param, "secondary_opts", []):
            if opt.startswith("--"):
                lookup[opt[2:].replace("-", "_")] = (param, True)
    return lookup


def _all_config_names(command: click.Command) -> set[str]:
    """Every option and command name of the whole command tree, in config-key spelling."""
    names = set(_option_lookup(command))
    for name, sub in getattr(command, "commands", {}).items():
        names.add(name.replace("-", "_"))
        names |= _all_config_names(sub)
    return names


def _as_default(entry: tuple[click.Parameter, bool], value, key: str, source: str):
    param, negated = entry
    if isinstance(value, dict):
        raise click.BadParameter(
            f"{source}: '{key}' is given as a mapping, but the command line takes it as a "
            "plain value or a comma-separated list (for --climate and --static: "
            "name=path entries). See 'climclu <command> --help'."
        )
    if negated:
        if not isinstance(value, bool):
            raise click.BadParameter(f"{source}: '{key}' is a switch and takes true or false.")
        return not value
    # A YAML list for a comma-separated option becomes the comma string it expects.
    if isinstance(value, (list, tuple)) and not getattr(param, "multiple", False):
        return ",".join(str(v) for v in value)
    return value


def _is_section(ctx, norm: str) -> bool:
    """True when ``norm`` is the name of a command or command group."""
    root = ctx.find_root().command
    return norm in {n.replace("-", "_") for n in getattr(root, "commands", {})}


def _section(data: dict, name: str):
    for key in (name, name.replace("-", "_")):
        if isinstance(data.get(key), dict):
            return data[key]
    return None


def _config_callback(ctx: typer.Context, param: typer.CallbackParam, value: str | None):
    """Eager ``--config``: turn the file's keys into this command's option defaults."""
    if not value or ctx.resilient_parsing:
        return value
    data = _read_config_file(value)
    lookup = _option_lookup(ctx.command)

    # Command path below the root, e.g. ["cluster", "hierarchical"].
    names: list[str] = []
    c = ctx
    while c.parent is not None:
        names.insert(0, c.info_name)
        c = c.parent

    defaults: dict = {}
    unknown: list[str] = []
    known_anywhere = _all_config_names(ctx.find_root().command)
    # Top-level values are shared by all commands: apply where they fit. A key that no
    # command knows is a typing error, and so is a mapping that is not a command's section.
    for key, val in data.items():
        norm = str(key).replace("-", "_")
        if norm in lookup and not (isinstance(val, dict) and _is_section(ctx, norm)):
            defaults[lookup[norm][0].name] = _as_default(lookup[norm], val, str(key), value)
        elif norm not in known_anywhere:
            unknown.append(str(key))
    # Then the section for this command's group, then the subcommand's own section.
    scope = data
    command = ctx.find_root().command
    for name in names:
        section = _section(scope, name)
        command = getattr(command, "commands", {}).get(name, command)
        if section is None:
            break
        subcommands = {n.replace("-", "_") for n in getattr(command, "commands", {})}
        for key, val in section.items():
            norm = str(key).replace("-", "_")
            if isinstance(val, dict) and norm in subcommands:
                continue  # a nested subcommand section; picked up on the next level
            if norm in lookup:
                defaults[lookup[norm][0].name] = _as_default(lookup[norm], val, str(key), value)
            else:
                unknown.append(f"{name}.{key}")
        scope = section
    if unknown:
        raise click.BadParameter(
            f"{value}: unknown key(s) {', '.join(sorted(unknown))}. Keys are the option names "
            f"of 'climclu {' '.join(names)}' (see --help), at the top level or in a section "
            "named after the command."
        )
    ctx.default_map = {**(ctx.default_map or {}), **defaults}
    return value


def _config_option():
    return typer.Option(
        None,
        "--config",
        help="YAML/JSON file whose keys set this command's option defaults "
        "(command-line flags win).",
        callback=_config_callback,
        is_eager=True,
    )


def _dry_run_option(what: str = "Check that the input files exist, then exit without work."):
    return typer.Option(False, "--dry-run", help=what)


def _dry_run_paths(command: str, files: dict[str, str | None]) -> None:
    """Report whether each named input exists; exit 0 when all do, else 1."""
    missing = [
        f"{label}: {path}" for label, path in files.items() if path and not os.path.exists(path)
    ]
    if missing:
        typer.echo(f"dry-run: {command}: {len(missing)} input(s) not found:")
        for line in missing:
            typer.echo(f"  - {line}")
        raise typer.Exit(code=1)
    typer.echo(f"dry-run: {command}: all {sum(1 for p in files.values() if p)} input(s) found.")
    raise typer.Exit(code=0)


def _registry_from_input_config(input_config: str):
    """Build a DataRegistry from a JSON config describing the original-grid inputs.

    The JSON must provide the ``DataPaths`` fields (``precipitation``,
    ``temperature``, ``short_wave_radiation``, ``long_wave_radiation``,
    ``soil_code``, ``soil_depth`` and optional ``humid``).
    """
    from .data.loader import DataPaths, load_climate_and_soil_data

    if not os.path.exists(input_config):
        _fail(f"input config not found: {input_config}")
    with open(input_config) as f:
        cfg = json.load(f)
    try:
        paths = DataPaths(**cfg)
    except TypeError as e:
        _fail(f"invalid input config (expected DataPaths fields): {e}")
    _datasets, registry = load_climate_and_soil_data(paths)
    return registry


# The four input options are used inside Annotated[...] (default None in the signature),
# because a list-typed option cannot take its default from a call.
def _climate_option():
    return typer.Option(
        "--climate",
        help="A climate field as NAME=PATH, e.g. temperature=tas.nc; repeat for each field. "
        "Use instead of the CLIMATE_INPUT directory.",
    )


def _static_option():
    return typer.Option(
        "--static",
        help="With --climate: a static field as NAME=PATH:KIND, KIND categorical or "
        "continuous, e.g. soil=soil.nc:categorical; repeat for each field.",
    )


def _land_mask_option():
    return typer.Option(
        "--land-mask",
        help="With --climate: a NetCDF marking the cells to cluster (non-zero, not missing).",
    )


def _grid_option():
    return typer.Option(
        "--grid",
        help="With --climate, without --land-mask: the model's cell list, a CSV with lat "
        "and lon columns. With neither, every cell where all fields have data is used.",
    )


def _split_pair(value: str, flag: str, example: str) -> tuple[str, str]:
    name, sep, rest = value.partition("=")
    if not sep or not name.strip() or not rest.strip():
        raise click.BadParameter(f"{value!r}: expected {example}", param_hint=flag)
    return name.strip(), rest.strip()


def _input_arguments(climate_input, climate, static, land_mask, grid) -> dict:
    """``create_clusters``' input arguments from the command line's."""
    pairs = [_split_pair(v, "--climate", "NAME=PATH") for v in climate or ()]
    return {
        "climate_input": climate_input,
        "climate": dict(pairs) or None,
        "static": _parse_static(static) or None,
        "land_mask": land_mask,
        "grid": grid,
    }


def _parse_static(values) -> dict:
    out = {}
    for v in values or ():
        name, rest = _split_pair(v, "--static", "NAME=PATH:KIND")
        path, sep, kind = rest.rpartition(":")
        if not sep or kind not in ("categorical", "continuous"):
            raise click.BadParameter(
                f"{v!r}: expected NAME=PATH:KIND with KIND categorical or continuous",
                param_hint="--static",
            )
        out[name] = (path, kind)
    return out


def _write_fields_option():
    return typer.Option(
        None,
        "--write-fields",
        help="Comma-separated input fields to write for the reduced grid (default: all), e.g. "
        "soil_code to build only the grid and the mapping; the mapping CSVs are always written.",
    )


def _drop_leap_days_option():
    return typer.Option(
        False,
        "--drop-leap-days",
        help="Remove 29 February from the written climate files and give them a 365-day "
        "calendar (LPJmL cannot read leap days). The clusters are the same either way.",
    )


def _positive(help_text: str, *flags: str, default=None, required: bool = False):
    return typer.Option(... if required else default, *flags, min=1, help=help_text)


def _check_lmnn_mode_value(value: str) -> str:
    """Accept the three modes; explain a removed one instead of listing choices."""
    from .clustering.lmnn.train import REMOVED_MODES, removed_mode_message

    if value in REMOVED_MODES:
        raise click.BadParameter(removed_mode_message(value))
    if value not in _LMNN_MODES:
        raise click.BadParameter(f"{value!r} is not one of {', '.join(_LMNN_MODES)}.")
    return value


def _lmnn_mode_option(switch: str):
    return typer.Option(
        "lowrank",
        "--lmnn-mode",
        callback=lambda value: _check_lmnn_mode_value(value),
        help=f"Metric-learning variant, used with {switch}: lowrank (default; the low-rank "
        "per-cell metric form of the published results), diagonal (one weight per feature per "
        "cell, same trainer) or global.",
    )


def _rank_option():
    return _positive(
        "Rank of the learned metric, for --lmnn-mode lowrank (default 16, at most the number "
        "of features) or global (default: full rank, one per feature). Not accepted by "
        "diagonal.",
        "--rank",
    )


# --------------------------------------------------------------------------- #
# top-level commands
# --------------------------------------------------------------------------- #
@app.command()
def version():
    """Show package version."""
    from . import __version__

    typer.echo(__version__)


@app.command("create-clusters")
@_friendly_errors
def create_clusters_command(
    climate_input: str | None = typer.Argument(
        None,
        help="Or, instead of --climate: a directory in the LPJmL-FIT file layout "
        "(temperature.nc, precipitation.nc, short_wave_radiation.nc, long_wave_radiation.nc, "
        "soil_code.nc, soil_depth.nc).",
        show_default=False,
    ),
    climate: Annotated[list[str] | None, _climate_option()] = None,
    static: Annotated[list[str] | None, _static_option()] = None,
    land_mask: Annotated[str | None, _land_mask_option()] = None,
    grid: Annotated[str | None, _grid_option()] = None,
    n_clusters: int | None = _positive(
        "Number of clusters (K). Give this or --fraction.", "--n-clusters", "-k"
    ),
    fraction: float | None = typer.Option(
        None,
        "--fraction",
        min=0.0,
        max=1.0,
        help="Number of clusters as a share of the valid cells, e.g. 0.01 for 1 %.",
    ),
    locally_weighted: bool = typer.Option(
        False,
        "--locally-weighted/--euclidean",
        help="Learn an LMNN metric from supervision first (needs the [lmnn] extra).",
    ),
    supervision: str | None = typer.Option(
        None,
        "--supervision",
        help="What the learned metric reproduces: koppen_geiger, ecoregions, or comma-separated "
        "model-output traits (need --supervision-data). Default: sla,wooddens,height,biomass "
        "with --supervision-data, koppen_geiger without.",
    ),
    supervision_data: str | None = typer.Option(
        None,
        "--supervision-data",
        help="Trait NetCDF directory or per-cell CSV, for trait supervision.",
    ),
    ecoregions_shapefile: str | None = typer.Option(
        None, "--ecoregions-shapefile", help="Polygon .shp for --supervision ecoregions."
    ),
    ecoregion_id_column: str = typer.Option(
        "ECO_ID", "--ecoregion-id-column", help="Region id attribute of the shapefile."
    ),
    ecoregion_min_cells: int = typer.Option(
        10,
        "--ecoregion-min-cells",
        min=0,
        help="--supervision ecoregions only: merge ecoregions with fewer cells than this into "
        "the nearest larger one (0 = one class per ecoregion).",
    ),
    koppen_rules: str = typer.Option(
        "peel2007",
        "--koppen-rules",
        click_type=click.Choice(["peel2007", "climclusterpy-0.6"]),
        help="--supervision koppen_geiger only: Köppen-Geiger rule set: peel2007 (Peel et al. 2007, as in Beck et al. "
        "2018/2023; default) or climclusterpy-0.6 (the rules of 0.6 and earlier).",
    ),
    include_dominant_type: bool = typer.Option(
        True,
        "--dominant-type/--no-dominant-type",
        help="Also supervise on the categorical dominant_type trait when the input has it.",
    ),
    supervision_granularity: int | None = _positive(
        "Number of supervision classes (default: about one per 316 cells, clamped to 30-674).",
        "--supervision-granularity",
    ),
    supervision_linkage: str = typer.Option(
        "complete",
        "--supervision-linkage",
        click_type=click.Choice(_LINKAGES),
        help="Linkage for the supervision dendrogram that turns traits into classes "
        "(default complete, as in the published results).",
    ),
    lmnn_mode: str = _lmnn_mode_option("--locally-weighted"),
    lmnn_k: int | None = _positive(
        "Target neighbours per cell during metric learning (default 5; not for lowrank).",
        "--lmnn-k",
    ),
    rank: int | None = _rank_option(),
    cell_selection: str | None = typer.Option(
        None,
        "--cell-selection",
        click_type=click.Choice(_CELL_SELECTIONS),
        help="Which cell(s) of each cluster the model simulates (default auto: medoid with a "
        "learned metric, otherwise centroid).",
    ),
    representative: str | None = _deprecated_cell_selection_option(),
    placement: str = typer.Option(
        "native",
        "--placement",
        click_type=click.Choice(["native", "cluster_center"]),
        help="Where a medoid/centroid cell is written: at its own climate's latitude (native) "
        "or at the cluster's centre latitude (cluster_center, the layout before 0.3.0).",
    ),
    linkage_method: str = typer.Option(
        "complete",
        "--linkage",
        click_type=click.Choice(_LINKAGES),
        help="Linkage method for clustering the cells.",
    ),
    climate_variables: str | None = typer.Option(
        None,
        "--climate-variables",
        help="Comma-separated climate variables to summarise (default tas,pr,rsds,rlds,hurs; "
        "add spei for drought features, needs the [spei] extra).",
    ),
    output_dir: str = typer.Option(
        "./climcluster_output", "--output-dir", "-o", help="Where to write the outputs."
    ),
    n_repeat: int = _positive("Copies of the chosen cell per cluster.", "--n-repeat", default=1),
    npatch: int = _positive("Patch budget per cluster.", "--npatch", default=250),
    cells_per_cluster: int | None = _positive(
        "--cell-selection distributed only: member cells per cluster; each runs "
        "npatch/cells patches.",
        "--cells-per-cluster",
    ),
    seed: int | None = typer.Option(
        0,
        "--seed",
        help="Seed for the random/distributed cell draw and for LMNN training (default 0, so "
        "two identical runs give the same grid).",
    ),
    min_grid_spacing: float | None = typer.Option(
        None,
        "--min-grid-spacing",
        min=0.0,
        help="--placement cluster_center only: minimum reduced-grid latitude spacing (degrees, "
        "default 0.1).",
    ),
    n_jobs: int = typer.Option(
        -1, "--n-jobs", help="Workers for timeseries extraction (-1 = all)."
    ),
    write_fields: str | None = _write_fields_option(),
    correlation_threshold: float = typer.Option(
        0.9,
        "--correlation-threshold",
        min=0.0,
        max=1.0,
        help="Drop one of two features correlated above this (default 0.9).",
    ),
    pca_variance_threshold: float = typer.Option(
        0.95,
        "--pca-variance-threshold",
        min=0.0,
        max=1.0,
        help="Share of variance the PCA filter keeps (default 0.95).",
    ),
    pca_contrib_threshold: float = typer.Option(
        0.01,
        "--pca-contrib-threshold",
        min=0.0,
        max=1.0,
        help="Drop features contributing less than this to the kept components (default 0.01).",
    ),
    onehot_scaling: str = typer.Option(
        "zscore",
        "--onehot-scaling",
        click_type=click.Choice(["zscore", "none", "block"]),
        help="Scaling of the 0/1 columns of a categorical field (default zscore, as published).",
    ),
    aridity_index: str = typer.Option(
        "peel2007",
        "--aridity-index",
        click_type=click.Choice(["peel2007", "climclusterpy-0.6"]),
        help="Formula of kg_diag_aridity_index: peel2007 (default; threshold in mm as in the "
        "climate-zone rules) or climclusterpy-0.6 (the formula of 0.7.0 and earlier).",
    ),
    correlation_ignores_constant: bool = typer.Option(
        True,
        "--correlation-ignores-constant/--correlation-keeps-constant",
        help="Ignore constant features when choosing which correlated feature to drop "
        "(default); --correlation-keeps-constant reproduces 0.7.0 and earlier.",
    ),
    overwrite: bool = typer.Option(
        True,
        "--overwrite/--no-overwrite",
        help="Replace existing reduced-grid files (default), or reuse only identical ones.",
    ),
    preload_climate: bool = typer.Option(
        True,
        "--preload/--no-preload",
        help="Write double-precision input in single precision (default).",
    ),
    learned_metric: str | None = typer.Option(
        None,
        "--learned-metric",
        help="Folder of a metric saved by an earlier run (its learned_metric/): cluster under "
        "it instead of training one.",
    ),
    lmnn_kwargs: str | None = typer.Option(
        None,
        "--lmnn-kwargs",
        help='Further training options as JSON, e.g. \'{"batch_size": 512, "patience": 25}\'.',
    ),
    drop_leap_days: bool = _drop_leap_days_option(),
    config: str | None = _config_option(),
    dry_run: bool = _dry_run_option(
        "Check the climate input (files, variables, grid) and exit without clustering. "
        "Exit code 0 if it would run, 1 if not."
    ),
):
    """Build a model-ready cluster grid from climate input (mirrors create_clusters)."""
    variables = _split_list(climate_variables) or None
    _note_deprecated_representative(representative)
    inputs = _input_arguments(climate_input, climate, static, land_mask, grid)
    if (n_clusters is None) == (fraction is None):
        _fail("give exactly one of --n-clusters and --fraction.")
    from .api import _check_arguments_only, create_clusters

    arguments = dict(
        **inputs,
        n_clusters=n_clusters,
        fraction=fraction,
        locally_weighted=locally_weighted,
        supervision=_supervision_choice(supervision),
        supervision_data=supervision_data,
        ecoregions_shapefile=ecoregions_shapefile,
        ecoregion_id_column=ecoregion_id_column,
        ecoregion_min_cells=ecoregion_min_cells,
        koppen_rules=koppen_rules,
        include_dominant_type=include_dominant_type,
        supervision_granularity=supervision_granularity,
        supervision_linkage=supervision_linkage,
        lmnn_mode=lmnn_mode,
        lmnn_k=lmnn_k,
        rank=rank,
        cell_selection=cell_selection,
        representative=representative,
        placement=placement,
        linkage_method=linkage_method,
        climate_variables=variables,
        output_dir=output_dir,
        n_repeat=n_repeat,
        npatch=npatch,
        cells_per_cluster=cells_per_cluster,
        seed=seed,
        min_grid_spacing=min_grid_spacing,
        n_jobs=n_jobs,
        write_fields=_split_list(write_fields) or None,
        correlation_threshold=correlation_threshold,
        pca_variance_threshold=pca_variance_threshold,
        pca_contrib_threshold=pca_contrib_threshold,
        onehot_scaling=onehot_scaling,
        aridity_index=aridity_index,
        correlation_ignores_constant=correlation_ignores_constant,
        overwrite=overwrite,
        preload_climate=preload_climate,
        learned_metric=learned_metric,
        lmnn_kwargs=_json_option(lmnn_kwargs, "--lmnn-kwargs"),
        drop_leap_days=drop_leap_days,
    )
    if dry_run:
        from .api import check_inputs

        _check_arguments_only(create_clusters, **arguments)
        report = check_inputs(**inputs, n_clusters=n_clusters, climate_variables=variables)
        typer.echo(str(report))
        raise typer.Exit(code=0 if report.ok else 1)
    result = create_clusters(**arguments)
    _echo_result(result, "clusters")


def _echo_result(result, unit: str) -> None:
    typer.echo(
        f"Wrote {len(result.cluster_files)} NetCDF(s) for {result.n_clusters} {unit} "
        f"({result.mode}, cells chosen by: {result.cell_selection}) to {result.output_dir}"
    )
    typer.echo(f"  labels:      {result.labels_csv}")
    if result.distributed_mapping_csv:
        typer.echo(f"  cell map:    {result.distributed_mapping_csv}")
    else:
        typer.echo(f"  id mapping:  {result.id_mapping_csv}")
        typer.echo(f"  compact map: {result.compact_map_csv}")
    typer.echo(
        f"  run the model with {result.patches_per_cell} patch(es) per cell "
        f"({result.cells_per_cluster} cell(s) per cluster)"
    )


@app.command("create-regions")
@_friendly_errors
def create_regions_command(
    climate_input: str | None = typer.Argument(
        None,
        help="Or, instead of --climate: a directory in the LPJmL-FIT file layout (see "
        "create-clusters). With --climate, give only PARTITION.",
        show_default=False,
    ),
    partition: str | None = typer.Argument(
        None,
        help="The map: koppen_geiger, ecoregions (needs --ecoregions-shapefile), or a labels "
        "CSV with a cell_id column and a label column (cluster_label, or pick one with "
        "--column / --fraction).",
    ),
    climate: Annotated[list[str] | None, _climate_option()] = None,
    static: Annotated[list[str] | None, _static_option()] = None,
    land_mask: Annotated[str | None, _land_mask_option()] = None,
    grid: Annotated[str | None, _grid_option()] = None,
    column: str | None = typer.Option(
        None, "--column", help="Labels CSV only: the label column, e.g. cluster_k674."
    ),
    fraction: float | None = typer.Option(
        None,
        "--fraction",
        min=0.0,
        max=1.0,
        help="Labels CSV only: use the cluster_k<N> column nearest this share of the valid "
        "cells, e.g. 0.01 for 1 %.",
    ),
    ecoregions_shapefile: str | None = typer.Option(
        None, "--ecoregions-shapefile", help="Polygon .shp for partition ecoregions."
    ),
    ecoregion_id_column: str = typer.Option(
        "ECO_ID", "--ecoregion-id-column", help="Region id attribute of the shapefile."
    ),
    ecoregion_min_cells: int = typer.Option(
        0,
        "--ecoregion-min-cells",
        min=0,
        help="partition ecoregions only: merge ecoregions with fewer cells than this into the "
        "nearest larger one (default 0: the map as it is).",
    ),
    cold_threshold: float = typer.Option(
        0.0,
        "--cold-threshold",
        help="partition koppen_geiger only: coldest-month mean (degC) between temperate and "
        "continental climates (0, or -3 for the other convention).",
    ),
    koppen_rules: str = typer.Option(
        "peel2007",
        "--koppen-rules",
        click_type=click.Choice(["peel2007", "climclusterpy-0.6"]),
        help="partition koppen_geiger only: Köppen-Geiger rule set: peel2007 (Peel et al. 2007, as in Beck et al. "
        "2018/2023; default) or climclusterpy-0.6 (the rules of 0.6 and earlier).",
    ),
    cell_selection: str | None = typer.Option(
        None,
        "--cell-selection",
        click_type=click.Choice(["centroid", "medoid", "random", "distributed"]),
        help="Which cell(s) of each region the model simulates (default centroid). random and "
        "distributed build no features.",
    ),
    representative: str | None = _deprecated_cell_selection_option(),
    placement: str = typer.Option(
        "native",
        "--placement",
        click_type=click.Choice(["native", "cluster_center"]),
        help="Where a medoid/centroid cell is written (see create-clusters).",
    ),
    climate_variables: str | None = typer.Option(
        None,
        "--climate-variables",
        help="Comma-separated climate variables to summarise when features are built.",
    ),
    output_dir: str = typer.Option(
        "./climregion_output", "--output-dir", "-o", help="Where to write the outputs."
    ),
    n_repeat: int = _positive("Copies of the chosen cell per region.", "--n-repeat", default=1),
    npatch: int = _positive("Patch budget per region.", "--npatch", default=250),
    cells_per_cluster: int | None = _positive(
        "--cell-selection distributed only: member cells per region; each runs "
        "npatch/cells patches.",
        "--cells-per-cluster",
    ),
    seed: int | None = typer.Option(
        0, "--seed", help="Seed for the random/distributed cell draw (default 0)."
    ),
    min_grid_spacing: float | None = typer.Option(
        None,
        "--min-grid-spacing",
        min=0.0,
        help="--placement cluster_center only: minimum reduced-grid latitude spacing (degrees).",
    ),
    n_jobs: int = typer.Option(-1, "--n-jobs", help="Workers for reading the cells (-1 = all)."),
    preload_climate: bool = typer.Option(
        True,
        "--preload/--no-preload",
        help="Load the climate into memory before extraction (a distributed grid reads only "
        "the drawn cells from the files where it can, whatever this says).",
    ),
    write_fields: str | None = _write_fields_option(),
    correlation_threshold: float = typer.Option(
        0.9,
        "--correlation-threshold",
        min=0.0,
        max=1.0,
        help="Drop one of two features correlated above this (default 0.9).",
    ),
    pca_variance_threshold: float = typer.Option(
        0.95,
        "--pca-variance-threshold",
        min=0.0,
        max=1.0,
        help="Share of variance the PCA filter keeps (default 0.95).",
    ),
    pca_contrib_threshold: float = typer.Option(
        0.01,
        "--pca-contrib-threshold",
        min=0.0,
        max=1.0,
        help="Drop features contributing less than this to the kept components (default 0.01).",
    ),
    onehot_scaling: str = typer.Option(
        "zscore",
        "--onehot-scaling",
        click_type=click.Choice(["zscore", "none", "block"]),
        help="Scaling of the 0/1 columns of a categorical field (default zscore, as published).",
    ),
    aridity_index: str = typer.Option(
        "peel2007",
        "--aridity-index",
        click_type=click.Choice(["peel2007", "climclusterpy-0.6"]),
        help="Formula of kg_diag_aridity_index: peel2007 (default; threshold in mm as in the "
        "climate-zone rules) or climclusterpy-0.6 (the formula of 0.7.0 and earlier).",
    ),
    correlation_ignores_constant: bool = typer.Option(
        True,
        "--correlation-ignores-constant/--correlation-keeps-constant",
        help="Ignore constant features when choosing which correlated feature to drop "
        "(default); --correlation-keeps-constant reproduces 0.7.0 and earlier.",
    ),
    overwrite: bool = typer.Option(
        True,
        "--overwrite/--no-overwrite",
        help="Replace existing reduced-grid files (default), or reuse only identical ones.",
    ),
    drop_leap_days: bool = _drop_leap_days_option(),
    config: str | None = _config_option(),
    dry_run: bool = _dry_run_option(
        "Check the climate input and the partition file, then exit without work. "
        "Exit code 0 if it would run, 1 if not."
    ),
):
    """Build a reduced grid from a map you already have (mirrors create_regions)."""
    variables = _split_list(climate_variables) or None
    _note_deprecated_representative(representative)
    if climate and partition is None:
        # With --climate the input needs no positional argument, so the one given is the map.
        climate_input, partition = None, climate_input
    if partition is None:
        _fail("give the map to build the regions from (PARTITION).")
    inputs = _input_arguments(climate_input, climate, static, land_mask, grid)
    from .api import _check_arguments_only, create_regions

    arguments = dict(
        **inputs,
        partition=partition,
        column=column,
        fraction=fraction,
        ecoregions_shapefile=ecoregions_shapefile,
        ecoregion_id_column=ecoregion_id_column,
        ecoregion_min_cells=ecoregion_min_cells,
        cold_threshold=cold_threshold,
        koppen_rules=koppen_rules,
        cell_selection=cell_selection,
        representative=representative,
        placement=placement,
        climate_variables=variables,
        output_dir=output_dir,
        n_repeat=n_repeat,
        npatch=npatch,
        cells_per_cluster=cells_per_cluster,
        seed=seed,
        min_grid_spacing=min_grid_spacing,
        n_jobs=n_jobs,
        preload_climate=preload_climate,
        write_fields=_split_list(write_fields) or None,
        correlation_threshold=correlation_threshold,
        pca_variance_threshold=pca_variance_threshold,
        pca_contrib_threshold=pca_contrib_threshold,
        onehot_scaling=onehot_scaling,
        aridity_index=aridity_index,
        correlation_ignores_constant=correlation_ignores_constant,
        overwrite=overwrite,
        drop_leap_days=drop_leap_days,
    )
    if dry_run:
        from .api import check_inputs

        _check_arguments_only(create_regions, **arguments)
        report = check_inputs(**inputs, climate_variables=variables)
        typer.echo(str(report))
        named = partition not in {"koppen_geiger", "ecoregions"}
        if named and not os.path.exists(partition):
            typer.echo(f"dry-run: create-regions: partition file not found: {partition}")
            raise typer.Exit(code=1)
        raise typer.Exit(code=0 if report.ok else 1)

    result = create_regions(**arguments)
    _echo_result(result, "regions")
    typer.echo(f"  partition:   {result.diagnostics.get('partition_source')}")


@app.command("reconstruct-grid")
@_friendly_errors
def reconstruct_grid_command(
    model_output: str = typer.Argument(
        ..., help="Model-output NetCDF (or directory of them) from the reduced grid."
    ),
    clusters_dir: str = typer.Option(
        ...,
        "--clusters-dir",
        help="The --output-dir of create-clusters (holds the mapping CSVs and labels).",
    ),
    n_clusters: int | None = _positive(
        "K. Required with --input-config; otherwise checked against the clusters directory.",
        "--n-clusters",
        "-k",
    ),
    input_config: str | None = typer.Option(
        None,
        "--input-config",
        help="Older route: JSON of the original-grid input paths, used instead of what "
        "create-clusters recorded in --clusters-dir.",
    ),
    output_dir: str | None = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Where to write (default: reconstructed/ beside the input).",
    ),
    kind: str | None = typer.Option(
        None,
        "--kind",
        click_type=click.Choice(["output", "distributed"]),
        help="Reconstruction path (default: distributed if the grid was built with "
        "--cell-selection distributed, else output).",
    ),
    aggregate: str = typer.Option(
        "mean",
        "--aggregate",
        click_type=click.Choice(["mean", "median"]),
        help="distributed only: how a cluster's cells are combined.",
    ),
    config: str | None = _config_option(),
    dry_run: bool = _dry_run_option(),
):
    """Project reduced-grid model output back onto the original grid.

    Mirrors reconstruct_original_grid. Everything needed is read from the
    create-clusters output directory given as --clusters-dir.
    """
    if input_config is None:
        if dry_run:
            _dry_run_paths(
                "reconstruct-grid", {"model output": model_output, "clusters dir": clusters_dir}
            )
        from .api import load_clusters, reconstruct_original_grid

        clusters = load_clusters(clusters_dir)
        if n_clusters is not None and clusters.n_clusters != n_clusters:
            _fail(
                f"{clusters_dir} holds a grid of {clusters.n_clusters} clusters, not -k {n_clusters}."
            )
        result = reconstruct_original_grid(
            model_output, clusters=clusters, output_dir=output_dir, kind=kind, aggregate=aggregate
        )
    else:
        result = _reconstruct_grid_from_input_config(
            model_output,
            clusters_dir,
            n_clusters,
            input_config,
            output_dir,
            kind,
            aggregate,
            dry_run,
        )
    for source, written in result.files.items():
        typer.echo(f"{os.path.basename(source)} -> {written}")


def _reconstruct_grid_from_input_config(
    model_output, clusters_dir, n_clusters, input_config, output_dir, kind, aggregate, dry_run
):
    """The older reconstruct-grid route: original grid rebuilt from a JSON of input paths."""
    if n_clusters is None:
        _fail("--input-config needs -k/--n-clusters to find the mapping CSVs.")
    id_mapping_csv = os.path.join(clusters_dir, f"cluster_id_mapping_{n_clusters}.csv")
    compact_map_csv = os.path.join(clusters_dir, f"cluster_compact_map_{n_clusters}.csv")
    dist_map = os.path.join(clusters_dir, f"cluster_distributed_mapping_{n_clusters}.csv")
    labels_csv = os.path.join(
        clusters_dir, f"cluster_labels_with_coords_nr_of_clusters_{n_clusters}.csv"
    )
    if kind is None:
        kind = "distributed" if os.path.exists(dist_map) else "output"
    needed = [dist_map, labels_csv] if kind == "distributed" else [id_mapping_csv]
    if dry_run:
        files = {"model output": model_output, "input config": input_config}
        files.update({os.path.basename(p): p for p in needed})
        _dry_run_paths("reconstruct-grid", files)
    for path in needed:
        if not os.path.exists(path):
            _fail(f"No {os.path.basename(path)} in {clusters_dir}. Check --clusters-dir and -k.")

    from .api import reconstruct_original_grid

    return reconstruct_original_grid(
        model_output,
        registry=_registry_from_input_config(input_config),
        id_mapping_csv=id_mapping_csv if os.path.exists(id_mapping_csv) else None,
        compact_map_csv=compact_map_csv if os.path.exists(compact_map_csv) else None,
        output_dir=output_dir,
        kind=kind,
        distributed_mapping_csv=dist_map if kind == "distributed" else None,
        labels_csv=labels_csv if os.path.exists(labels_csv) else None,
        aggregate=aggregate,
    )


# --------------------------------------------------------------------------- #
# command groups (building blocks)
# --------------------------------------------------------------------------- #
cluster_app = typer.Typer(help="Clustering primitives (mirrors cluster_matrix).")
supervision_app = typer.Typer(help="Supervision-label generation (mirrors compute_supervision).")

app.add_typer(cluster_app, name="cluster")
app.add_typer(supervision_app, name="supervision")


# --------------------------------------------------------------------------- #
# cluster
# --------------------------------------------------------------------------- #
@cluster_app.command("hierarchical")
@_friendly_errors
def cluster_hierarchical(
    features_csv: str = typer.Option(
        ..., "--features-csv", help="CSV feature matrix (metadata columns auto-detected)."
    ),
    n_clusters: int = _positive("Number of clusters.", "--n-clusters", "-k", required=True),
    locally_weighted: bool = typer.Option(
        False,
        "--locally-weighted/--euclidean",
        help="Learn an LMNN metric from --supervision-csv first (needs the [lmnn] extra).",
    ),
    metric: str = typer.Option(
        "euclidean",
        "--metric",
        help="Distance of Euclidean-mode clustering (a scipy.spatial.distance name).",
    ),
    feature_columns: str | None = typer.Option(
        None, "--feature-columns", help="Comma-separated feature columns (default: all numeric)."
    ),
    learned_metric: str | None = typer.Option(
        None, "--learned-metric", help="Folder of a saved learned metric to cluster under."
    ),
    lmnn_kwargs: str | None = typer.Option(
        None, "--lmnn-kwargs", help="Further training options as a JSON object."
    ),
    supervision_csv: str | None = typer.Option(
        None,
        "--supervision-csv",
        help="Labels CSV (cluster_label column) for --locally-weighted.",
    ),
    lmnn_mode: str = _lmnn_mode_option("--locally-weighted"),
    rank: int | None = _rank_option(),
    seed: int | None = typer.Option(0, "--seed", help="Seed for LMNN training (default 0)."),
    linkage_method: str = typer.Option(
        "complete", "--linkage", click_type=click.Choice(_LINKAGES), help="Linkage method."
    ),
    standardize: bool = typer.Option(False, "--standardize", help="Z-score features first."),
    output: str | None = typer.Option(
        None, "--output", help="Output labels CSV (default: <features>_clusters_<K>.csv)."
    ),
    config: str | None = _config_option(),
    dry_run: bool = _dry_run_option(),
):
    """Run hierarchical clustering on a feature-matrix CSV (mirrors cluster_matrix)."""
    if locally_weighted and not supervision_csv:
        _fail("--locally-weighted requires --supervision-csv.")
    if supervision_csv and not locally_weighted:
        _fail("--supervision-csv has no effect without --locally-weighted.")
    if dry_run:
        _dry_run_paths(
            "cluster hierarchical",
            {"features CSV": features_csv, "supervision CSV": supervision_csv},
        )

    import pandas as pd

    from .api import cluster_matrix

    features = pd.read_csv(features_csv)
    supervision = None
    if locally_weighted:
        table = pd.read_csv(supervision_csv)
        if "cluster_label" not in table.columns:
            _fail(
                f"{supervision_csv} has no 'cluster_label' column (it has {list(table.columns)})."
            )
        supervision = table["cluster_label"].to_numpy()

    result = cluster_matrix(
        features,
        n_clusters=n_clusters,
        locally_weighted=None if learned_metric else locally_weighted,
        supervision=supervision,
        linkage_method=linkage_method,
        metric=metric,
        standardize=standardize,
        feature_columns=_split_list(feature_columns) or None,
        lmnn_mode=lmnn_mode,
        rank=rank,
        seed=seed,
        lmnn_kwargs=_json_option(lmnn_kwargs, "--lmnn-kwargs"),
        learned_metric=learned_metric,
    )
    out = output or (os.path.splitext(features_csv)[0] + f"_clusters_{n_clusters}.csv")
    result.to_frame().to_csv(out, index=False)
    typer.echo(f"Wrote {result.n_clusters} clusters ({result.mode}) to {out}")


# --------------------------------------------------------------------------- #
# supervision
# --------------------------------------------------------------------------- #
@supervision_app.command("koppen-geiger")
@_friendly_errors
def supervision_koppen_geiger(
    features_csv: str = typer.Option(
        ..., "--features-csv", help="Monthly-climatology feature CSV."
    ),
    cold_threshold: float = typer.Option(
        0.0, "--cold-threshold", help="C/D boundary in degrees C (0.0 or -3.0)."
    ),
    koppen_rules: str = typer.Option(
        "peel2007",
        "--koppen-rules",
        click_type=click.Choice(["peel2007", "climclusterpy-0.6"]),
        help="Köppen-Geiger rule set: peel2007 (Peel et al. 2007, as in Beck et al. "
        "2018/2023; default) or climclusterpy-0.6 (the rules of 0.6 and earlier).",
    ),
    output_dir: str | None = typer.Option(
        None, "--output-dir", help="Where to write the labels CSV."
    ),
    config: str | None = _config_option(),
    dry_run: bool = _dry_run_option(),
):
    """Compute Köppen-Geiger supervision labels from climate features."""
    if dry_run:
        _dry_run_paths("supervision koppen-geiger", {"features CSV": features_csv})
    import pandas as pd

    from .api import compute_supervision

    res = compute_supervision(
        "koppen_geiger",
        features=pd.read_csv(features_csv),
        cold_threshold=cold_threshold,
        koppen_rules=koppen_rules,
        output_dir=output_dir,
    )
    typer.echo(f"Köppen-Geiger: {res.n_classes} classes -> {res.labels_csv}")


@supervision_app.command("output")
@_friendly_errors
def supervision_output(
    features_csv: str = typer.Option(..., "--features-csv", help="Model-output trait feature CSV."),
    n_clusters: int | None = _positive(
        "Number of classes to cut the trait dendrogram into (required).",
        "--supervision-granularity",
    ),
    continuous_cols: str = typer.Option(
        ..., "--continuous-cols", help="Comma-separated trait columns."
    ),
    categorical_col: str | None = typer.Option(
        None, "--categorical-col", help="Optional categorical column."
    ),
    linkage_method: str | None = typer.Option(
        None,
        "--supervision-linkage",
        click_type=click.Choice(_LINKAGES),
        help="Linkage method of the trait dendrogram (default complete).",
    ),
    output_dir: str | None = typer.Option(
        None, "--output-dir", help="Where to write the labels CSV."
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite/--no-overwrite",
        help="Compute afresh even when a matching saved result exists in --output-dir.",
    ),
    old_n_clusters: int | None = typer.Option(None, "--n-clusters", "-k", min=1, hidden=True),
    old_linkage: str | None = typer.Option(
        None, "--linkage", click_type=click.Choice(_LINKAGES), hidden=True
    ),
    config: str | None = _config_option(),
    dry_run: bool = _dry_run_option(),
):
    """Compute model-output supervision labels from trait features.

    -k/--n-clusters and --linkage are the deprecated former names of
    --supervision-granularity and --supervision-linkage (the names create-clusters uses).
    """
    n_clusters = _renamed_option(
        n_clusters, old_n_clusters, "--supervision-granularity", "--n-clusters"
    )
    linkage_method = _renamed_option(
        linkage_method, old_linkage, "--supervision-linkage", "--linkage"
    )
    if n_clusters is None:
        _fail("Missing option '--supervision-granularity'.")
    linkage_method = "complete" if linkage_method is None else linkage_method
    if dry_run:
        _dry_run_paths("supervision output", {"features CSV": features_csv})
    import pandas as pd

    from .api import compute_supervision

    df = pd.read_csv(features_csv)
    for col in ("cell_id", "latitude", "longitude"):
        if col not in df.columns:
            _fail(f"features CSV missing required column '{col}'.")
    res = compute_supervision(
        "output",
        features=df,
        cell_ids=df["cell_id"].to_numpy(),
        latitudes=df["latitude"].to_numpy(),
        longitudes=df["longitude"].to_numpy(),
        continuous_cols=_split_list(continuous_cols),
        categorical_col=categorical_col,
        supervision_granularity=n_clusters,
        supervision_linkage=linkage_method,
        output_dir=output_dir,
        overwrite=overwrite,
    )
    typer.echo(f"Output supervision: {res.n_classes} classes -> {res.labels_csv}")


@supervision_app.command("ecoregions")
@_friendly_errors
def supervision_ecoregions(
    input_config: str = typer.Option(
        ..., "--input-config", help="JSON of the original-grid input paths."
    ),
    shapefile: str | None = typer.Option(
        None, "--ecoregions-shapefile", help="Path to the Ecoregions2017 .shp (required)."
    ),
    id_column: str | None = typer.Option(
        None,
        "--ecoregion-id-column",
        help="Ecoregion id column in the shapefile (default ECO_ID).",
    ),
    min_cells: int | None = typer.Option(
        None,
        "--ecoregion-min-cells",
        min=0,
        help="Merge ecoregions with fewer cells than this into the nearest larger one "
        "(default 10; 0 = one class per ecoregion).",
    ),
    output_dir: str | None = typer.Option(
        None, "--output-dir", help="Where to write the labels CSV."
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite/--no-overwrite",
        help="Compute afresh even when a matching saved result exists in --output-dir.",
    ),
    old_shapefile: str | None = typer.Option(None, "--shapefile", hidden=True),
    old_id_column: str | None = typer.Option(None, "--id-column", hidden=True),
    old_min_cells: int | None = typer.Option(None, "--min-cells", min=0, hidden=True),
    config: str | None = _config_option(),
    dry_run: bool = _dry_run_option(),
):
    """Compute ecoregion supervision labels (needs the [ecoregions] extra).

    --shapefile, --id-column and --min-cells are the deprecated former names of
    --ecoregions-shapefile, --ecoregion-id-column and --ecoregion-min-cells (the names the
    other commands use).
    """
    shapefile = _renamed_option(shapefile, old_shapefile, "--ecoregions-shapefile", "--shapefile")
    id_column = _renamed_option(id_column, old_id_column, "--ecoregion-id-column", "--id-column")
    min_cells = _renamed_option(min_cells, old_min_cells, "--ecoregion-min-cells", "--min-cells")
    if shapefile is None:
        _fail("Missing option '--ecoregions-shapefile'.")
    id_column = "ECO_ID" if id_column is None else id_column
    min_cells = 10 if min_cells is None else min_cells
    if dry_run:
        _dry_run_paths(
            "supervision ecoregions", {"input config": input_config, "shapefile": shapefile}
        )
    from .api import compute_supervision

    registry = _registry_from_input_config(input_config)
    res = compute_supervision(
        "ecoregions",
        registry=registry,
        ecoregions_shapefile=shapefile,
        ecoregion_id_column=id_column,
        ecoregion_min_cells=min_cells,
        output_dir=output_dir,
        overwrite=overwrite,
    )
    typer.echo(f"Ecoregions: {res.n_classes} classes -> {res.labels_csv}")


def main() -> None:
    """Console entrypoint for the climclusterpy CLI."""
    app()


# Keep this last: every command above must be registered before the app runs.
if __name__ == "__main__":
    main()
