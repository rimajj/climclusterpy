"""Argument checks that run before any data is read."""

from __future__ import annotations

import warnings

import numpy as np

from ._common import (
    _DEFAULT_MIN_GRID_SPACING,
    _LINKAGE_METHODS,
    _PLACEMENTS,
    _SAMPLED_CELL_CHOICES,
    logger,
)


def _resolve_cell_selection(cell_selection, representative, default: str, function: str) -> str:
    """Return the cell-selection choice, accepting the deprecated ``representative=`` spelling."""
    if representative is None:
        return default if cell_selection is None else cell_selection
    if cell_selection is not None:
        raise TypeError(
            f"{function}() got both cell_selection= and its deprecated former name "
            "representative=; pass cell_selection= only."
        )
    warnings.warn(
        f"{function}(representative=...) is deprecated and will be removed in a later release; "
        "use cell_selection=... (same values).",
        DeprecationWarning,
        stacklevel=3,
    )
    return representative


def _require_linkage(name: str, value) -> None:
    if value not in _LINKAGE_METHODS:
        raise ValueError(
            f"{name}={value!r} is not a linkage method; use one of {_LINKAGE_METHODS}."
        )


def _require_n_jobs(n_jobs) -> None:
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)) or n_jobs == 0:
        raise ValueError(
            f"n_jobs must be a whole number other than 0 (-1 = all available cores); got {n_jobs!r}."
        )


def _require_seed(seed) -> None:
    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError(f"seed must be None or a whole number from 0 to 2**32 - 1; got {seed!r}.")


def _require_installed(module: str, needed_for: str, extra: str) -> None:
    import importlib.util

    if importlib.util.find_spec(module) is None:
        raise ImportError(
            f"{needed_for} needs {module}, which is not installed: pip install climclusterpy "
            f"(full package) or pip install 'climclusterpy-base[{extra}]'."
        )


def _same_value(value, default) -> bool:
    if value is default:
        return True
    try:
        return bool(value == default)
    except (TypeError, ValueError):
        return False


def _refuse_without_effect(function: str, why: str, args: dict) -> None:
    """Raise for arguments set to something other than their default that ``why`` ignores.

    ``args`` maps a name to ``(value, default)``. A default is never refused: it may belong
    to another mode and says nothing (review decision D6).
    """
    given = [name for name, (value, default) in args.items() if not _same_value(value, default)]
    if given:
        verb = "has" if len(given) == 1 else "have"
        raise ValueError(
            f"{function}(): {', '.join(given)} {verb} no effect {why}. Drop "
            f"{'it' if len(given) == 1 else 'them'}."
        )


def _require_feature_options(onehot_scaling, aridity_index, correlation_ignores_constant) -> None:
    """Refuse unknown feature options before any data is read."""
    from ..features.assemble import ONEHOT_SCALINGS
    from ..features.diagnostics import ARIDITY_INDEX_VERSIONS

    if onehot_scaling not in ONEHOT_SCALINGS:
        raise ValueError(
            f"onehot_scaling={onehot_scaling!r}; use one of {ONEHOT_SCALINGS} (default 'zscore')."
        )
    if aridity_index not in ARIDITY_INDEX_VERSIONS:
        raise ValueError(
            f"aridity_index={aridity_index!r}; use one of {ARIDITY_INDEX_VERSIONS} "
            "(default 'peel2007')."
        )
    if not isinstance(correlation_ignores_constant, (bool, np.bool_)):
        raise TypeError(
            "correlation_ignores_constant must be True or False; got "
            f"{correlation_ignores_constant!r}."
        )


def _require_koppen_rules(koppen_rules) -> str:
    """Refuse an unknown Köppen–Geiger rule set before any data is read."""
    from ..supervision.koppen_geiger import _require_rules

    return _require_rules(koppen_rules)


def _check_lmnn_mode(lmnn_mode: str, rank) -> None:
    """Refuse an unknown or removed ``lmnn_mode``, or a rank for the diagonal form, up front."""
    from ..clustering.lmnn.train import REMOVED_MODES, removed_mode_message

    if lmnn_mode in REMOVED_MODES:
        raise ValueError(removed_mode_message(lmnn_mode))
    if lmnn_mode not in ("lowrank", "diagonal", "global"):
        raise ValueError(f"lmnn_mode must be 'lowrank', 'diagonal' or 'global'; got {lmnn_mode!r}.")
    if lmnn_mode == "diagonal" and rank is not None:
        raise ValueError(
            "rank applies to lmnn_mode='lowrank' and 'global' only; 'diagonal' learns one weight "
            "per feature, which has no rank."
        )


def _resolve_placement(placement, cell_selection: str, min_grid_spacing, function: str):
    """Check ``placement`` and return the lattice spacing it uses (``None`` for native)."""
    if placement not in _PLACEMENTS:
        raise ValueError(f"placement must be 'native' or 'cluster_center'; got {placement!r}.")
    if min_grid_spacing is not None and not min_grid_spacing > 0:
        raise ValueError(
            f"min_grid_spacing must be a positive number of degrees; got {min_grid_spacing!r}."
        )
    if placement == "cluster_center":
        if cell_selection in _SAMPLED_CELL_CHOICES:
            raise ValueError(
                "placement='cluster_center' applies to the medoid and centroid cell choices "
                f"only; cell_selection={cell_selection!r} always writes each drawn cell at its "
                "own position."
            )
        return _DEFAULT_MIN_GRID_SPACING if min_grid_spacing is None else min_grid_spacing
    if min_grid_spacing is not None:
        raise ValueError(
            f"{function}(): min_grid_spacing has no effect with placement='native', which puts "
            "every cell on the source grid's own latitude rows; it only sets the lattice of "
            "placement='cluster_center'. Drop it (until 0.6 this was a warning)."
        )
    return None


def _require_n_clusters(n_clusters, n_cells: int | None = None, name: str = "n_clusters") -> int:
    """``n_clusters`` as an int, refusing anything that cannot be a number of clusters.

    A float, a string or a bool is a caller's mistake that scipy would otherwise round,
    truncate or compare into a different number of clusters than the one recorded.
    """
    import numbers

    if isinstance(n_clusters, bool) or not isinstance(n_clusters, numbers.Integral):
        raise TypeError(
            f"{name} must be a whole number; got {n_clusters!r} ({type(n_clusters).__name__})."
        )
    k = int(n_clusters)
    if k < 1:
        raise ValueError(f"{name} must be at least 1; got {k}.")
    if n_cells is not None and k > n_cells:
        raise ValueError(
            f"{name} ({k}) exceeds the number of valid grid cells to cluster ({n_cells}). The reduced grid "
            "cannot have more cells than the original."
        )
    return k


def _produced_clusters(labels, n_clusters: int) -> int:
    """The number of clusters the cut produced; warns when it is not the number asked for.

    Cutting a tree gives fewer clusters than requested when several merges happen at the
    same height, which is normal when cells have identical features (a coarse forcing
    repeated onto a finer grid, for example). Every file is then named after, and every
    result reports, the number that exists.
    """
    produced = len(np.unique(labels))
    if produced != int(n_clusters):
        warnings.warn(
            f"{n_clusters} clusters were asked for, but the cells form only {produced}: "
            "several cells have identical features, so they cannot be told apart. The result "
            f"and all file names use {produced}.",
            UserWarning,
            stacklevel=3,
        )
    return produced


def _clusters_for_fraction(fraction: float, n_cells: int) -> int:
    """The number of clusters that is ``fraction`` of ``n_cells``, and say which it is."""
    k = max(1, round(fraction * n_cells))
    logger.debug(
        "fraction=%g of %d valid cells: n_clusters=%d (%.3f %% of the cells)",
        fraction,
        n_cells,
        k,
        100.0 * k / n_cells,
    )
    return k


def _require_fraction(name: str, value, *, allow_zero: bool = False) -> None:
    import numbers

    number = isinstance(value, numbers.Real) and not isinstance(value, bool)
    lo_ok = number and (value >= 0 if allow_zero else value > 0)
    if not (lo_ok and value <= 1):
        bound = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be a fraction in {bound}; got {value!r}.")


def _check_lmnn_kwargs(lmnn_kwargs: dict | None, named: dict) -> dict:
    """Reject ``lmnn_kwargs`` keys that collide with a first-class parameter.

    Passing e.g. ``lmnn_kwargs={"rank": 8}`` alongside the named ``rank`` would
    otherwise end in a bare ``TypeError: got multiple values`` from the forwarding
    call. Name the collision and say which argument to use instead.
    """
    lmnn_kwargs = dict(lmnn_kwargs or {})
    collisions = sorted(set(lmnn_kwargs) & set(named))
    if collisions:
        raise TypeError(
            "lmnn_kwargs must not repeat a first-class parameter: "
            f"{', '.join(collisions)}. Pass "
            f"{', '.join(f'{c}=...' for c in collisions)} directly instead — as a "
            "named argument it is validated against the mode you chose, which is "
            "how a rank given to a mode without one is caught rather than silently ignored."
        )
    return lmnn_kwargs
