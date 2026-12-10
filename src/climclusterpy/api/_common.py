"""Shared constants, the logger and the thread-limiting decorator of the public API."""

from __future__ import annotations

import functools
import logging

from .. import _settings

logger = logging.getLogger("climclusterpy.api")


# Columns that are cell metadata, never clustering features.
_METADATA_COLUMNS = frozenset(
    {"cell_id", "latitude", "longitude", "lat", "lon", "ecoregion_id", "cluster_label"}
)


# Climate variables summarized by default. "spei" is deliberately NOT included:
# its Priestley-Taylor PET needs the [spei] extra (pyet), and the light core
# must be able to run the whole pipeline. Add it explicitly to opt in.
_DEFAULT_CLIMATE_VARIABLES = ("tas", "pr", "rsds", "rlds", "hurs")


# Supervision-class-count rule: roughly one class per this many cells, clamped to a
# sane range. 316 cells/class puts the global 67,420-cell grid at 213 classes — the
# granularity the paper's Köppen-Geiger baseline uses, and the value the
# metric-learning study found best all-round.
_CELLS_PER_SUPERVISION_CLASS = 316


_MIN_SUPERVISION_CLASSES = 30


_MAX_SUPERVISION_CLASSES = 674


def _limits_threads(function):
    """Run ``function`` with the thread pools held to its ``n_jobs`` (see ``limit_threads``)."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        from .._mpi import require_single_process

        require_single_process(function.__name__)
        with _settings.limit_threads(kwargs.get("n_jobs", -1)):
            return function(*args, **kwargs)

    return wrapper


#: ``cell_selection`` values that draw cells instead of computing them.
_SAMPLED_CELL_CHOICES = ("random", "distributed")


#: Where a medoid/centroid cell is written. "native" puts it at the coordinates of the cell
#: whose climate it carries; "cluster_center" is the pre-0.3.0 lattice at the cluster's centre
#: latitude, which across 26 real cluster sets moved 17-100 % of clusters off their own
#: climate's latitude, by up to 107 degrees.
_PLACEMENTS = ("native", "cluster_center")


_DEFAULT_MIN_GRID_SPACING = 0.1


#: Supervision that needs no model output; any other ``supervision`` value names traits.
_REGION_SUPERVISION = ("koppen_geiger", "ecoregions")


_DEFAULT_SUPERVISION_TRAITS = ("sla", "wooddens", "height", "biomass")


#: The linkage criteria of :func:`scipy.cluster.hierarchy.linkage`.
_LINKAGE_METHODS = ("single", "complete", "average", "weighted", "centroid", "median", "ward")


#: The climate variables ``climate_variables=`` may name.
_KNOWN_CLIMATE_VARIABLES = ("tas", "pr", "rsds", "rlds", "hurs", "spei")


#: The static fields the extractors carry themselves (LPJmL's soil map and depth). Any other
#: static field of a GenericInputs is cut to the finished grid by _write_static_fields.
_SOIL_FIELDS = ("soil_code", "soil_depth")
