"""Grid definitions, cell-identity bookkeeping, and dataset loading.

* :mod:`climclusterpy.data.registry` — :class:`DataRegistry` plus the
  original/artificial grid descriptions that define cell identity.
* :mod:`climclusterpy.data.loader` — read climate and soil NetCDF into memory.
* :mod:`climclusterpy.data.coords` — coordinate naming, precision, and grid checks.
"""

from .checks import InputCheck
from .coords import (
    COORD_PRECISION,
    LAT_NAMES,
    LON_NAMES,
    regrid_to_reference,
    standardize_coordinates,
    standardize_dataset_coordinates,
)
from .loader import (
    FLOAT_SENTINEL,
    INT_SENTINEL,
    DataPaths,
    create_test_data,
    create_test_data_by_latlon_range,
    load_climate_and_soil_data,
)
from .registry import ArtificialGrid, DataRegistry, OriginalGrid

__all__ = [
    "COORD_PRECISION",
    "FLOAT_SENTINEL",
    "INT_SENTINEL",
    "LAT_NAMES",
    "LON_NAMES",
    "ArtificialGrid",
    "DataPaths",
    "DataRegistry",
    "InputCheck",
    "OriginalGrid",
    "create_test_data",
    "create_test_data_by_latlon_range",
    "load_climate_and_soil_data",
    "regrid_to_reference",
    "standardize_coordinates",
    "standardize_dataset_coordinates",
]
