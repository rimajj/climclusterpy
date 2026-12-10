"""File input/output: NetCDF helpers and LPJmL's binary formats.

* NetCDF: :func:`read_nc`, :func:`write_nc`, :func:`inspect_structure`, and
  :func:`enforce_precision` for coordinate rounding.
* LPJmL CLM conversion: :func:`convert_netcdf_to_clm` turns the reduced-grid NetCDFs into
  the ``.clm`` binaries a model run reads, after :func:`assert_uniform_axes` has checked
  them.
* LPJmL grid files: :func:`read_lpjml_grid` lists a grid file's cells in its order, and
  :func:`cell_index_in_grid` finds cells in it by coordinate -- LPJmL reads its inputs by
  position, and its cell order differs from the package's.
"""

from .clm import assert_uniform_axes, convert_netcdf_to_clm
from .lpjml import cell_index_in_grid, read_lpjml_grid
from .netcdf import enforce_precision, inspect_structure, read_nc, write_nc

__all__ = [
    "assert_uniform_axes",
    "cell_index_in_grid",
    "convert_netcdf_to_clm",
    "enforce_precision",
    "inspect_structure",
    "read_lpjml_grid",
    "read_nc",
    "write_nc",
]
