"""Building the reduced cluster grid, and projecting results back onto the full one.

The two halves of the round trip that makes this package useful:

* :mod:`climclusterpy.grid.build` — write the *artificial grid*: one cell per
  cluster on a regular lat/lon grid the vegetation model can run on, plus the two
  mapping CSVs recording which original cells each new cell stands for.
* :mod:`climclusterpy.grid.native` — the same grid, with every cell placed at the
  coordinates of the cell whose climate it carries, on the source grid's own
  lattice. This is the construction for a round trip that will be scored:
  ``build`` places each cell at its cluster's *centre* latitude, which on real
  cluster sets is up to 107° of latitude from the climate's own.
* :mod:`climclusterpy.grid.distributed` — the ``"distributed"`` cell choice: several real
  cells per cluster, each written at its own position on the source grid.
* :mod:`climclusterpy.grid.reconstruct` — read model output produced on that
  reduced grid and place each cluster's value back onto every original cell it
  represents, recovering a full-resolution field.

Cells are matched by ID, through :class:`climclusterpy.data.DataRegistry`
and the mapping CSVs, never by array position — that is what keeps the round trip
exact even when the reduced grid reorders or drops cells.
"""

from .build import calculate_grid_parameters, create_regular_grid_from_dataset
from .distributed import write_distributed_grid
from .native import (
    NativePlacement,
    build_reduced_grid,
    create_native_grid_from_dataset,
    verify_written_grid,
)
from .reconstruct import (
    reconstruct_from_distributed,
    reconstruct_output_netcdf,
    validate_reconstruction_grid,
)

__all__ = [
    "NativePlacement",
    "build_reduced_grid",
    "calculate_grid_parameters",
    "create_native_grid_from_dataset",
    "create_regular_grid_from_dataset",
    "reconstruct_from_distributed",
    "reconstruct_output_netcdf",
    "validate_reconstruction_grid",
    "verify_written_grid",
    "write_distributed_grid",
]
