Grid building & reconstruction
==============================

.. py:module:: climclusterpy.grid

The functions on this page write per-cluster output to NetCDF on the reduced (artificial)
grid and project it back onto the full original grid.
:func:`~climclusterpy.reconstruct_original_grid` dispatches to the two reconstruction
functions below. :doc:`../howto/reconstruct` states which mapping files each needs.

:func:`~climclusterpy.create_clusters` and :func:`~climclusterpy.create_regions` call
these functions for you. You need them directly only when you build the per-cluster
timeseries yourself or want to check where the cells landed.

Where each reduced cell is placed
---------------------------------

Every reduced-grid cell carries the climate of one real cell. These functions decide the
*coordinates* at which the package writes it. The coordinates matter to the model because
latitude sets day length.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - What it does
   * - :func:`build_reduced_grid`
     - Recommended. Places each cell at the latitude of the cell whose climate it
       carries, on the source grid's own latitude spacing, and packs the cells of one
       latitude row side by side along the longitude axis (so a cell's longitude is in
       general not that of its source cell). Writes the NetCDFs and mapping
       CSVs. It then re-opens what it wrote and fails if the axes are not uniform or a cell
       was moved to another latitude.
   * - :func:`create_native_grid_from_dataset`
     - The placement step of :func:`build_reduced_grid` on its own. It returns the
       coordinates and writes only the placement records.
   * - :func:`create_regular_grid_from_dataset`
     - The older layout. It places each cell at its cluster's *centre* latitude (the member
       nearest the cluster's median absolute latitude) on a lattice found by
       :func:`calculate_grid_parameters`. This is generally not the latitude of the cell
       whose climate it carries, and on real global cluster sets the two differ by up to
       107°. Use it only when the latitudes do not lie on a regular lattice.

.. note::

   :func:`~climclusterpy.create_clusters` and :func:`~climclusterpy.create_regions` use
   :func:`build_reduced_grid` for ``"medoid"``, ``"centroid"`` and ``"random"``
   (``placement="native"``, the default since 0.3.0): every cell keeps the latitude of its
   source cell, and the longitudes are packed. ``"distributed"`` cells are written at their
   own latitude and longitude with :func:`write_distributed_grid`. Only
   ``placement="cluster_center"`` uses the older centre-latitude layout of
   :func:`create_regular_grid_from_dataset`. ``cell_placement_<K>.csv`` in the output folder
   records each cell's own coordinates and the position at which the package wrote it, and
   ``slot_sources`` on the result gives the same per written cell.

.. autofunction:: climclusterpy.grid.build_reduced_grid

.. autofunction:: climclusterpy.grid.create_native_grid_from_dataset

.. autoclass:: climclusterpy.grid.NativePlacement
   :no-members:

.. autofunction:: climclusterpy.grid.create_regular_grid_from_dataset

.. autofunction:: climclusterpy.grid.calculate_grid_parameters

Writing the reduced grid
------------------------

.. autofunction:: climclusterpy.grid.verify_written_grid

.. autofunction:: climclusterpy.grid.write_distributed_grid

Reconstruction
--------------

.. autofunction:: climclusterpy.grid.reconstruct_output_netcdf

.. autofunction:: climclusterpy.grid.reconstruct_from_distributed

.. autofunction:: climclusterpy.grid.validate_reconstruction_grid

LPJmL CLM conversion
--------------------

.. py:currentmodule:: climclusterpy.io

:func:`convert_netcdf_to_clm` turns the reduced-grid NetCDFs into the ``.clm`` binaries
that LPJmL reads. It calls LPJmL's own ``cdf2clm`` and ``cdf2soil`` tools, which must be
installed. Those tools read each axis's step from its first and last coordinate only, so
the function first checks every input with :func:`assert_uniform_axes`.

.. autofunction:: climclusterpy.io.convert_netcdf_to_clm

.. autofunction:: climclusterpy.io.assert_uniform_axes
