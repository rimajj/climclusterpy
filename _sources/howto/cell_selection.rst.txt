Choose the simulated cells
==========================

You run the model on one or a few cells of each group, and
:func:`~climclusterpy.reconstruct_original_grid` gives every original cell the result of its
group. The argument ``cell_selection`` of :func:`~climclusterpy.create_clusters` and
:func:`~climclusterpy.create_regions` sets which cells these are.

.. list-table::
   :header-rows: 1
   :widths: 16 34 50

   * - ``cell_selection``
     - Cells simulated per group
     - Needs, and when to use it
   * - ``"medoid"``
     - 1, the member with the smallest summed distance to the others
     - A learned distance (``locally_weighted=True``). The default whenever one exists.
   * - ``"centroid"``
     - 1, the member nearest the group mean
     - Nothing extra. The default for Euclidean clustering.
   * - ``"random"``
     - 1, drawn at random
     - Nothing to compute. A baseline.
   * - ``"distributed"``
     - ``cells_per_cluster``, drawn at random
     - Nothing to compute. Spreads the patches of the group over several cells, so the result
       samples the range of climate within the group.

``"auto"`` (the default of :func:`~climclusterpy.create_clusters`) means ``"medoid"`` with a
learned distance and ``"centroid"`` otherwise. The paper calls ``"auto"``, ``"medoid"`` and
``"centroid"`` the *representative mode*, ``"random"`` the *random mode* and
``"distributed"`` the *distributed mode*. The two drawn choices compute no distance matrix
and no centroid, so they are cheap.

Patches
-------

Some vegetation models simulate several independent patches per cell and average them,
because establishment, mortality and disturbance are stochastic and one patch is only one
realisation of the vegetation. LPJmL-FIT simulates 25 patches per cell; LPJ-GUESS
simulates replicate patches. If your model simulates one patch per cell, set ``npatch`` to
the number of cells you want to simulate per group (see :ref:`stochastic-models`); with one
cell per group the defaults work.

* ``npatch`` is the number of patches simulated for each group in total. The default is
  250.
* ``cells_per_cluster`` is the number of cells over which these patches are spread. It
  applies to ``"distributed"`` only, and each drawn cell is run with
  ``npatch // cells_per_cluster`` patches. A split that does not divide evenly
  (``npatch=25, cells_per_cluster=4``) is refused.

With a single selected cell, all ``npatch`` patches sample the climate of that cell. With
``"distributed"``, they sample ``cells_per_cluster`` cells of the group. Every choice
simulates the same total number of patches per group, so the cost is the same and the
results are comparable:

.. code-block:: python

   from climclusterpy import create_clusters

   one = create_clusters("climate/", n_clusters=67, cell_selection="random",
                         npatch=25, seed=1, output_dir="grid_random/")
   one.patches_per_cell        # 25  -> 67 cells x 25 patches

   many = create_clusters("climate/", n_clusters=67, cell_selection="distributed",
                          npatch=25, cells_per_cluster=25, seed=1,
                          output_dir="grid_distributed/")
   many.patches_per_cell       # 1   -> 1675 cells x 1 patch
   many.selected_cells.head()  # cluster_label, cell_id, latitude, longitude, slot

Set the model's number of patches per cell (``npatch`` in LPJmL) to ``patches_per_cell``.
The package also writes the value into the global attributes of every NetCDF file
(``patches_per_cell``, ``npatch_per_cluster``, ``cells_per_cluster``, ``cell_selection``),
so a run script can read it from the file.

.. _stochastic-models:

Models with random processes or more than one stable state
----------------------------------------------------------

A model can give different results for two cells with nearly the same input. There are two
reasons:

* The model draws random numbers per cell (fire ignition, the order in which plant types
  are processed, establishment and mortality). The random sequence of a cell usually depends
  on its position in the grid, so it differs between the full run and the reduced run.
* The model has more than one stable state. A small difference in the input, or in the
  random numbers, decides which state a cell ends in.

With one simulated cell per group, that cell's single outcome is copied to every cell of
the group. This holds for models with one patch per cell too. An LPJmL 6 test reported the
following for 2 000 Euclidean clusters with one simulated cell each. In cold regions the
litter carbon of a cell ended in one of two states (about 3 or 60 kgC m⁻²), and within one
cluster about 40 % of the cells were in the high state. One simulated cell in Yakutia stood
for 612 cells, was in the high state, and alone raised the global litter carbon by 49 PgC
(9.4 %). For the fire outputs the agreement cell by cell was low (R² of 0.42 for fire
carbon and 0.19 for burnt fraction). These are one tester's numbers for one model version.

For such a model, simulate several cells per group with ``cell_selection="distributed"``.
Reconstruction then gives every cell the mean (or median) over the simulated cells of its
group, which averages the random outcomes and samples both states:

.. code-block:: python

   grid = create_clusters("climate/", n_clusters=400, cell_selection="distributed",
                          npatch=5, cells_per_cluster=5, seed=1,
                          output_dir="grid_distributed/")
   grid.patches_per_cell   # 1: five cells per group, one patch each

The reduced grid then has ``n_clusters × cells_per_cluster`` cells, so for the same cost
you use fewer groups. Which split is better depends on the model and the output; the
package has not been tested on this question for LPJmL 6. A mean over a few cells reduces
the error of group totals but cannot show which cell is in which state: the reconstructed
map shows the group mean in every cell.

Properties of the selected cells
--------------------------------

* Climate and soil: the package averages no climate. A selected cell carries its own
  forcing, its own soil depth and its own static fields. The soil code (soil type) of the
  LPJmL-FIT layout is the exception: with ``"medoid"`` and ``"centroid"`` the written cell gets
  the **most common soil code of its group**, as in the published runs, while depth and
  climate come from the chosen cell. ``"random"`` and ``"distributed"`` write each drawn cell's
  own soil code. :func:`~climclusterpy.subset_inputs` cuts other soil inputs (pH, texture)
  from the chosen cell, so they can disagree with the written soil code.
* Latitude: every choice writes a cell at the latitude of the cell whose climate it
  carries (``placement="native"``, the default since 0.3.0). Latitude sets day length,
  which is how position reaches the vegetation when radiation comes from a forcing file.
  ``placement="cluster_center"`` restores the layout before 0.3.0 for ``"medoid"`` and
  ``"centroid"``, at the cluster's centre latitude, which put some cells up to 107° away
  from the latitude of the climate they carry.
* Longitude: ``"medoid"``, ``"centroid"`` and ``"random"`` do not keep it. The cells of one
  latitude row are packed side by side, one source cell apart, starting at the westernmost
  selected cell. Almost every cell therefore sits at a longitude that is not its own.
  ``"distributed"`` writes every drawn cell at its own latitude and longitude; only a
  repeated cell moves to a free longitude in its row. ``slot_sources`` on the result lists,
  for every written cell, its position on the reduced grid, the position of its source
  cell and whether the two agree (``at_source``). A model input that the model finds by
  coordinate must therefore be cut with :func:`~climclusterpy.subset_inputs`, which
  handles this, and never read from the original file at the reduced grid's coordinates.
* Repeats in small clusters: a cluster with fewer members than ``cells_per_cluster`` has
  every member repeated as often as fits, plus a random remainder. The package writes a
  repeat at another longitude of the same latitude row (and adds extra columns east of the
  grid at the same spacing if a row is full), so a repeat is a separate model cell with its
  own random draws. ``diagnostics["n_repeated_slots"]`` counts them.

Keep cells from being selected
------------------------------

The grouping does not see properties that are not among its features, so the selected cell
can be a poor choice in such a property, for example a coastal cell with almost no land.
``candidate_cells`` names the cells that may be selected. Pass a field on the input grid
(true or non-zero means the cell may be selected) or one value per cell:

.. code-block:: python

   import xarray as xr

   landfrac = xr.open_dataset("landfrac.nc")["landfrac"]
   grid = create_clusters("climate/", n_clusters=2000,
                          candidate_cells=landfrac >= 0.05,
                          output_dir="grid_2000/")
   grid.diagnostics["candidate_cells"]   # how many cells were excluded

An excluded cell stays in its group and is reconstructed like every other cell. With
``"centroid"`` and ``"medoid"`` the package takes the best cell among the candidates. With
``"random"`` and ``"distributed"`` it draws among the candidates. A group without any
candidate uses all its cells, and the run warns how many groups this concerns. This differs
from ``land_mask`` and ``grid``, which remove cells from the grid altogether.

Reproducibility
---------------

``seed`` seeds the draw (default 0). The same seed and the same clustering give the same
cells at any ``n_jobs``, and with ``seed=None`` every call draws afresh.

Draw cells without building a grid
----------------------------------

From a label table, :func:`~climclusterpy.draw_cells` makes the same draw and returns the
same cells as ``selected_cells``, without extracting any climate or writing any file:

.. code-block:: python

   import pandas as pd
   from climclusterpy import draw_cells

   labels = pd.read_csv(many.labels_csv)   # cluster_labels_with_coords_nr_of_clusters_67.csv
   cells = draw_cells(labels, "distributed", cells_per_cluster=25, seed=1)
   cells.groupby("cluster_label").cell_id.nunique()   # distinct cells per cluster

You can use it to inspect a draw before building a grid, to draw many seeds cheaply, or to
emulate a choice on the output of a model that you have already run on every cell.

Reconstruction
--------------

After you have run the model on the written grid, reconstruct the output:

.. code-block:: python

   from climclusterpy import reconstruct_original_grid

   full = reconstruct_original_grid("lpjml_output/vegc.nc", many)             # mean
   median = reconstruct_original_grid("lpjml_output/vegc.nc", many,
                                      aggregate="median")                     # median

The function chooses the distributed path from the result, so you pass nothing else. The
model output can use LPJmL's ``lat``/``lon`` names, can have its empty margins trimmed and
can have any file name, because the function finds the selected cells by coordinate.

``aggregate`` sets how the function combines a cluster's cells into the value that every member receives:

``"mean"`` (default)
   The same operation the vegetation model applies across the patches *inside* one cell, so
   25 cells × 1 patch is directly comparable to 1 cell × 25 patches.
``"median"``
   Less sensitive to one outlying cell.

The function ignores missing values in the output. A cluster none of whose cells has a value
stays NaN and is logged.

Models that read their own inputs
---------------------------------

A model run usually reads more per-cell inputs than the climate and static fields that the
package clustered on (wind, deposition, soil chemistry, slopes, ...). Build only the grid and
its mapping, then cut every input the run reads to the drawn cells.
:func:`~climclusterpy.subset_inputs` cuts NetCDF inputs for any model and also reads LPJmL's
binary formats. The example below uses LPJmL-FIT: its ``climate/`` directory follows the
fixed file layout with a ``soil_code`` file, and the ``.clm`` conversion is specific to LPJmL.
For another model, pass ``climate=`` and ``static=`` as usual and cut your own NetCDF inputs:

.. code-block:: python

   from climclusterpy import convert_netcdf_to_clm, create_regions, subset_inputs

   grid = create_regions(
       "climate/", "deploy/cluster_labels.csv", fraction=0.01,   # the cut nearest 1 % of the cells
       cell_selection="distributed", npatch=25, cells_per_cluster=25, seed=1,
       write_fields=("soil_code",),                              # no climate read or written
       output_dir="grid_1pct/",
   )
   # with climate= and static={"soil": ...}: write_fields=("soil",)
   convert_netcdf_to_clm(grid.cluster_files, "grid_1pct/clm/",
                         soil_code_file=grid.netcdf_files["soil_code"])
   subset_inputs(
       grid,
       ["input/wind.clm", "input/soil.bin", "input/ndep.clm.json", "input/extra.nc"],
       "grid_1pct/inputs/",
       source_grid="input/grid.bin",                             # the full run's grid file
       target_grid="grid_1pct/clm/<the .grid.clm written above>",
   )

``soil_code_file`` names the file that defines the grid. The function reads the name of
its variable from the file, so a static field called ``soil`` works as well as
``soil_code``. :doc:`../explanation/limits` lists the inputs that cannot be cut this way
(inputs that point to other cells) and describes ``cluster_mean``, which writes the mean of
the group for fractions such as lake fraction, land fraction and land use.

The cutting handles two things that a hand-written cutter would otherwise have to handle:

* Cell order: LPJmL reads ``.clm`` inputs by position. The package numbers cells
  latitude-major and LPJmL's global ``grid.bin`` is longitude-major, so a positional join
  between them is silently wrong. :func:`~climclusterpy.subset_inputs` and
  :func:`~climclusterpy.io.cell_index_in_grid` match every cell by coordinate.
* Repeated cells at shifted longitudes: a region with fewer cells than
  ``cells_per_cluster`` repeats cells at the next free longitude of the same row (2 317 of
  16 850 slots at 674 regions × 25 on the global half-degree grid). An input the model finds
  *by coordinate* (a NetCDF) would read the wrong place there. ``grid.slot_sources`` lists
  every slot's position and source, and :func:`~climclusterpy.subset_inputs` writes NetCDF
  inputs on the reduced grid's lattice with each slot holding its source cell's values, which
  avoids the problem.
