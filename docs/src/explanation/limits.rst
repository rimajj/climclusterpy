What a reduced grid cannot represent
====================================

A reduced grid holds a few cells of every group, and reconstruction gives each original
cell the output of its group. This works for processes that happen inside one cell and
depend on the fields the cells were grouped by. It does not work, or works only in part, for
the following. Check the list before you switch on a model feature in a run on a reduced
grid.

Fluxes between cells
--------------------

The cells of a reduced grid are not neighbours. A group can lie on several continents, and
the cell next to a simulated cell on the reduced grid belongs to another group. A model
process that moves something from one cell to another therefore has no meaning on a
reduced grid: river routing, irrigation water taken from a neighbouring cell, reservoirs,
the spread of fire or seeds between cells.

Switch such processes off in the reduced run. The outputs that depend on them (discharge,
water withdrawal from rivers) cannot be reconstructed.

Inputs that hold the positions of other cells
---------------------------------------------

Some inputs do not describe a cell but point to another cell. In LPJmL these are the river
routing input (``drainage``) and the neighbour irrigation input (``neighbour_irrig``): each
record holds the index of another cell in the full grid.
:func:`~climclusterpy.subset_inputs` cuts every input record by record, so it copies these
indices unchanged, and on the reduced grid they point to the wrong cells.
:func:`~climclusterpy.subset_inputs` warns when it recognises such an input (by its LPJmL
header or its file name). Leave these inputs out and switch the process off.

Properties that were not used for the grouping
----------------------------------------------

The cells of a group are similar in the features the grouping used: by default the climate
and the static fields you passed. In everything else they can differ strongly, and the
simulated cell then stands for cells that are unlike it. An LPJmL 6 test with 2 000 Euclidean
clusters on the global half-degree grid compared each simulated cell with the members of
its cluster. The coefficient of determination (R², 1 = identical, 0 or below = no better
than the global mean) was:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Property of the cell
     - R² between members and their simulated cell
   * - Land fraction
     - 0.11
   * - Lake fraction
     - −0.43
   * - Managed-land fraction (year 2000)
     - 0.44
   * - Irrigated fraction
     - −0.14
   * - Population density (logarithm)
     - 0.52

The consequences and what you can do:

Land use
   Land use differs between the cells of a group and changes every year. One cell's
   land-use history does not represent its group, and totals such as the global cropland
   area are wrong when every member inherits the simulated cell's fractions. Either add the
   land-use fractions to the grouping as static fields (see :doc:`../howto/inputs`), or
   write the mean of the group in place of the simulated cell's value (next section). A
   field that changes over time can enter the grouping only as a summary, for example its
   mean over the period.

Lake fraction and land fraction
   The same holds for the fraction of a cell that is land or lake. In the test above 61 of
   2 000 simulated cells had a land fraction below 5 %. Use the group mean for these
   inputs, and keep cells with very little land from being simulated for others with
   ``candidate_cells`` (see :doc:`../howto/cell_selection`).

Human drivers
   Population density, which drives ignitions in some fire models, and other human
   drivers behave like land use.

Group means for fractions
-------------------------

For inputs that are fractions of the cell (lake fraction, land fraction, land-use
fractions), :func:`~climclusterpy.subset_inputs` can write the mean over all cells of the
group in place of the value of the simulated cell:

.. code-block:: python

   from climclusterpy import subset_inputs

   subset_inputs(
       clusters,
       {"lakes": "input/lakes.nc", "landuse": "input/landuse.clm"},
       "clustered_inputs/",
       source_grid="input/grid.bin", target_grid="clustered_inputs/clm/soil.grid.clm",
       cluster_mean=["lakes", "landuse"],
   )

The mean is weighted by cell area (``mean_weights="area"``, the cosine of the latitude on
a regular latitude-longitude grid), so that the mean times the area of the group equals
the sum over its cells. ``mean_weights="equal"`` gives every cell the same weight.

What this does and where it ends:

* The total area of lakes, of land or of a land-use type over a group is right, and with
  it the global total.
* The bands of a land-use input are averaged one by one. A sum of means is the mean of the
  sums, so the bands of a cell still add up to what they added up to before. For inputs
  stored as whole numbers the package rounds the bands of one cell and year together, so
  that their total is kept.
* The simulated cell now carries a mixture of the land use of its group, in its own
  climate and on its soil (for ``"medoid"`` and ``"centroid"``, the soil code is the most
  common one of the group; see :doc:`../howto/cell_selection`). An output is right for the group only as far as the model
  treats each land-use type separately and adds the results by fraction. LPJmL does this
  for its land-use stands. Inputs that belong to one land-use type (sowing dates,
  fertilizer) still come from the simulated cell.
* A cell with the mean of many cells holds more land-use types than a real cell, which
  costs run time.
* The weights are cell areas. A fraction that refers to the land area of a cell would need
  the land area as weight; this is not offered.
* Reconstruction does not change. Every original cell still receives the output of its
  group, not an output for its own fractions. A map of cropland on the reconstructed grid
  shows the group mean in every cell.
* With ``cell_selection="distributed"`` all drawn cells of a group receive the same mean.
* Do not average categories (soil type, country code) or cell indices.

Models with random processes or more than one stable state
----------------------------------------------------------

When the model draws random numbers, or can settle in one of two states from nearly the
same input, one simulated cell copies one outcome to its whole group.
:ref:`stochastic-models` describes the problem and what to do.

Quantities given per cell
-------------------------

Reconstruction copies the simulated value to every cell of the group. This is right for an
output per unit area and wrong for an output per cell, because the cells of a group differ
in area. :ref:`per-cell-quantities` gives the conversion.

Groups of very different size
-----------------------------

The default clustering produces some groups of one cell and some of more than a thousand.
:ref:`cluster-sizes` describes this property and the alternatives.
