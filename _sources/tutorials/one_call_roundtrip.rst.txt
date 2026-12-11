Tutorial 0: reduce a grid and rebuild it
========================================

In this tutorial you will learn how to:

* reduce a climate grid to a few representative cells, one per group of similar cells;
* run a model on the reduced grid;
* give every cell of the original grid the model output of its group.

You need the basic install (:doc:`../install`) and about a minute. The steps below are the
:ref:`whole script <tutorial0-script>`, split into parts. Copy them one after the other into a
file, or take the script at the end of the page.

The steps are:

1. Write the example input and look at it.
2. Reduce the grid.
3. Run a model on the reduced grid.
4. Put the model output back on the full grid.

Step 1: write the example input and look at it
----------------------------------------------

The input of the package is the input of your model: climate fields that change over time,
and fields that do not, such as the soil type. Each field is a NetCDF file on a regular
longitude–latitude grid. A climate field has the dimensions time, latitude and longitude;
a field without time has only latitude and longitude.

:func:`~climclusterpy.write_example_inputs` writes a small invented input of this kind: an
8 × 8 grid of half-degree cells (64 cells) with two years of monthly values. It has four
climate fields (temperature in °C, precipitation in mm per month, short-wave and long-wave
radiation in W m\ :sup:`-2`) and two soil fields (a soil type with three classes, and the
soil depth in m).

.. literalinclude:: ../../../examples/example_0_one_call_roundtrip.py
   :language: python
   :start-at: import xarray
   :end-before: # Step 2

The printout shows one climate field, temperature, with its three dimensions:

.. code-block:: text

   <xarray.Dataset> Size: 6kB
   Dimensions:      (time: 24, latitude: 8, longitude: 8)
   Coordinates:
     * time         (time) object 192B 2001-01-01 00:00:00 ... 2002-12-01 00:00:00
     * latitude     (latitude) float64 64B 40.0 40.5 41.0 41.5 42.0 42.5 43.0 43.5
     * longitude    (longitude) float64 64B 10.0 10.5 11.0 11.5 12.0 12.5 13.0 13.5
   Data variables:
       temperature  (time, latitude, longitude) float32 6kB ...

``example.climate`` and ``example.static`` hold the paths of the files. For your own data, you
write the same thing by hand: a dictionary from field name to file path for the climate
fields, and for the other fields also whether a field holds classes (``"categorical"``) or
measured values (``"continuous"``):

.. code-block:: python

   climate = {"temperature": "tas.nc", "precipitation": "pr.nc"}
   static = {"soil_code": ("soil.nc", "categorical"), "soil_depth": ("depth.nc", "continuous")}

Step 2: reduce the grid
-----------------------

:func:`~climclusterpy.create_clusters` groups the 64 cells into 6 groups (clusters) of similar
climate and soil. It chooses one cell of each cluster and writes the input of these 6 cells as
the reduced grid.

.. literalinclude:: ../../../examples/example_0_one_call_roundtrip.py
   :language: python
   :start-at: # Step 2
   :end-before: # Step 3

It prints three lines: what it read, how many features (numbers that describe each cell) it
used, and what it wrote. The folder ``tutorial_output/clusters`` now holds one NetCDF file per
input field on the reduced grid, which is what your model reads, and the tables that record
which original cells each cluster stands for.

Step 3: run a model on the reduced grid
---------------------------------------

In a real project you now run your model on the files in ``tutorial_output/clusters``. Here,
:func:`~climclusterpy.run_toy_model` stands in for it. It writes one value per reduced-grid
cell into ``tutorial_output/model_output.nc``, under the name ``vegc``; the value is the
time mean of one input field. It simulates nothing.

.. literalinclude:: ../../../examples/example_0_one_call_roundtrip.py
   :language: python
   :start-at: # Step 3
   :end-before: # Step 4

Step 4: put the model output back on the full grid
--------------------------------------------------

:func:`~climclusterpy.reconstruct_original_grid` gives every one of the 64 cells the value of
its cluster and writes the result on the original 8 × 8 grid.

.. literalinclude:: ../../../examples/example_0_one_call_roundtrip.py
   :language: python
   :start-at: # Step 4

The result
----------

After the run, ``tutorial_output`` holds the example input (``input/``), the reduced grid
(``clusters/``), the stand-in model output and the reconstructed file
(``reconstructed/model_output_reconstructed.nc``). The script prints:

.. code-block:: text

   <xarray.Dataset> Size: 6kB
   ...
   Input: 8 x 8 grid, 64 cells to cluster; climate fields: temperature, precipitation, short_wave_radiation, long_wave_radiation (24 monthly time steps); static fields: soil_code, soil_depth
   Features: 64 cells, 44 features kept of 50 computed (6 removed as redundant or uninformative)
   Reduced grid: 6 clusters, 1 cell(s) each (centroid); wrote 6 NetCDF files (long_wave_radiation, precipitation, short_wave_radiation, soil_code, soil_depth, temperature) and the mapping tables to tutorial_output/clusters
   Reconstructed file: tutorial_output/reconstructed/model_output_reconstructed.nc

.. _tutorial0-script:

The whole script
----------------

.. literalinclude:: ../../../examples/example_0_one_call_roundtrip.py
   :language: python
   :caption: example_0_one_call_roundtrip.py

Save it under any name and run it, for example with
``python example_0_one_call_roundtrip.py``.

Next steps
----------

``create_clusters`` has options for everything it did here with its defaults: which features
describe a cell, how cells are compared, which and how many cells of each cluster are
simulated, and what is written. The how-to guides describe them:

* Prepare your own input files: :doc:`../howto/inputs`.
* Choose the features: :doc:`../howto/features`.
* Choose how cells are compared and how many clusters to make: :doc:`../howto/clustering`.
* Choose the simulated cells: :doc:`../howto/cell_selection`.
* Rebuild the grid days later, after a long model run: :doc:`reconstruction`.
