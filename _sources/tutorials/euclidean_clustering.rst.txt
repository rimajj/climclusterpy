Tutorial 1: choose the features and cluster the cells yourself
==============================================================

:func:`~climclusterpy.create_clusters` describes every cell by a fixed set of features and
groups the cells in one call (:doc:`one_call_roundtrip`). In this tutorial you do these steps
yourself. You will learn how to:

* read the input files;
* describe every cell by features, in a table with one row per cell and one column per feature;
* choose some of the features and group the cells by them.

You need the basic install (:doc:`../install`). The steps are the
:ref:`whole script <tutorial1-script>`, split into parts.

1. Write the example input and read it.
2. Describe every cell by features.
3. Group the cells.
4. Save and look at the result.

Step 1: write the example input and read it
-------------------------------------------

The example input is the one of :doc:`one_call_roundtrip`: four climate fields and two soil
fields on an 8 × 8 grid. :func:`~climclusterpy.data.load_climate_and_soil_data` reads the
files. It returns the fields and a description of the grid (which cells have data, and in
which order).

.. literalinclude:: ../../../examples/example_1_cluster_euclidean.py
   :language: python
   :start-at: import climclusterpy
   :end-before: # Step 2

``DataPaths`` takes the six files by the names the example uses: ``temperature``,
``precipitation``, ``short_wave_radiation``, ``long_wave_radiation``, ``soil_code`` and
``soil_depth``. For files with other names, ``create_clusters`` builds the same kind of table
(see :doc:`../howto/features`).

Step 2: describe every cell by features
---------------------------------------

:func:`~climclusterpy.features.summarize_climate_features` summarises the climate of each
cell, for example as the annual mean temperature (``tas_mean_annual``), the variation of the
monthly temperatures over the year (``tas_seasonality``) and the mean of each calendar month.
:func:`~climclusterpy.features.summarize_soil_features` adds the soil depth.
:func:`~climclusterpy.features.combine_features` joins both into one table: 64 rows (one per
cell) and 44 columns (cell number, latitude, longitude and 41 features).

.. literalinclude:: ../../../examples/example_1_cluster_euclidean.py
   :language: python
   :start-at: # Step 2
   :end-before: # Step 3

:doc:`../howto/features` lists every column and its meaning.

Step 3: group the cells
-----------------------

:func:`~climclusterpy.cluster_matrix` groups the cells by the columns you name.
``standardize=True`` first brings every column to mean 0 and standard deviation 1, so that a
column in large units (precipitation in mm) does not count more than one in small units
(soil depth in m). Two cells are then as similar as their features are close.

.. literalinclude:: ../../../examples/example_1_cluster_euclidean.py
   :language: python
   :start-at: # Step 3
   :end-before: # Step 4

Step 4: save and look at the result
-----------------------------------

``result.to_frame()`` is a table with the cell number, latitude, longitude and cluster
(1 to 6) of every cell. The script saves it as ``tutorial_output/tutorial1_clusters.csv`` and
prints it as a map, one row per latitude and one column per longitude:

.. literalinclude:: ../../../examples/example_1_cluster_euclidean.py
   :language: python
   :start-at: # Step 4

.. code-block:: text

   longitude  10.0  10.5  11.0  11.5  12.0  12.5  13.0  13.5
   latitude
   40.0          5     5     6     6     6     1     1     1
   40.5          5     5     6     6     6     6     1     1
   41.0          5     5     5     6     6     6     1     1
   41.5          3     3     2     4     4     4     4     4
   42.0          3     3     2     2     4     4     4     4
   42.5          3     3     3     2     4     4     4     4
   43.0          3     3     3     2     2     4     4     4
   43.5          3     3     2     2     2     4     4     4

Neighbouring cells mostly share a cluster, because the invented climate changes smoothly
across the grid.

.. _tutorial1-script:

The whole script
----------------

.. literalinclude:: ../../../examples/example_1_cluster_euclidean.py
   :language: python
   :caption: example_1_cluster_euclidean.py

Next steps
----------

* ``cluster_matrix`` returns the groups but writes no reduced grid. To make a reduced grid
  from your own groups, pass the table to :func:`~climclusterpy.create_regions`
  (:doc:`../howto/features`, section "A fully custom feature table").
* Let climate zones or model output decide how much each feature counts:
  :doc:`lmnn_clustering`.
