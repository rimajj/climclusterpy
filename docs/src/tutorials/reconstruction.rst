Tutorial 4: rebuild the full grid after the model run
=====================================================

A model run on the reduced grid can take days, so you usually rebuild the full grid in a new
Python session. In this tutorial you will learn how to:

* reload what ``create_clusters`` wrote, from its output folder alone;
* rebuild the full grid from the model output;
* check the result: every cell has the value of its cluster.

You need the basic install (:doc:`../install`). The steps are the
:ref:`whole script <tutorial4-script>`, split into parts.

1. Make a reduced grid (the first session).
2. Reload it and rebuild the full grid (the second session).
3. Look at the result.

Step 1: make a reduced grid
---------------------------

As in :doc:`one_call_roundtrip`. The output folder ``tutorial_output/clusters`` keeps
everything the rebuild needs: the tables that map clusters to original cells, a description
of the original grid (``original_grid.nc``) and a record of the run
(``climclusterpy_run.json``).

.. literalinclude:: ../../../examples/example_4_reconstruct.py
   :language: python
   :start-at: import xarray
   :end-before: # Session 2

Step 2: reload it and rebuild the full grid
-------------------------------------------

:func:`~climclusterpy.load_clusters` reads the folder and returns the same kind of result as
``create_clusters``. The stand-in model writes its output, and
:func:`~climclusterpy.reconstruct_original_grid` rebuilds the full grid from it.

.. literalinclude:: ../../../examples/example_4_reconstruct.py
   :language: python
   :start-at: # Session 2
   :end-before: # Look at

``reconstruct_original_grid(model_output, clusters="tutorial_output/clusters")`` does the
same without ``load_clusters``. It takes a single file, a list of files or a folder of model
output.

Step 3: look at the result
--------------------------

The script prints two maps of the 8 × 8 grid, one row per latitude. The first shows the
cluster of every cell, the second the value every cell received:

.. literalinclude:: ../../../examples/example_4_reconstruct.py
   :language: python
   :start-at: # Look at

.. code-block:: text

   longitude  10.0  10.5  11.0  11.5  12.0  12.5  13.0  13.5
   latitude
   40.0          4     4     6     6     6     5     5     5
   40.5          4     4     4     6     6     6     6     6
   41.0          4     4     4     4     6     6     6     6
   41.5          2     4     4     4     4     4     3     3
   42.0          2     2     2     4     4     4     3     3
   42.5          2     2     2     1     4     1     3     3
   43.0          2     2     2     1     1     1     1     1
   43.5          2     2     2     2     1     1     1     1
   [[312.8 312.8 316.5 316.5 316.5 320.5 320.5 320.5]
    [312.8 312.8 312.8 316.5 316.5 316.5 316.5 316.5]
    [312.8 312.8 312.8 312.8 316.5 316.5 316.5 316.5]
    [298.2 312.8 312.8 312.8 312.8 312.8 304.9 304.9]
    [298.2 298.2 298.2 312.8 312.8 312.8 304.9 304.9]
    [298.2 298.2 298.2 299.3 312.8 299.3 304.9 304.9]
    [298.2 298.2 298.2 299.3 299.3 299.3 299.3 299.3]
    [298.2 298.2 298.2 298.2 299.3 299.3 299.3 299.3]]

Cells of one cluster carry the same value: for example, all cells of cluster 4 have 312.8.
(The stand-in model's value is the time mean of the long-wave radiation of the simulated
cell, in W m\ :sup:`-2`.) Cells without input data would stay empty (``NaN``).

.. _tutorial4-script:

The whole script
----------------

.. literalinclude:: ../../../examples/example_4_reconstruct.py
   :language: python
   :caption: example_4_reconstruct.py

Next steps
----------

* Rebuild without the output folder of ``create_clusters``, from the mapping tables alone,
  and the checks the package makes: :doc:`../howto/reconstruct`.
* Several simulated cells per cluster: :doc:`../howto/cell_selection`.
