Tutorial 2: cluster with a learned distance
===========================================

In :doc:`one_call_roundtrip`, every feature counts the same when two cells are compared.
With a *learned distance*, the package first learns how much each feature should count. It
learns this from classes that you trust: features that separate cells of different classes
count more, the others count less. In this tutorial you will learn how to:

* let Köppen–Geiger climate zones, computed from the climate input, guide the distance;
* let the output of an earlier model run guide the distance.

You need the ``[lmnn]`` extra, which installs PyTorch (:doc:`../install`). Each of the two
runs takes about 15 seconds. The steps are the :ref:`whole script <tutorial2-script>`, split
into parts.

1. Write the example input.
2. Cluster with climate zones as the guide.
3. Cluster with model output as the guide.

Step 1: write the example input
-------------------------------

The same example input as in :doc:`one_call_roundtrip`:

.. literalinclude:: ../../../examples/example_2_cluster_lmnn.py
   :language: python
   :start-at: import climclusterpy
   :end-before: # Run 1

Step 2: cluster with climate zones as the guide
-----------------------------------------------

``locally_weighted=True`` switches the learned distance on. Without further arguments, the
package computes the Köppen–Geiger climate zone of every cell from the monthly temperature
and precipitation, and learns the distance from these zones. You need no extra data.

.. literalinclude:: ../../../examples/example_2_cluster_lmnn.py
   :language: python
   :start-at: # Run 1
   :end-before: # Run 2

With a learned distance, the simulated cell of each cluster is its *medoid*: the member that
is closest, under the learned distance, to all other members. ``selected_cells`` lists these
cells, one row per cluster.

Step 3: cluster with model output as the guide
----------------------------------------------

If you have the output of an earlier model run on the full grid, it can guide the distance
instead: cells where the model simulated similar results should end up in the same cluster.
:func:`~climclusterpy.write_example_model_output` writes invented output of this kind, two
NetCDF files on the example grid: vegetation carbon (``vegc.nc``) and tree height
(``height.nc``). ``supervision_data`` names the folder, and ``supervision`` the variables to
use. The package groups the cells by these variables and learns the distance from the groups.

.. literalinclude:: ../../../examples/example_2_cluster_lmnn.py
   :language: python
   :start-at: # Run 2

``supervision_data`` can also be a CSV table with one row per cell and one column per
variable (:doc:`../howto/supervision`).

The result
----------

Each run writes a reduced grid, in ``tutorial_output/clusters_by_zones`` and
``tutorial_output/clusters_by_output``. The two guides choose different cells. The script
prints, after the three lines of each run, the selected cells:

.. code-block:: text

      cluster_label  cell_id  latitude  longitude  slot
   0              1       59      43.5       11.5     0
   1              2       52      43.0       12.0     0
   ...
      cluster_label  cell_id  latitude  longitude  slot
   0              1       16      41.0       10.0     0
   1              2       49      43.0       10.5     0
   ...

.. _tutorial2-script:

The whole script
----------------

.. literalinclude:: ../../../examples/example_2_cluster_lmnn.py
   :language: python
   :caption: example_2_cluster_lmnn.py

Next steps
----------

* Make the classes yourself and pass them to ``create_clusters``: :doc:`supervision`.
* Use an ecoregion map as the guide, and the other options of the learned distance:
  :doc:`../howto/supervision` and :doc:`../howto/clustering`.
* How the distance is learned: :doc:`../explanation/methods`.
