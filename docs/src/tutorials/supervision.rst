Tutorial 3: make the classes for a learned distance yourself
============================================================

In :doc:`lmnn_clustering`, ``create_clusters`` made the classes that guide the learned
distance by itself. In this tutorial you make them with
:func:`~climclusterpy.compute_supervision`, so that you can look at them, save them and reuse
them. You will learn how to:

* compute the Köppen–Geiger climate zone of every cell;
* group cells by the output of an earlier model run.

You need the basic install (:doc:`../install`); this tutorial trains no distance. The steps
are the :ref:`whole script <tutorial3-script>`, split into parts.

1. Write the example input and read it.
2. Compute the climate zones.
3. Group the cells by model output.

Step 1: write the example input and read it
-------------------------------------------

As in :doc:`euclidean_clustering`:

.. literalinclude:: ../../../examples/example_3_supervision.py
   :language: python
   :start-at: import climclusterpy
   :end-before: # Labels 1

Step 2: compute the climate zones
---------------------------------

The Köppen–Geiger classification assigns a climate zone from the 12 monthly mean
temperatures (°C) and precipitation sums (mm per month) of a cell, for example ``Cfa``
(temperate, no dry season, hot summer) or ``BSk`` (cold steppe). The package follows the rules
of Peel et al. (2007), the definition that the maps of Beck et al. (2018, 2023) use.
:func:`~climclusterpy.features.summarize_climate_features` computes the monthly values, and
``compute_supervision("koppen_geiger", ...)`` the zones:

.. literalinclude:: ../../../examples/example_3_supervision.py
   :language: python
   :start-at: # Labels 1
   :end-before: # Labels 2

``zones.labels`` is a table with ``cell_id``, ``latitude``, ``longitude`` and the zone as a
number in ``cluster_label``; ``KG_LABELS`` turns the number into the usual letter code. The
script prints how many cells fall into each zone. The table is also saved as a CSV file in
``tutorial_output/labels``.

Versions before 0.7.0 used slightly different rules. ``koppen_rules="climclusterpy-0.6"``
reproduces them (:doc:`../howto/supervision`).

Step 3: group the cells by model output
---------------------------------------

:func:`~climclusterpy.write_example_model_output` writes invented output of an earlier model
run on the full grid: vegetation carbon and tree height.
:func:`~climclusterpy.features.build_trait_features_df` reads it into a table with one row per
cell, averaged over time. ``compute_supervision("output", ...)`` then groups the cells by
these two columns into ``supervision_granularity`` groups:

.. literalinclude:: ../../../examples/example_3_supervision.py
   :language: python
   :start-at: # Labels 2

The result
----------

.. code-block:: text

   cluster_label
   Cfa    34
   Cfb    12
   Dfb    11
   Csa     4
   BSk     2
   Dfa     1
   Name: count, dtype: int64
   cluster_label
   2    19
   4    18
   3    16
   1    11
   Name: count, dtype: int64
   Label files: tutorial_output/labels/koppen_geiger_labels_koppen_geiger.csv tutorial_output/labels/cluster_labels_output_4.csv

To use the classes, pass them to ``create_clusters`` (this needs the ``[lmnn]`` extra):

.. code-block:: python

   clusters = ccp.create_clusters(
       climate=example.climate,
       static=example.static,
       n_clusters=6,
       locally_weighted=True,
       supervision=zones,          # or groups, or the path of a saved label CSV
       output_dir="tutorial_output/clusters_by_my_labels",
   )

.. _tutorial3-script:

The whole script
----------------

.. literalinclude:: ../../../examples/example_3_supervision.py
   :language: python
   :caption: example_3_supervision.py

Next steps
----------

* Ecoregions from a shapefile as the third kind of class, and all options:
  :doc:`../howto/supervision`.
* Rebuild the full grid after the model run: :doc:`reconstruction`.
