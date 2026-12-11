Clustering & metric learning
============================

.. py:module:: climclusterpy.clustering

This page documents the clustering primitives that :func:`~climclusterpy.cluster_matrix`
builds on. For ordinary use, call the top-level functions; the primitives give finer
control. The supervision-label generators are on :doc:`supervision`.

Hierarchical clustering
-----------------------

.. autofunction:: climclusterpy.clustering.compute_dendrogram

.. autofunction:: climclusterpy.clustering.perform_hierarchical_clustering

.. autofunction:: climclusterpy.clustering.stack_feature_arrays

.. autofunction:: climclusterpy.clustering.process_cluster_labels

LMNN metric learning
--------------------

.. py:module:: climclusterpy.clustering.lmnn

.. note::

   Every LMNN mode needs ``torch``, through the ``[lmnn]`` extra. See
   :doc:`../install`. Importing ``climclusterpy.clustering.lmnn`` does not import
   it, and a mode loads it when it trains.

.. autofunction:: climclusterpy.clustering.lmnn.run_lmnn_clustering

.. autoclass:: climclusterpy.clustering.lmnn.LmnnClusteringResult
   :members:

.. autofunction:: climclusterpy.clustering.lmnn.train_lmnn

.. autofunction:: climclusterpy.clustering.lmnn.transform_features

.. autofunction:: climclusterpy.clustering.lmnn.compute_mahalanobis_distances

.. autofunction:: climclusterpy.clustering.lmnn.compute_feature_importance

.. autoclass:: climclusterpy.clustering.lmnn.LDAMetricLearner
   :no-members:

The per-cell trainer and its distance matrices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These functions sit behind the per-cell modes and are useful if you tune or extend them.
They need ``torch`` and load on first use:

* ``train_local_mahalanobis_lmnn``: the per-cell trainer behind ``lmnn_mode="lowrank"`` and
  ``"diagonal"`` (its ``metric_type`` argument);
* ``compute_distance_matrix_local`` and ``compute_local_mahalanobis_distance_matrix``: the
  n × n distance matrix under a trained diagonal or low-rank network.

Their docstrings are the reference. For example, run ``help(climclusterpy.clustering.lmnn.train_local_mahalanobis_lmnn)``.
