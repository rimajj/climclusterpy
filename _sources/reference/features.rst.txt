Feature engineering
===================

.. py:module:: climclusterpy.features

These functions transform loaded climate and soil data into the interpretable feature
matrix that clustering uses: ecological summaries, then standardization, de-correlation and
PCA filtering. :doc:`../explanation/methods` gives the mathematics of each step.

.. note::

   The SPEI and potential-evapotranspiration diagnostics of
   :func:`~climclusterpy.features.summarize_climate_features` use ``pyet``, which is not part
   of either install. Add the ``[spei]`` extra (or ``[all]``) to install it. The rest of the
   feature pipeline needs no extra.

Ecological summaries
--------------------

.. autofunction:: climclusterpy.features.summarize_climate_features

.. autofunction:: climclusterpy.features.summarize_soil_features

.. autofunction:: climclusterpy.features.combine_features

.. autofunction:: climclusterpy.features.compute_kg_diagnostic_features

.. autofunction:: climclusterpy.features.compute_all_ecology_diagnostic_features

.. autodata:: climclusterpy.features.ECOLOGY_DIAGNOSTIC_FEATURES
   :no-value:

.. autofunction:: climclusterpy.features.encode_soil_code

.. autofunction:: climclusterpy.features.fit_categorical_encoder

.. autofunction:: climclusterpy.features.apply_categorical_encoder

.. autodata:: climclusterpy.features.DAYS_PER_MONTH
   :no-value:

Vegetation-model traits
-----------------------

.. autofunction:: climclusterpy.features.build_trait_features_df

Standardization & filtering
---------------------------

.. autofunction:: climclusterpy.features.standardize_features

.. autofunction:: climclusterpy.features.remove_correlated_features

.. autofunction:: climclusterpy.features.diagnostic_pca_filter

.. autofunction:: climclusterpy.features.apply_block_pca_compression

.. autofunction:: climclusterpy.features.fit_block_pca

.. autofunction:: climclusterpy.features.apply_block_pca
