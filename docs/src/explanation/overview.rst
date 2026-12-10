Overview
========

``climclusterpy`` groups the cells of a model grid by their climate and static fields, so
that you need to run the model on only some cells of each group. It does not depend on a
particular model. The input is any set of named climate fields and static fields, and the
LPJmL-FIT file layout is one supported format among others.

The workflow below runs in :func:`~climclusterpy.create_clusters` (steps 1 to 7) and
:func:`~climclusterpy.reconstruct_original_grid` (step 9). Each step is also available as a
function, and the :doc:`../reference/api` lists them. :doc:`methods` describes every step.

.. _workflow:

Workflow
--------

1. Loading (:mod:`climclusterpy.data`). The package opens the input lazily in chunks,
   standardizes its coordinates and records which cells are valid in a registry.
2. Features (:mod:`climclusterpy.features`). Each cell is described by summaries of its
   climate (annual means and variability, the 12 monthly means, Köppen–Geiger diagnostics)
   and its static fields. The package standardizes the features and filters them for
   correlation and low contribution (:doc:`../howto/features`).
3. Supervision (:mod:`climclusterpy.supervision`), only for a learned distance. Each cell
   receives a class: a Köppen–Geiger zone computed from the climate, an ecoregion, or a
   class built from the model's own output.
4. Distance. The Euclidean distance between feature vectors (``locally_weighted=False``),
   or a distance learned from the supervision classes by large-margin nearest-neighbour
   learning (``locally_weighted=True``, :mod:`climclusterpy.clustering.lmnn`).
5. Clustering (:mod:`climclusterpy.clustering`). Agglomerative hierarchical clustering
   under that distance, with the dendrogram cut into *K* groups.
6. Cell selection (:mod:`climclusterpy.timeseries`). The package chooses the cells the model
   will simulate in each group, as set by the argument ``cell_selection`` (:doc:`../howto/cell_selection`).
7. Reduced grid (:mod:`climclusterpy.grid`). The package writes the selected cells as
   NetCDF input of their own, with two tables that map every original cell to its group.
8. You run the model on the reduced grid.
9. Reconstruction (:func:`~climclusterpy.reconstruct_original_grid`). Every original cell
   receives the output simulated for its group.

:doc:`limits` lists what a run on a reduced grid cannot represent: fluxes between cells,
land use and other properties that were not used for the grouping, and models with random
processes.

The separate ``climclusterpy-research`` repository holds evaluation metrics and diagnostics
(agreement with reference classes, cluster maps, feature-importance plots). It calls this
package's public interface.

Package layout
--------------

.. code-block:: text

   climclusterpy/
   ├── __init__.py    # the public surface
   ├── api/           # the public functions, one module per step
   ├── cli.py         # the `climclu` command, mirroring the public functions
   ├── data/          # loading, coordinates, cell registry
   ├── features/      # climate and soil summaries, filtering
   ├── supervision/   # class labels: Köppen–Geiger, ecoregions, model traits
   ├── clustering/    # hierarchical clustering; lmnn/ metric learning
   ├── timeseries/    # per-group mean, selected-cell and distributed extraction
   ├── grid/          # reduced grid and reconstruction
   ├── io/            # NetCDF reading and writing; LPJmL CLM conversion
   ├── preprocessing/ # coordinate alignment, region masking
   └── viz/           # plotting helpers

Each of these packages lists its public names in ``__all__``. The modules inside them are
internal.

References
----------

* Weinberger, K. Q., & Saul, L. K. (2009). Distance metric learning for large margin nearest neighbor classification. *Journal of Machine Learning Research*, 10, 207-244.
* Dinerstein, E., Olson, D., Joshi, A., et al. (2017). An ecoregion-based approach to protecting half the terrestrial realm. *BioScience*, 67(6), 534-545.
* Peel, M. C., Finlayson, B. L., & McMahon, T. A. (2007). Updated world map of the Köppen–Geiger climate classification. *Hydrology and Earth System Sciences*, 11, 1633-1644.
* Beck, H. E., Zimmermann, N. E., McVicar, T. R., Vergopolan, N., Berg, A., & Wood, E. F. (2018). Present and future Köppen–Geiger climate classification maps at 1-km resolution. *Scientific Data*, 5, 180214.
* Beck, H. E., McVicar, T. R., Vergopolan, N., Berg, A., Lutsko, N. J., Dufour, A., Zeng, Z., Jiang, X., van Dijk, A. I. J. M., & Miralles, D. G. (2023). High-resolution (1 km) Köppen–Geiger maps for 1901–2099 based on constrained CMIP6 projections. *Scientific Data*, 10, 724.
