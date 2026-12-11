Build an LMNN supervision signal
================================

LMNN clustering learns its metric from a class label for each cell.
:func:`~climclusterpy.compute_supervision` builds that signal from one of three sources and
returns a :class:`~climclusterpy.SupervisionResult`. You pass its ``.y`` (raw labels) or
``.encoded_y`` (contiguous integers) to :func:`~climclusterpy.cluster_matrix`. Either works:
the LMNN pipeline encodes the labels itself for the per-cell modes, and the ``"global"``
mode accepts arbitrary label values.

.. code-block:: python

   sup = compute_supervision("koppen_geiger", features=monthly_climatology)
   sup.kind          # "koppen_geiger"
   sup.n_classes     # number of distinct classes
   sup.labels        # DataFrame: cell_id, latitude, longitude, cluster_label
   sup.labels_csv    # path to the labels CSV the generator wrote
   sup.y             # raw label values, shape (n_cells,)
   sup.encoded_y     # 0..n_classes-1, aligned

From climate: Köppen–Geiger
---------------------------

The package computes these classes from a monthly-climatology feature table and needs no
optional extras. ``features`` must carry ``cell_id``, ``latitude``, ``longitude`` and the 12 monthly columns
``tas_month_01``…``tas_month_12`` (°C) and ``pr_month_01``…``pr_month_12`` (mm/month).

.. code-block:: python

   from climclusterpy import compute_supervision

   sup = compute_supervision(
       "koppen_geiger",
       features=monthly_climatology,
       cold_threshold=0.0,       # C/D boundary (0.0 or -3.0)
       output_dir="out/",         # optional; a temp dir is used if omitted
   )

The classes follow Peel et al. (2007) as used by Beck et al. (2018, 2023) for the current
standard maps; :doc:`../explanation/methods` lists the rules. Labels of 0.6 and earlier, whose
rules differ in six points, are reproduced with ``koppen_rules="climclusterpy-0.6"``.

From model output: traits
-------------------------

This source groups cells by the output of an earlier model run on the full grid, for example
vegetation carbon (``vegc``) or tree height (``height``). Any per-cell output works; the
package calls these columns *traits*. Pass the trait
columns as ``continuous_cols`` (plus an optional ``categorical_col`` such as a dominant
type), the parallel ``cell_ids``, ``latitudes`` and ``longitudes`` arrays, and ``supervision_granularity`` (the number of classes; formerly ``n_clusters``).

.. code-block:: python

   sup = compute_supervision(
       "output",
       features=traits,
       cell_ids=traits["cell_id"].to_numpy(),
       latitudes=traits["latitude"].to_numpy(),
       longitudes=traits["longitude"].to_numpy(),
       continuous_cols=["vegc", "height"],
       categorical_col=None,          # e.g. "dominant_type"
       supervision_granularity=20,
       supervision_linkage="complete",  # the default, as in the published results
   )

From a shapefile: Ecoregions2017
--------------------------------

This source assigns each cell to a WWF Ecoregions2017 polygon by a spatial join. It needs
the ``[ecoregions]`` extra (GeoPandas) and a :class:`~climclusterpy.data.DataRegistry` that
describes the grid.

.. code-block:: python

   sup = compute_supervision(
       "ecoregions",
       registry=registry,
       ecoregions_shapefile="Ecoregions2017/Ecoregions2017.shp",
       ecoregion_id_column="ECO_ID",
   )

Ecoregions with only a few cells on your grid make poor training classes, because metric
learning draws several same-class neighbours for every cell. By default, the package
therefore merges every ecoregion with fewer than 10 cells into the nearest larger one. It
prefers a region of the same biome and realm within 1,500 km, then one of the same realm,
then any. Only a region with nothing large within 1,500 km (a remote island) is merged
further away. On the global half-degree land grid
this turns the 815 Ecoregions2017 regions present into 623 classes. ``ecoregion_min_cells=`` changes the minimum (``0`` keeps one class per ecoregion). The
package writes the merges, with the distance and the rule that chose each target, to
``ecoregion_merges_min<n>.csv`` beside the labels. The preference for biome and realm uses
the ``BIOME_NUM`` and ``REALM`` columns of the shapefile. With a shapefile that lacks them,
distance alone decides.
:func:`~climclusterpy.create_regions`, which uses the map itself as the regions, does not merge
unless you pass ``ecoregion_min_cells``. A cell centre on the border of two ecoregions, or
equally near two when no polygon covers it, gets the lower id, with a warning.

Without the extra, the call raises an ``ImportError`` that names ``[ecoregions]``. You can
get ``registry`` with ``DataRegistry.load("<output_dir>/original_grid.nc")`` from a finished
run, as ``clusters.registry`` from a :func:`~climclusterpy.create_clusters` result, or from
what defines your cells: ``DataRegistry.from_mask("land.nc")``,
``DataRegistry.from_cell_list("gridlist.csv")``, or for the LPJmL-FIT layout
``DataRegistry.from_soil_code("soil_code.nc")``.

Use the signal
--------------

.. code-block:: python

   from climclusterpy import cluster_matrix

   result = cluster_matrix(X, n_clusters=7, locally_weighted=True, supervision=sup, lmnn_mode="global")

The labels must be aligned row by row with the feature matrix ``X``. A length mismatch
raises a ``ValueError``.

In one call
-----------

With ``supervision=``, :func:`~climclusterpy.create_clusters` builds the signal itself:

.. code-block:: python

   from climclusterpy import create_clusters

   # climate zones computed from the climate input, no extra data
   create_clusters(input_dir, n_clusters=2000, locally_weighted=True, supervision="koppen_geiger")

   # ecoregion polygons: needs a shapefile and the [ecoregions] extra, no model output
   create_clusters(
       input_dir, n_clusters=2000, locally_weighted=True,
       supervision="ecoregions", ecoregions_shapefile="Ecoregions2017/Ecoregions2017.shp",
   )

   # model-output traits: need the model output in supervision_data
   create_clusters(
       input_dir, n_clusters=2000, locally_weighted=True,
       supervision="biomass", supervision_data="/data/model_output/trait_grids",
   )

If you omit it, ``supervision`` is Köppen–Geiger without ``supervision_data``. With
``supervision_data`` it is four outputs of the vegetation model LPJmL-FIT: specific leaf area
(``sla``), wood density (``wooddens``), tree height (``height``) and vegetation carbon
(``biomass``). For another model, name its own output variables in ``supervision``.

Saved results are reused only for the same inputs
-------------------------------------------------

The trait dendrogram and the ecoregion assignment are slow to build, so the package saves
them in ``output_dir`` and reads them back on the next call. It reads them back only when
the inputs match the ones that produced them (the trait matrix and linkage; the grid,
shapefile and id column) and computes anything else afresh. ``overwrite=True`` rebuilds
regardless.
