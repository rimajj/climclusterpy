Choose the features
===================

Every cell is described by a feature vector before it is clustered. The vector is built the
same way for Euclidean and for learned distances. :func:`~climclusterpy.create_clusters`
builds it from the climate and static input, standardizes it and removes redundant
features. This page lists what goes in, what the package removes, what happens when an input
is missing, and how to use a different set. The paper describes the vector as monthly climate
and static properties (appendix "Definitions, tolerances and configuration").

What is computed
----------------

Climate variables
~~~~~~~~~~~~~~~~~

``climate_variables`` selects the climate variables. The default is ``tas``
(temperature), ``pr`` (precipitation), ``rsds`` and ``rlds`` (short- and long-wave
radiation) and, only when the input has a humidity field, ``hurs``. With the generic input
(``climate={name: path}``) the default is every declared climate field. A field is
recognised as one of the five variables above by its name or its variable's name (for
example ``temperature``, ``tas`` and ``t2m`` all give ``tas``; :doc:`inputs` lists the recognised names). The package computes ``"spei"`` only when you name it.

Fixed summaries of the known variables, with the column names:

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Variable
     - Columns
   * - ``tas``
     - ``tas_mean_annual``, ``tas_std``, ``tas_range`` (maximum minus minimum), ``tas_seasonality``
       (standard deviation of the 12 monthly means), ``tas_month_01`` … ``tas_month_12``
   * - ``pr``
     - ``pr_mean_annual``, ``pr_cv_monthly``, ``pr_wetdays_freq`` (share of time steps with
       more than 1 mm), ``pr_max_monthly``, ``pr_month_01`` … ``pr_month_12`` (mm/month)
   * - ``rsds``, ``rlds``
     - ``<v>_mean_annual``, ``<v>_std``, ``<v>_seasonal_amplitude`` (maximum minus minimum)
   * - ``hurs``
     - ``hurs_mean_annual``, ``hurs_std``, ``hurs_dry_min`` (minimum)
   * - ``spei``
     - ``spei_3_mean``, ``spei_3_std``, ``spei_6_mean``, ``spei_6_std``, ``spei_12_mean``,
       ``spei_12_std`` (needs ``tas``, ``pr``, ``rsds`` with a dated daily or monthly time
       axis, and the ``[spei]`` extra, ``pyet``). One gamma distribution per cell over all
       months, after shifting the water balance by its minimum; the
       Methods page gives the steps

The ``_month_NN`` columns are the monthly climatology: the mean over all years of each
calendar month, from monthly data or from daily data with dates.

Köppen–Geiger diagnostics
~~~~~~~~~~~~~~~~~~~~~~~~~

When ``tas`` and ``pr`` both have their 12 monthly columns, the package adds eight further
columns: ``kg_diag_T_cold``, ``kg_diag_T_warm``,
``kg_diag_P_dry_min``, ``kg_diag_P_wet_max``, ``kg_diag_P_dry_summer``,
``kg_diag_P_dry_winter``, ``kg_diag_P_seasonality_ratio`` and ``kg_diag_aridity_index``.
They hold the quantities of the Köppen–Geiger rules as continuous values.

Other climate variables
~~~~~~~~~~~~~~~~~~~~~~~

A generic field that is none of the five gets ``<name>_mean_annual``
and ``<name>_std`` and, when a monthly climatology can be built (at least 12 time steps; daily
data with dates, or monthly data covering whole years), ``<name>_seasonality`` (standard
deviation of the 12 monthly values) and ``<name>_month_01`` … ``<name>_month_12``. With
``ClimateField(path, aggregation="sum")`` the annual column is ``<name>_sum_annual`` and
daily values are summed to months; the default is the mean. A climate field must have a time axis:
``check_inputs`` reports one without as a problem ("climate inputs must be time series"). A static
field (``static=``) has no time axis and is not summarised this way. The values stay in the field's own units, because the package does not convert units for these fields.

Static fields
~~~~~~~~~~~~~

A continuous field gives one column under its own name. A categorical field is one-hot
encoded into one 0/1 column ``<name>_<value>`` per class, so that class 5 is not "more" than
class 2. With ``static={name: (path, kind)}``, the kind is the one you give. For the
LPJmL-FIT layout the fields are ``soil_depth`` (continuous) and ``soil_code`` (categorical).

Filtering
---------

After the package builds the columns, three steps remove what carries no independent
information (``correlation_threshold``, ``pca_variance_threshold`` and
``pca_contrib_threshold`` of :func:`~climclusterpy.create_clusters`):

1. Standardization: the package scales every column to mean 0 and standard deviation 1 across
   cells, so units do not matter (apart from the thresholds of the Köppen–Geiger classes).
2. Correlation filter: where two columns have a Spearman correlation with absolute value
   above ``correlation_threshold`` (default 0.9), the package removes the one with the larger mean absolute
   correlation to all others.
3. PCA filter: a principal component analysis of the remaining columns finds the fewest
   components that explain ``pca_variance_threshold`` of the variance (default 0.95). The
   package removes a column whose normalized loading on these components is below
   ``pca_contrib_threshold`` (default 0.01). It does not project the data, so the columns keep
   their meaning.

Columns whose names start with ``tas_month_``, ``pr_month_``, ``kg_diag_``, ``soil_`` or
``eco_diag_`` are protected: they skip steps 2 and 3 and are always kept. The package filters
a static field with another name (for example ``elevation``) and the monthly columns of other
variables like the rest.

The final set therefore depends on the data. You can read it from the result:

.. code-block:: python

   clusters = create_clusters(climate={...}, static={...}, n_clusters=500)
   clusters.feature_columns       # names of the columns clustered on
   clusters.features              # cell_id, latitude, longitude + those columns (standardized)

With the four variables ``tas``, ``pr``, ``rsds`` and ``rlds`` and a soil code, the 24 monthly
columns, the 8 ``kg_diag_`` columns and the soil columns are always present; the other
summaries are present unless a filter removed them. The paper's global feature set of 25
columns compresses the monthly columns by principal components, which
:func:`~climclusterpy.create_clusters` does not do. Its 24-monthly-column set corresponds to
what ``create_clusters`` builds (the compression is described below).

Three feature options
---------------------

Three arguments of :func:`~climclusterpy.create_clusters` and
:func:`~climclusterpy.create_regions` change the feature table. Two defaults changed after
version 0.7.0; the old behaviour stays available by passing the old value.

``onehot_scaling``
   How the 0/1 columns of a categorical field (for example the soil type) are scaled.
   ``"zscore"`` (default, unchanged) standardizes them like every other column, so a rare
   class gets large values and splits off first. ``"none"`` keeps 0 and 1. ``"block"``
   scales each field so that it weighs as much as one standardized feature.
``aridity_index``
   ``"peel2007"`` (default) computes ``kg_diag_aridity_index`` with the dryness threshold of
   the climate-zone rules in mm. ``"climclusterpy-0.6"`` is the formula of 0.7.0 and earlier,
   which subtracts the threshold in cm from precipitation in mm, so the column is nearly a
   copy of annual precipitation.
``correlation_ignores_constant``
   ``True`` (default): a column with the same value in every cell does not disturb the
   correlation filter. ``False`` is the rule of 0.7.0 and earlier: such a column makes the
   filter drop the later column of each correlated pair, whatever its correlations.

To reproduce the features of 0.7.0 and earlier (the published results), pass
``aridity_index="climclusterpy-0.6", correlation_ignores_constant=False`` (command line:
``--aridity-index climclusterpy-0.6 --correlation-keeps-constant``).

A metric saved by :func:`~climclusterpy.create_clusters` records these options. Applying it
(``learned_metric=``) to features built with other options is an error that names the
options to pass. A metric saved by 0.7.0 or earlier records nothing; if the features contain
``kg_diag_aridity_index`` and are built with the new defaults, a warning says how to rebuild
them the old way. A table from :func:`climclusterpy.features.build_feature_table` keeps the
options in ``features.attrs["feature_options"]``, which :func:`~climclusterpy.cluster_matrix`
checks against a saved metric; a table read back from a CSV file carries no such record.

Missing inputs
--------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Situation
     - What happens
   * - No humidity field, default ``climate_variables``
     - ``hurs`` is left out without a message.
   * - ``climate_variables`` names ``"hurs"`` and there is no humidity field
     - ``ValueError``.
   * - ``climate_variables`` names a variable that is not known (LPJmL layout: other than
       ``tas``, ``pr``, ``rsds``, ``rlds``, ``hurs``, ``spei``) or, for a generic input, not
       declared
     - ``ValueError`` listing the valid names.
   * - ``"spei"`` requested, ``pyet`` not installed
     - ``ImportError`` naming ``pyet`` and the ``[spei]`` extra.
   * - ``"spei"`` requested, but ``tas``, ``pr`` or ``rsds`` is missing
     - ``ValueError`` naming the missing fields, before any feature is computed.
   * - ``tas`` or ``pr`` missing, or the monthly series is not whole years (undated monthly data)
     - The ``kg_diag_`` columns are left out (logged); a monthly series that is not whole years
       also loses its ``_month_NN`` columns, with a ``UserWarning``. Dated monthly data that leaves out a calendar month raises a ``ValueError``. Supervision by
       ``"koppen_geiger"`` needs the monthly columns.
   * - A static field named in the summary is not in the input
     - It is left out; a warning is logged. (With ``static=`` every declared field is loaded,
       so this only concerns the LPJmL layout.)
   * - A climate series with values at some time steps and none at others, or with none at
       all, in a land cell
     - ``ValueError`` naming the field and the cells; nothing is filled in.
   * - A categorical static field with no value in a cell to cluster
     - ``ValueError`` naming the field and a few coordinates.
   * - The filters remove every column
     - ``ValueError`` suggesting looser thresholds.

``check_inputs`` reports several of these before a run (:doc:`inputs`).

Use a different set
-------------------

Other climate variables or thresholds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following call changes the variables and the thresholds:

.. code-block:: python

   clusters = create_clusters(
       climate={"temperature": "tas.nc", "precipitation": "pr.nc", "wind": "sfcwind.nc"},
       static={"soil": ("soil.nc", "categorical"), "elevation": ("dem.nc", "continuous")},
       climate_variables=["tas", "pr", "wind"],   # leave out radiation; "spei" only if named
       correlation_threshold=0.95,                # keep more correlated columns
       pca_variance_threshold=0.99,
       pca_contrib_threshold=0.0,                 # 0 turns the PCA filter off
       n_clusters=500,
   )

The package checks ``climate_variables``: use the logical names (``tas``) or, for a generic
input, the field names you declared. To drop a static field, do not declare it. You set its
kind (continuous or categorical) in ``static=``. To switch a filter off, set
``correlation_threshold=1`` or ``pca_contrib_threshold=0``.

A fully custom feature table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``create_clusters`` builds its own table. To choose every column, build the table with the
public building blocks and pass it to :func:`~climclusterpy.cluster_matrix`, which returns
the labels of the cells:

.. code-block:: python

   from climclusterpy import cluster_matrix
   from climclusterpy.data import DataPaths, load_climate_and_soil_data
   from climclusterpy.features import (
       combine_features, standardize_features,
       summarize_climate_features, summarize_soil_features,
   )

   datasets, registry = load_climate_and_soil_data(DataPaths(...))
   climate = summarize_climate_features(datasets, registry, variables=["tas", "pr"])
   static = summarize_soil_features(datasets, registry, soil_vars=["soil_depth"])
   table = combine_features(climate, static)

   cols = ["tas_mean_annual", "tas_seasonality", "pr_mean_annual",
           "pr_cv_monthly", "kg_diag_aridity_index", "soil_depth"]
   table, _ = standardize_features(table, cols)
   result = cluster_matrix(table, n_clusters=500, feature_columns=cols)
   result.to_frame()          # cell_id, latitude, longitude, cluster_label

``cluster_matrix`` standardizes only with ``standardize=True`` (default ``False``), so
standardize the columns first or pass that argument. Without ``feature_columns``, it uses
every numeric column of a DataFrame that is not ``cell_id``, ``latitude``, ``longitude``,
``lat``, ``lon``, ``ecoregion_id`` or ``cluster_label``. A learned distance works on such a
table too:
``cluster_matrix(table, n_clusters=500, feature_columns=cols, locally_weighted=True,
supervision=sup)`` with ``sup`` from :func:`~climclusterpy.compute_supervision`, aligned
row for row with the table (:doc:`clustering`).

``cluster_matrix`` writes no reduced grid. To get one from your labels, pass them to
:func:`~climclusterpy.create_regions` as a label table (columns ``cell_id`` and
``cluster_label``). It builds the grid and, with ``cell_selection="medoid"`` or
``"centroid"``, computes the selected cells from its own default feature table. ``"random"``
and ``"distributed"`` need no features (:doc:`cell_selection`).

Compressing the monthly columns
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~climclusterpy.features.apply_block_pca_compression` replaces the 12 ``tas_month_``
and the 12 ``pr_month_`` columns by whitened principal components (``tas_month_PC1`` ...), as
in the paper's global feature set. Apply it to the table above before ``cluster_matrix``.
:func:`~climclusterpy.features.compute_all_ecology_diagnostic_features` adds thirteen
``eco_diag_`` columns (vapour pressure deficit, growing-degree days, water balance, dry
spells) from the monthly columns. ``create_clusters`` applies neither.

To compress a second table (for example a future period) with the same components, fit them
once with :func:`~climclusterpy.features.fit_block_pca` and apply them to each table with
:func:`~climclusterpy.features.apply_block_pca`. :func:`~climclusterpy.features.fit_categorical_encoder`
and :func:`~climclusterpy.features.apply_categorical_encoder` do the same for the 0/1 columns
of a categorical field, so that both tables get the same columns. ``apply`` refuses a table
whose columns, field or classes differ from the fitted ones.
