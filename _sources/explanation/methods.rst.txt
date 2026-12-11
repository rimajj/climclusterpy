Methods
=======

This page describes the algorithms and data transformations that ``climclusterpy``
implements, in the order in which a run applies them. It ends with the reduced grid and the
check that a reconstruction is correct.

Data acquisition and preprocessing
----------------------------------

Climate and static-field loading
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The package reads NetCDF input with :mod:`climclusterpy.data.loader` (the fixed LPJmL-FIT file layout)
and :mod:`climclusterpy.data.generic_input` (any named climate and static fields). Both
share the characteristics below, and both align every field to one grid that the land mask
or cell list defines.

Chunked processing:

The package loads climate datasets with Dask in chunks of configurable size (default 500 time steps):

.. code-block:: python

   ds = xr.open_dataset(path, chunks={"time": 500})

Chunking allows:

* parallel computation across chunks,
* memory-efficient processing of large datasets (>10 GB) and
* lazy evaluation of array operations.

Memory optimization:

The package converts all float64 data variables to float32:

.. math::

   \text{Memory}_{\text{optimized}} = 0.5 \times \text{Memory}_{\text{original}}

This conversion keeps 7 significant digits, which is enough for climate data, and halves memory consumption.

Coordinate standardization:

The package processes latitude and longitude coordinates in three steps:

1. It renames them to the standard names ``latitude`` and ``longitude``.
2. It rounds them to 5 decimal places (:math:`10^{-5}` degrees ≈ 1.1 m spatial resolution).
3. It validates grid compatibility across datasets.

The two input routes find variables differently.

The LPJmL-FIT layout (:class:`~climclusterpy.data.DataPaths`) looks for each of its fixed
fields in the file under these names, ignoring case. A file with a single data variable is
used whatever the variable is called, unless its name is that of another field (two paths may
be swapped), which is an error:

.. code-block:: text

   precipitation: tpr, pr, precip, precipitation_flux, tp
   temperature: TMean, tmean, tas, t2m, temp
   short-wave radiation: SWR, rsds, SWdown, swdown
   long-wave radiation: LWR, rlds, LWdown, lwdown
   humidity: hurs, rh, humidity, relative_humidity
   soil code: soiltexture, soil_tex, soilcode
   soil depth: soildepth, soild, depth, soil_depth_m

With the generic input (``climate=``) every field is read under the name you give it
(or ``ClimateField(path, variable=...)``). A climate field is recognised as one of the five
variables the package has a recipe for when one of the names below is its whole name, or a
whole part of it between underscores, dots, dashes or spaces (``pr`` in ``pr_daily``),
ignoring case. The key, the variable's name and its name in the file are all tried. A name
that only contains the letters (``pressure``, ``tasmax``) does not match. Two fields that
claim the same role equally are an error. Any other field is summarised generically.

.. code-block:: text

   tas: tas, temperature, temp, t2m, tmean
   pr: pr, precip, precipitation, prec, tp, tpr
   rsds: rsds, short_wave, shortwave, rsd, swdown, swr
   rlds: rlds, long_wave, longwave, rld, lwdown, lwr
   hurs: hurs, humid, rh, relative_humidity

Grid compatibility validation:

The ``climclusterpy.data.coords.check_grid_compatibility()`` function checks spatial alignment:

.. math::

   \forall i,j: |\text{lat}^A_i - \text{lat}^B_i| < \epsilon \land |\text{lon}^A_j - \text{lon}^B_j| < \epsilon

where :math:`\epsilon = 10^{-5}` degrees, i.e. the coordinates must be identical after rounding
to 5 decimals. A climate input that is not on the grid of the land mask (or cell list, or
first field) raises an error and is not regridded, so regrid it before loading. Static fields
can sit on a slightly different grid, and the package then maps them onto the reference grid
by nearest neighbour and warns.

Data registry
~~~~~~~~~~~~~

The :class:`climclusterpy.data.DataRegistry` manages spatial grids and identifies valid cells.

Valid cell identification:

A boolean mask :math:`\mathbf{M} \in \{0,1\}^{n_{\text{lat}} \times n_{\text{lon}}}` identifies valid cells.
It is built from whatever defines the model's cells: a land-mask file (non-zero and not
missing), a list of cell coordinates, or, with neither, every cell where all fields have data.
For the LPJmL-FIT file layout the mask is the soil code:

.. math::

   M_{ij} = \begin{cases}
   1 & \text{if soil\_code}_{ij} \neq \text{sentinel} \land \neg \text{isnan}(\text{soil\_code}_{ij}) \\
   0 & \text{otherwise}
   \end{cases}

The package detects missing values in a mask file or soil code in this order:

1. NetCDF encoding attributes (``_FillValue``, ``missing_value``)
2. Common integer sentinels, when neither attribute is set: :math:`-9999, -999, 9999, -32768, -10^6`
3. NaN values in floating-point arrays

Flattening operation:

The :meth:`climclusterpy.data.DataRegistry.flatten_on_valid` method projects multi-dimensional arrays onto the 1D valid cell space:

.. math::

   \mathbf{X}_{\text{flat}} = \text{extract}(\mathbf{X}_{\text{grid}}, \mathbf{M}) \in \mathbb{R}^{n_{\text{valid}} \times n_{\text{time}}}

where :math:`n_{\text{valid}} = \sum_{i,j} M_{ij}`.

This operation reduces memory by dropping invalid cells (ocean, missing data), speeds up
computation by working on contiguous arrays, and keeps the spatial correspondence through the
registry's ID mapping.

Köppen–Geiger classes
---------------------

:func:`climclusterpy.supervision.classify_koppen_from_features` assigns each cell one of the
30 Köppen–Geiger classes from its monthly climatology (12 monthly mean temperatures in °C and
12 monthly precipitation totals in mm, averaged over the whole record that was given). Since
0.7.0 the rules are those of Peel et al. (2007, Table 1), which Beck et al. (2018, 2023) use
unchanged for the current standard maps. With MAT the annual mean temperature, MAP the annual
precipitation, :math:`T_\text{hot}` / :math:`T_\text{cold}` the warmest / coldest month,
:math:`T_\text{mon10}` the number of months above 10 °C, :math:`P_\text{dry}` the driest
month, and :math:`P_\text{sdry}`, :math:`P_\text{swet}`, :math:`P_\text{wdry}`,
:math:`P_\text{wwet}` the driest and wettest month of summer and winter:

* **B** (arid) takes precedence over every other class: B if MAP < 10 :math:`P_\text{th}`,
  BW if MAP < 5 :math:`P_\text{th}`, otherwise BS; h if MAT ≥ 18 °C, otherwise k.
  :math:`P_\text{th}` = 2 MAT if more than 70 % of MAP falls in winter, 2 MAT + 28 if more
  than 70 % falls in summer, otherwise 2 MAT + 14.
* **A**: :math:`T_\text{cold}` ≥ 18 °C. f if :math:`P_\text{dry}` ≥ 60 mm; m if not f and
  :math:`P_\text{dry}` ≥ 100 − MAP/25; w otherwise.
* **C**: :math:`T_\text{hot}` > 10 °C and 0 °C < :math:`T_\text{cold}` < 18 °C. **D**:
  :math:`T_\text{hot}` > 10 °C and :math:`T_\text{cold}` ≤ 0 °C (``cold_threshold`` moves
  this boundary, e.g. to −3 °C). **E**: :math:`T_\text{hot}` ≤ 10 °C; ET if
  :math:`T_\text{hot}` > 0 °C, EF otherwise.
* Second letter of C and D: s if :math:`P_\text{sdry}` < 40 mm and
  :math:`P_\text{sdry}` < :math:`P_\text{wwet}`/3; w if
  :math:`P_\text{wdry}` < :math:`P_\text{swet}`/10; f otherwise. When both s and w hold,
  s if more precipitation falls in winter than in summer, otherwise w (Beck et al. 2018).
* Third letter: a if :math:`T_\text{hot}` ≥ 22 °C; b if not a and
  :math:`T_\text{mon10}` ≥ 4; for D, d if neither a nor b and :math:`T_\text{cold}` < −38 °C;
  c otherwise.
* Summer and winter are the warmer and the colder of the half-years April–September and
  October–March, decided for each cell from its own temperatures.

A cell with missing monthly values is left out of the labels; a single missing month is
classified from the other eleven.

``koppen_rules="climclusterpy-0.6"`` (in :func:`~climclusterpy.create_clusters`,
:func:`~climclusterpy.create_regions` and :func:`~climclusterpy.compute_supervision`)
reproduces the rules of 0.6 and earlier. They differ from Peel et al. in six points: the dry
summer and dry winter of C compare the driest month with MAP/3 and MAP/10 instead of with the
wettest month of the other half-year; D used 30 mm and its own dry-season tests; when s and w
both held, C became w and D became s; E was assigned over B, so a cold arid cell became
tundra; d overrode a and b; summer was April–September in the northern and October–March in
the southern hemisphere; and a cell whose warmest month was exactly 10.0 °C got no class. On
the global half-degree grid (67,420 cells, GSWP3-W5E5 1901–2019) the two rule sets give
another class for 1,414 cells (2.1 %), another main class for 201.

Ecoregion assignment
--------------------

The :mod:`climclusterpy.supervision.ecoregions` module assigns grid cells to ecological regions through spatial intersection.

Spatial join algorithm:

Given:

* Ecoregion polygons :math:`\{P_1, P_2, \ldots, P_K\}` with identifiers :math:`\{e_1, e_2, \ldots, e_K\}`
* Grid cell points :math:`\{\mathbf{p}_1, \mathbf{p}_2, \ldots, \mathbf{p}_n\}` where :math:`\mathbf{p}_i = (\text{lat}_i, \text{lon}_i)`

The assignment function is:

.. math::

   \text{ecoregion}(\mathbf{p}_i) = \begin{cases}
   e_k & \text{if } \mathbf{p}_i \cap P_k \neq \emptyset \\
   e_{\text{nearest}(i)} & \text{otherwise, if within 2,000 km}
   \end{cases}

A cell whose centre lies in no polygon (on the global half-degree grid 9 % of the land cells,
mostly on coasts and islands) takes the nearest polygon, chosen in degrees; the great-circle
distance to it was 10 km in the median and at most 1,437 km. A cell farther than
``max_nearest_km`` (default 2,000 km) raises, because it means the shapefile does not cover the
grid. A shapefile without a coordinate system whose coordinates are not longitudes and
latitudes raises as well. Ecoregions with fewer cells than ``ecoregion_min_cells`` are then
merged into the nearest larger one of the same biome and realm (see
:func:`climclusterpy.supervision.merge_small_ecoregions`).

Coordinate normalization:

Longitude coordinates are normalized to :math:`[-180, 180)`:

.. math::

   \text{lon}_{\text{norm}} = ((\text{lon} + 180) \mod 360) - 180

This matches the convention of standard ecoregion shapefiles (e.g., Ecoregions2017 from Dinerstein et al., 2017).

Implementation:

The :func:`climclusterpy.supervision.assign_cells_to_ecoregions` function uses a vectorized GeoPandas spatial join:

.. code-block:: python

   matched = gpd.sjoin(
       points_gdf,
       ecoregions_gdf,
       how='left',
       predicate='intersects'
   )

The ``intersects`` predicate (rather than ``within``) includes cells that lie exactly on polygon boundaries, which maximizes spatial coverage.

Ecological feature summarization
--------------------------------

The :mod:`climclusterpy.features` module turns climate time series into interpretable ecological summary statistics. :doc:`../howto/features` lists the columns that :func:`~climclusterpy.create_clusters` builds and explains how to choose them. ``create_clusters`` does not apply the ecology diagnostics and the block PCA below; they are building blocks.

Temperature features
~~~~~~~~~~~~~~~~~~~~

For temperature time series :math:`\{T_1, T_2, \ldots, T_{n_t}\}`, ``climclusterpy.features.climate._summarize_temperature()`` computes the following statistics:

Annual mean:

.. math::

   \mu_T = \frac{1}{n_t} \sum_{t=1}^{n_t} T_t

Annual standard deviation:

.. math::

   \sigma_T = \sqrt{\frac{1}{n_t} \sum_{t=1}^{n_t} (T_t - \mu_T)^2}

Annual range:

.. math::

   R_T = \max_t(T_t) - \min_t(T_t)

Seasonality:

The monthly climatology averages each calendar month across all years:

.. math::

   \bar{T}_m = \frac{1}{n_y} \sum_{y=1}^{n_y} T_{y,m} \quad \text{for } m \in \{1, 2, \ldots, 12\}

Seasonality is the standard deviation of the monthly means:

.. math::

   S_T = \sqrt{\frac{1}{12} \sum_{m=1}^{12} (\bar{T}_m - \mu_T)^2}

It measures the amplitude of seasonal temperature variation.

Precipitation features
~~~~~~~~~~~~~~~~~~~~~~

For precipitation time series :math:`\{P_1, P_2, \ldots, P_{n_t}\}`, ``climclusterpy.features.climate._summarize_precipitation()`` computes:

Annual mean:

.. math::

   \mu_P = \frac{1}{n_t} \sum_{t=1}^{n_t} P_t

Coefficient of variation:

.. math::

   \text{CV}_P = \frac{\sigma_P}{\mu_P}

where :math:`\sigma_P` is the temporal standard deviation. CV measures relative precipitation variability.

Wet-Day frequency:

.. math::

   f_{\text{wet}} = \frac{1}{n_t} \sum_{t=1}^{n_t} \mathbb{1}(P_t > \theta)

where :math:`\theta = 1` mm is the wet-day threshold and :math:`\mathbb{1}(\cdot)` is the indicator function.

Maximum monthly precipitation:

.. math::

   P_{\max} = \max_{t \in \{1, \ldots, n_t\}} P_t

It captures extreme precipitation events.

Radiation features
~~~~~~~~~~~~~~~~~~

For shortwave (:math:`R_s`) and longwave (:math:`R_l`) radiation, ``climclusterpy.features.climate._summarize_radiation()`` computes:

.. math::

   \begin{align}
   \mu_R &= \frac{1}{n_t} \sum_{t=1}^{n_t} R_t \quad \text{(annual mean)} \\
   \sigma_R &= \sqrt{\frac{1}{n_t} \sum_{t=1}^{n_t} (R_t - \mu_R)^2} \quad \text{(annual std)} \\
   A_R &= \max_t(R_t) - \min_t(R_t) \quad \text{(seasonal amplitude)}
   \end{align}

Humidity features
~~~~~~~~~~~~~~~~~

For relative humidity :math:`\{H_1, H_2, \ldots, H_{n_t}\}`, ``climclusterpy.features.climate._summarize_humidity()`` computes:

.. math::

   \begin{align}
   \mu_H &= \frac{1}{n_t} \sum_{t=1}^{n_t} H_t \quad \text{(annual mean)} \\
   \sigma_H &= \sqrt{\frac{1}{n_t} \sum_{t=1}^{n_t} (H_t - \mu_H)^2} \quad \text{(annual std)} \\
   H_{\min} &= \min_t(H_t) \quad \text{(dry-season minimum)}
   \end{align}

SPEI features
~~~~~~~~~~~~~

Only when ``"spei"`` is requested (needs ``pyet``). Potential evapotranspiration follows
Priestley–Taylor (``pyet``) from mean temperature, net radiation taken as 0.77 times the
short-wave radiation, relative humidity if present, and elevation 0; for monthly input it is
multiplied by the days of each month. The water balance P − PET is summed per calendar month
and over moving windows of 3, 6 and 12 months. For each cell and window **one** gamma
distribution (location 0) is fitted to all window sums of the record, over every calendar
month together, after shifting the series by its minimum plus 0.01 when the minimum is 0 or
below; each sum is mapped to a standard normal value through the fitted CDF (clipped to
[0.001, 0.999]). The features are the time mean and standard deviation of that series,
``spei_<k>_mean`` and ``spei_<k>_std``. This differs from the usual SPEI (a log-logistic
fit per calendar month). Since each cell is standardized on its own record, the means are
near 0 and the standard deviations near 1 in every cell: the features describe the shape of
a cell's water-balance distribution, not how dry the cell is.

Static-field features
~~~~~~~~~~~~~~~~~~~~~

Every static field (soil, elevation, land cover, …) is declared ``"continuous"`` (kept as one
numeric feature) or ``"categorical"`` (an integer class code, one-hot encoded so all classes
are equally far apart). For the LPJmL-FIT layout,
:func:`climclusterpy.features.summarize_soil_features` extracts the soil depth as a continuous
feature and the soil code as a categorical one.

For a static field with a time dimension, the first time step is used, under the assumption of temporal invariance.

Köppen–Geiger diagnostic scalar features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Eight continuous KG-diagnostic scalar features are computed directly from the monthly climatologies and latitude by :func:`climclusterpy.features.compute_kg_diagnostic_features`, capturing the core rule quantities used by Köppen–Geiger classification:

* ``kg_diag_T_cold``, ``kg_diag_T_warm``: Coldest and warmest month temperature
* ``kg_diag_P_dry_min``, ``kg_diag_P_wet_max``: Driest and wettest month precipitation
* ``kg_diag_P_dry_summer``, ``kg_diag_P_dry_winter``: Hemisphere-aware dry-season precipitation minima
* ``kg_diag_P_seasonality_ratio``: Wettest-to-driest precipitation ratio, clipped to :math:`[1, 100]`
* ``kg_diag_aridity_index``: :math:`P_{\text{ann}} - 10\,P_{\text{th}}`, annual
  precipitation in mm minus the arid threshold of the climate-zone rules in mm (see
  "Köppen–Geiger classes"), so that negative values are arid (``aridity_index="peel2007"``,
  the default since 0.8.0). Versions up to 0.7.0 computed
  :math:`P_{\text{ann}} - (2 T_{\text{ann}} + 28)` with temperature in °C: the subtracted
  term is Köppen's arid threshold in cm, so that feature is nearly a copy of annual
  precipitation. It is reproduced with ``aridity_index="climclusterpy-0.6"``; the published
  feature tables and saved metrics were made with it.

These ``kg_diag_`` features are protected from removal in the filtering stages.

Ecology diagnostic features
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Thirteen ecophysiological features are computed from the monthly climatologies by :func:`climclusterpy.features.compute_all_ecology_diagnostic_features`, capturing water-balance characteristics and thermal thresholds relevant to vegetation dynamics. These ``eco_diag_`` features are protected from removal during correlation and PCA filtering stages.

The formulas below are those the code uses (0.7.0 corrected this page, which described
other ones; :func:`~climclusterpy.create_clusters` does not use these features).

Vapour pressure deficit (VPD):

Monthly VPD is computed from monthly temperature :math:`\bar{T}_m` and the **annual mean
specific humidity** :math:`q` (kg/kg), converted to relative humidity at a standard pressure of
101.325 kPa:

.. math::

   e_s(T) = 0.611 \exp\!\left(\frac{17.27\,T}{T + 237.3}\right)\ \text{[kPa]}, \qquad
   H_m = \min\!\left(100,\ \frac{100\, q \cdot 101.325}{0.622\, e_s(\bar{T}_m)}\right), \qquad
   \mathrm{VPD}_m = \max\!\big(0,\ e_s(\bar{T}_m)\,(1 - H_m / 100)\big)

* ``eco_diag_vpd_mean``: Annual mean :math:`\tfrac{1}{12}\sum_m \mathrm{VPD}_m`
* ``eco_diag_vpd_max_monthly``: :math:`\max_m \mathrm{VPD}_m`
* ``eco_diag_vpd_stress_months``: Count of months with :math:`\mathrm{VPD}_m > 1.0` kPa

Growing degree days (GDD), from monthly means without daily reconstruction:

.. math::

   \mathrm{GDD}_b = \sum_{m=1}^{12} \max(0,\;\bar{T}_m - b)\,\cdot\, n_{\mathrm{days},m}

* ``eco_diag_gdd_5``: Base :math:`b = 5\,°\text{C}`
* ``eco_diag_gdd_10``: Base :math:`b = 10\,°\text{C}`

Frost-free days, a linear ramp between −2.5 °C and +2.5 °C of the monthly mean:

.. math::

   F = \sum_{m=1}^{12} \operatorname{clip}\!\left(\frac{\bar{T}_m}{5} + 0.5,\ 0,\ 1\right)\,\cdot\, n_{\mathrm{days},m}

* ``eco_diag_frost_free_days``

Potential evapotranspiration and moisture balance:

Priestley–Taylor only, from the monthly temperature and the **annual mean** short-wave
radiation :math:`R_s` (W m\ :sup:`-2`): :math:`R_n = 0.77 \cdot 0.0864\, R_s` (MJ m\ :sup:`-2`
day\ :sup:`-1`), :math:`\mathrm{PET}_m = 1.26\, \frac{\Delta}{\Delta + \gamma}\, \frac{R_n}{2.45}\,
n_{\mathrm{days},m}` (mm per month), with :math:`\gamma = 0.066` kPa/°C and :math:`\Delta` the
slope of :math:`e_s` at :math:`\bar{T}_m`.

* ``eco_diag_pet_mean``: mean of :math:`\mathrm{PET}_m`, in **mm per month**
* ``eco_diag_p_pet_ratio``: annual precipitation over annual PET, clipped to [0.01, 10]
* ``eco_diag_water_deficit_months``: Count of months where :math:`\bar{P}_m < \mathrm{PET}_m`

Dry spells and intensity, from the wet-day fraction :math:`p` (share of time steps above
1 mm) under a geometric model of independent wet days, not from runs of months:

* ``eco_diag_dry_spell_max``: :math:`-\ln 365 / \ln(1 - p)` with :math:`1 - p` clipped to
  [0.01, 0.99], clipped to 1–365 days
* ``eco_diag_dry_spell_mean``: :math:`1 / \max(p, 0.01)`
* ``eco_diag_precip_intensity_wet_days``: mean daily precipitation divided by
  :math:`\max(p, 0.01)`
* ``eco_diag_precip_wettest_quarter_frac``: fraction of annual precipitation in the wettest
  three consecutive months (from the monthly totals)

Feature combination
~~~~~~~~~~~~~~~~~~~

:func:`climclusterpy.features.combine_features` merges climate and soil DataFrames through an inner join on ``cell_id``, ``latitude``, and ``longitude``, producing the raw feature matrix:

.. math::

   \mathbf{X}_{\text{raw}} \in \mathbb{R}^{n \times p}

where :math:`n` is the number of cells and :math:`p` is the total feature count (typically :math:`p \approx 20`–50 before filtering).

Feature standardization and filtering
-------------------------------------

Z-score standardization
~~~~~~~~~~~~~~~~~~~~~~~

:func:`climclusterpy.features.standardize_features` applies z-score transformation:

.. math::

   \mathbf{X}_{ij}^{\text{std}} = \frac{\mathbf{X}_{ij}^{\text{raw}} - \mu_j}{\sigma_j}

where:

.. math::

   \begin{align}
   \mu_j &= \frac{1}{n} \sum_{i=1}^n \mathbf{X}_{ij}^{\text{raw}} \\
   \sigma_j &= \sqrt{\frac{1}{n} \sum_{i=1}^n (\mathbf{X}_{ij}^{\text{raw}} - \mu_j)^2}
   \end{align}

This ensures:

* Zero mean: :math:`\mathbb{E}[\mathbf{X}_{:j}^{\text{std}}] = 0`
* Unit variance: :math:`\text{Var}(\mathbf{X}_{:j}^{\text{std}}) = 1`
* Comparability across features with disparate units

Correlation-based feature removal
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`climclusterpy.features.remove_correlated_features` eliminates highly correlated features to mitigate multicollinearity.

Correlation computation:

The package computes Spearman rank correlation coefficients for all feature pairs:

.. math::

   \rho_{jk} = \text{corr}_{\text{Spearman}}(\mathbf{X}_{:j}^{\text{std}}, \mathbf{X}_{:k}^{\text{std}})

The package uses Spearman instead of Pearson correlation because Spearman captures monotonic (not only linear) relationships and is less sensitive to outliers.

Iterative removal:

For each pair :math:`(j, k)` satisfying :math:`|\rho_{jk}| > \theta_{\text{corr}}` (default :math:`\theta_{\text{corr}} = 0.9`):

1. Compute mean absolute correlation for each feature:

   .. math::

      \bar{\rho}_j = \frac{1}{p-1} \sum_{k \neq j} |\rho_{jk}|

2. Remove the feature with higher :math:`\bar{\rho}`:

   .. math::

      \text{remove}(j) \text{ if } \bar{\rho}_j > \bar{\rho}_k

This greedy strategy keeps the features with lower overall correlation.

A feature with the same value in every cell has no defined correlation. The mean in step 1
leaves such undefined values out (``correlation_ignores_constant=True``, the default since
0.8.0). Versions up to 0.7.0 took the plain mean, which is then undefined for
every feature, so the comparison in step 2 was always false and the later feature of each pair
was removed whatever its correlations; ``correlation_ignores_constant=False`` reproduces this.
Without a constant feature both give the same result.

Columns whose names start with ``tas_month_``, ``pr_month_``, ``kg_diag_``, ``soil_`` or
``eco_diag_`` are protected and skip the correlation filter. A static field with another name
(for example ``elevation`` or a one-hot land-cover column) is filtered column by column like
the rest.

Block PCA compression of monthly profiles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`climclusterpy.features.apply_block_pca_compression` reduces redundancy in the 12-dimensional monthly climatology profiles while preserving seasonal structure.

A separate PCA is fit to the temperature-monthly block (``tas_month_01..12``) and the precipitation-monthly block (``pr_month_01..12``). For each block, the minimum number of components explaining at least 99% of within-block variance is retained. Raw monthly columns are dropped and replaced by whitened PC scores:

.. math::

   \tilde{z}_{ik} = \frac{z_{ik}}{\sqrt{\lambda_k^{\text{block}}}}

where :math:`z_{ik}` is the raw PCA score of cell :math:`i` on block-PC :math:`k` and :math:`\lambda_k^{\text{block}}` is the corresponding eigenvalue (explained variance). Whitening ensures that all PC scores have unit variance, consistent with the z-scored summary features, and prevents high-variance leading PCs from dominating the downstream LMNN metric.

The resulting features are named ``tas_month_PC1..N_T`` and ``pr_month_PC1..N_P``. Fitted PCA objects are cached to disk (``block_pca_tas.pkl``, ``block_pca_pr.pkl``) to ensure consistent reuse across runs: a file found there is applied to the new data, which is how features of a future scenario are projected through the PCA of the historical climate. Since 0.7.0 :func:`climclusterpy.features.fit_block_pca` and :func:`climclusterpy.features.apply_block_pca` make the two steps explicit; a saved PCA is refused for columns other than those it was fitted on. The soil encoder has the same pair, :func:`climclusterpy.features.fit_categorical_encoder` and :func:`climclusterpy.features.apply_categorical_encoder`, which refuses classes the fit has not seen.

PCA-based diagnostic filtering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`climclusterpy.features.diagnostic_pca_filter` uses PCA to identify low-contribution features without dimensionality reduction.

Algorithm:

1. Compute full PCA decomposition of :math:`\mathbf{X}^{\text{decorr}}`:

   .. math::

      \mathbf{X}^{\text{decorr}} = \sum_{i=1}^p \lambda_i \mathbf{u}_i \mathbf{v}_i^\top

   where :math:`\lambda_i` are eigenvalues (explained variances) and :math:`\mathbf{v}_i` are principal component loadings.

2. Determine minimum :math:`m` satisfying variance threshold :math:`\theta_{\text{var}} = 0.95`:

   .. math::

      m = \min \left\{ k : \sum_{i=1}^k \lambda_i \geq \theta_{\text{var}} \sum_{i=1}^p \lambda_i \right\}

3. For each original feature :math:`j`, compute total absolute contribution across the first :math:`m` components:

   .. math::

      C_j = \frac{1}{m} \sum_{i=1}^m |v_{ij}|

4. Normalize contributions:

   .. math::

      C_j^{\text{norm}} = \frac{C_j}{\sum_{k=1}^p C_k}

5. Remove features with :math:`C_j^{\text{norm}} < \theta_{\text{contrib}}` (default :math:`\theta_{\text{contrib}} = 0.01`).

This retains features substantially contributing to the dominant variance modes while eliminating redundant or low-information variables.

Output:

The final feature set :math:`\mathbf{X} \in \mathbb{R}^{n \times d}` (where :math:`d \ll p`) combines:

* Filtered climate features (correlation + PCA filtered)
* Protected columns (names starting with ``tas_month_``, ``pr_month_``, ``kg_diag_``, ``soil_`` or ``eco_diag_``), which the filters leave in; other static fields are filtered

Large margin nearest neighbor (LMNN) metric learning
----------------------------------------------------

The :mod:`climclusterpy.clustering` module learns a distance from a supervision signal in one of three modes (``lmnn_mode``): ``"global"``, and the per-cell ``"lowrank"`` and ``"diagonal"`` forms.

Global LMNN
~~~~~~~~~~~

:mod:`climclusterpy.clustering.lmnn` implements classic LMNN (Weinberger & Saul, 2009) with a single global Mahalanobis distance.

Mahalanobis distance:

The learned metric is defined by transformation matrix :math:`\mathbf{L} \in \mathbb{R}^{d' \times d}`:

.. math::

   D_M(\mathbf{x}_i, \mathbf{x}_j) = \sqrt{(\mathbf{x}_i - \mathbf{x}_j)^\top \mathbf{M} (\mathbf{x}_i - \mathbf{x}_j)}

where:

.. math::

   \mathbf{M} = \mathbf{L}^\top \mathbf{L} \in \mathbb{R}^{d \times d}

is the learned Mahalanobis matrix.

Optimization objective:

LMNN minimizes:

.. math::

   \mathcal{L}_{\text{LMNN}} = (1-\mu) \mathcal{L}_{\text{pull}} + \mu \mathcal{L}_{\text{margin}}

where:

.. math::

   \begin{align}
   \mathcal{L}_{\text{pull}} &= \sum_{i=1}^n \sum_{j \in \mathcal{T}_i} D_M^2(\mathbf{x}_i, \mathbf{x}_j) \\
   \mathcal{L}_{\text{margin}} &= \sum_{i=1}^n \sum_{j \in \mathcal{T}_i} \sum_{l \notin \mathcal{T}_i} \xi_{ijl}
   \end{align}

subject to:

.. math::

   D_M^2(\mathbf{x}_i, \mathbf{x}_l) - D_M^2(\mathbf{x}_i, \mathbf{x}_j) \geq 1 - \xi_{ijl}, \quad \xi_{ijl} \geq 0

Here:

* :math:`\mathcal{T}_i` = set of :math:`k` nearest same-ecoregion neighbors (target neighbors)
* :math:`l` indexes different-ecoregion cells (impostors)
* :math:`\mu \in [0,1]` balances pull vs. margin terms
* :math:`\xi_{ijl}` are slack variables for soft constraints

Interpretation:

* The pull term minimizes distances to same-ecoregion neighbors.
* The margin term enforces separation from different-ecoregion cells with margin = 1.

Feature importance:

Feature importance is extracted from the diagonal of :math:`\mathbf{M}`:

.. math::

   I_j = M_{jj}

with normalization:

.. math::

   I_j^{\text{norm}} = \frac{I_j}{\sum_{k=1}^d I_k}

Large values indicate features strongly influencing the learned metric.

Feature transformation:

:func:`climclusterpy.clustering.lmnn.transform_features` projects data into the learned metric space:

.. math::

   \mathbf{X}^{\text{LMNN}} = \mathbf{X} \mathbf{L}^\top

In this space, Euclidean distance equals the original Mahalanobis distance:

.. math::

   \|\mathbf{x}_i^{\text{LMNN}} - \mathbf{x}_j^{\text{LMNN}}\|_2 = D_M(\mathbf{x}_i, \mathbf{x}_j)

Per-cell metrics: low-rank and diagonal
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The global metric weights the features the same way everywhere. In the per-cell modes a small
network predicts the metric of each cell from that cell's features, so the weighting can differ
between regions. There are two forms of the per-cell metric, selected by ``lmnn_mode``; both are
trained by one trainer
(:func:`~climclusterpy.clustering.lmnn.train_local_mahalanobis_lmnn`) with one loss, and differ
only in what the network predicts and in how that is turned into a distance.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * -
     - ``lmnn_mode="lowrank"`` (default)
     - ``lmnn_mode="diagonal"``
   * - Network output per cell
     - a factor :math:`\mathbf{L}_i \in \mathbb{R}^{d \times r}`
     - weights :math:`\mathbf{w}_i \in \mathbb{R}^{d}`
   * - Metric of the cell
     - :math:`\mathbf{M}_i = \mathbf{L}_i \mathbf{L}_i^\top` (positive semi-definite)
     - :math:`\mathbf{M}_i = \mathrm{diag}(\mathbf{w}_i)`
   * - Interaction between features
     - yes, through the off-diagonal entries
     - no: the feature axes are only rescaled
   * - Rank
     - ``rank`` (default 16, at most :math:`d`)
     - none; ``rank`` is refused
   * - Regulariser
     - :math:`\lambda_{\text{reg}} \|\mathbf{M}_i - \mathbf{I}\|_F^2`
     - none; ``lambda_reg`` is refused

The weights of the diagonal form are positive (a softplus) and normalized to sum to one.

Distance: The distance between two cells uses the mean of their two metrics, which makes it
symmetric:

.. math::

   D^2(\mathbf{x}_i, \mathbf{x}_j) = \tfrac{1}{2}\left[(\mathbf{x}_i - \mathbf{x}_j)^\top \mathbf{M}_i (\mathbf{x}_i - \mathbf{x}_j)
   + (\mathbf{x}_i - \mathbf{x}_j)^\top \mathbf{M}_j (\mathbf{x}_i - \mathbf{x}_j)\right].

For the low-rank form this is computed as :math:`\tfrac12(\|\mathbf{L}_i^\top \mathbf{d}\|^2 + \|\mathbf{L}_j^\top \mathbf{d}\|^2)` with
:math:`\mathbf{d} = \mathbf{x}_i - \mathbf{x}_j`, so no :math:`d \times d` matrix is formed; for the
diagonal form it is :math:`\tfrac12 \sum_k (w_{ik} + w_{jk})\, d_k^2`.
:func:`~climclusterpy.clustering.lmnn.compute_local_mahalanobis_distance_matrix` and
:func:`~climclusterpy.clustering.lmnn.compute_distance_matrix_local` return the full
:math:`n \times n` matrix of the two forms.

Loss: For each anchor :math:`i`, the target neighbours :math:`\mathcal{T}_i` are its nearest
same-class cells under the current metric, and the impostors :math:`\mathcal{I}_i` are the cells
of other classes:

.. math::

   \mathcal{L} = (1-\alpha)\,\overline{D^2(i, j)}_{j \in \mathcal{T}_i}
   + \alpha\,\overline{\max\!\big(0,\; \Delta + D^2(i, j) - D^2(i, l)\big)}_{j \in \mathcal{T}_i,\, l \in \mathcal{I}_i}
   + \lambda_{\text{reg}}\,\mathcal{L}_{\text{reg}},

a pull term, a linear hinge on squared distances and, for the low-rank form only, the identity
regulariser. The loss is computed within batches of cells. The number of targets per anchor
grows with the size of its class:

.. math::

   k_i = \min\!\big(n_i,\; k_{\max},\; \max(k_{\min},\; \lfloor \beta\,(n_i + 1) \rfloor)\big),

with :math:`n_i` the number of other cells of the anchor's class in the batch and defaults
:math:`k_{\min} = 3`, :math:`k_{\max} = 15`, :math:`\beta = 0.005`. The margin is
:math:`\Delta = \texttt{delta\_scale}\sqrt{d / d_0}` with ``delta_scale`` 1 and :math:`d_0`
(``margin_d0``) equal to the number of features unless set; :math:`\alpha` is 0.7 and
:math:`\lambda_{\text{reg}}` is :math:`10^{-3}`. Classes with fewer than 20 cells are oversampled
with a small jitter so that they can supply targets. Training uses AdamW with early stopping on a
20 % validation split; ``seed`` fixes every random stream.

Training settings, as the code runs them: :func:`~climclusterpy.create_clusters` and
:func:`~climclusterpy.cluster_matrix` call :func:`~climclusterpy.clustering.lmnn.train_lmnn`,
whose own defaults apply and are passed on to the per-cell trainer: batch size 128, weight
decay :math:`10^{-4}`, patience 10 epochs, at most 100 epochs, learning rate
:math:`10^{-3}`, rank 16. The defaults of
:func:`~climclusterpy.clustering.lmnn.train_local_mahalanobis_lmnn` itself (batch 512,
weight decay :math:`10^{-3}`, patience 25) apply only when it is called directly. Any of
them can be set with ``lmnn_kwargs``. Three consequences of the batch-wise loss:

* Target neighbours and impostors are searched **within the batch**, not on the whole
  grid. With many classes, many anchors have no cell of their own class in the batch and
  contribute no pull term (for 213 classes of equal size, 59 % of the anchors at batch size
  128, 9 % at 512).
* Because :math:`n_i` counts same-class cells in the batch, :math:`\lfloor \beta (n_i + 1)
  \rfloor` exceeds :math:`k_{\min}` only from 799 such cells, which no batch of 128 or 512
  holds. In practice every anchor has :math:`k_{\min}` targets; :math:`k_{\max}` and
  :math:`\beta` have no effect at these batch sizes.
* The jittered copies of small classes are clipped to :math:`[-5, 5]` in standardized
  units, and the jitter uses its own fixed seed (42), independent of ``seed``.

These are the settings of the package, not those of the published studies, which passed
their own values (for example batch size 512, weight decay :math:`1.1 \times 10^{-3}`,
patience 15 to 25 for the first study; batch size 256, weight decay
:math:`2.3 \times 10^{-4}`, patience 25 and 5 to 22 targets for the metric deployed in the
second, trained with the research code's own trainer). Results that depend on these
settings should state them.

Networks: Both networks are multilayer perceptrons with ReLU and dropout. The low-rank
network (:class:`~climclusterpy.clustering.lmnn.local.LocalMahalanobisMLP`) has two hidden layers
of :math:`\lfloor d \cdot \texttt{hidden\_width\_factor} \rfloor` units (factor 2 by default) and an output of
:math:`d \cdot r` units. The diagonal network
(:class:`~climclusterpy.clustering.lmnn.local.LocalWeightNetwork`) has hidden layers of
:math:`\max(16, \mathrm{round}(d \cdot \texttt{hidden\_width\_factor}))` and half that, and an output of :math:`d` units.

Feature importance: The package returns the trained model (``return_model=True``); from it, the importance of feature :math:`j` can be read, for the low-rank form, as
the diagonal of the mean metric :math:`[\tfrac1n \sum_i \mathbf{M}_i]_{jj}` and, for the diagonal form, as the mean weight
:math:`\tfrac1n \sum_i w_{ij}`. The off-diagonal entries of the mean low-rank metric show which
pairs of features act together.

Hierarchical clustering
-----------------------

:mod:`climclusterpy.clustering.hierarchical` implements agglomerative hierarchical
clustering. ``linkage_method`` accepts the criteria of SciPy; the default is ``"complete"``.
Complete linkage bounds the largest distance within a group, so every member of a group is
similar to the cell simulated for it.

Linkage methods
~~~~~~~~~~~~~~~

:func:`scipy.cluster.hierarchy.linkage` (called through
:func:`climclusterpy.clustering.compute_dendrogram`) computes the distance between two
groups :math:`C_1` and :math:`C_2` of sizes :math:`n_1` and :math:`n_2`. Ward linkage is
defined for Euclidean distances only. Complete and average linkage accept the precomputed
distance matrix of a learned per-cell distance.

.. math::

   d_{\text{Ward}}(C_1, C_2) = \sqrt{\frac{2 n_1 n_2}{n_1 + n_2}} \|\mathbf{c}_1 - \mathbf{c}_2\|_2,
   \qquad
   d_{\text{complete}}(C_1, C_2) = \max_{\mathbf{x} \in C_1,\, \mathbf{y} \in C_2} d(\mathbf{x}, \mathbf{y}),
   \qquad
   d_{\text{average}}(C_1, C_2) = \frac{1}{n_1 n_2} \sum_{\mathbf{x} \in C_1} \sum_{\mathbf{y} \in C_2} d(\mathbf{x}, \mathbf{y}),

where :math:`\mathbf{c}_k` is the centroid of :math:`C_k`.

The dendrogram: the linkage matrix :math:`\mathbf{Z} \in \mathbb{R}^{(n-1) \times 4}` holds, per
merge, the indices of the two merged groups, the merge distance and the size of the new group.
:func:`scipy.cluster.hierarchy.fcluster` with ``criterion='maxclust'`` cuts it into
:math:`K` groups, with labels :math:`1, \ldots, K`. One dendrogram serves every :math:`K`.

.. _cluster-sizes:

Group sizes
~~~~~~~~~~~

Complete linkage limits how different the cells of one group can be. It does not make the
groups equally large. Where the climate changes quickly over a short distance (mountains,
very wet coasts), few cells fit within the limit, and such places take many small groups.
Large uniform regions (boreal plains, deserts) end up in a few large groups. For 2 000
Euclidean groups on the global half-degree grid (67 420 cells; daily temperature,
precipitation, short-wave and long-wave radiation, and the soil type), the package gave 160
groups of a single cell and 499 of at most three cells. Half of the groups had 9 cells or
fewer, and the largest had 1 254. An independent LPJmL 6 test with nearly the same input
reported 144 groups of one cell, 493 of at most three and a largest group of 1 275.

The consequences:

* A large share of the simulated cells goes to places with unusual climate, which cover
  little area.
* One simulated cell stands for more than a thousand cells in the largest groups. If that
  cell is unusual in something the grouping did not see, or the model result in it is one
  of several possible outcomes, the error reaches all of them
  (:doc:`limits`, :ref:`stochastic-models`).

What you can do with the present options:

* ``linkage_method="ward"`` (Euclidean clustering only) merges groups so that the variance
  within groups grows as little as possible, which gives groups of more even size. On the
  same grid with temperature, precipitation and soil type, 2 000 groups with complete
  linkage had 204 groups of a single cell and a largest group of 2 040 cells; with Ward
  linkage there were 16 and 359. Ward linkage does not limit the largest difference within
  a group. Whether it reconstructs model output better has not been tested.
* ``cell_selection="distributed"`` simulates several cells of every group, so a large group
  no longer depends on one cell.
* Check the sizes before you run the model:
  ``clusters.labels["cluster_label"].value_counts()``.

The package has no option for a minimum group size.

Cell selection
--------------

``cell_selection`` sets which cells of a group the model simulates
(:mod:`climclusterpy.timeseries`; recipes in :doc:`../howto/cell_selection`). In the
*representative mode* one cell per group is simulated:

* ``"medoid"``: the member with the smallest summed distance to the other members of its
  group under the learned distance, :math:`i^* = \arg\min_{i \in C_k} \sum_{j \in C_k} d(i, j)`;
* ``"centroid"``: the member nearest the group mean :math:`\boldsymbol{\mu}_k` in feature
  space, :math:`i^* = \arg\min_{i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2`;
* ``"auto"`` (default): the medoid when a learned distance exists, otherwise the centroid.

In the *random mode* (``"random"``) one member is drawn, :math:`i^* \sim
\mathrm{Uniform}(C_k)`. In the *distributed mode* (``"distributed"``)
``cells_per_cluster`` members are drawn at random and the group's ``npatch`` patches are
divided evenly between them. Both drawn modes compute no distance and no centroid.

Parallel processing and memory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The number of workers is the ``n_jobs`` argument of :func:`~climclusterpy.create_clusters`.
The default ``-1`` means the cores of the batch job, or all cores the process may use
(:ref:`resources`). A climate field is read block by block along time, and only the land
cells are kept: for the features all land cells, for the reduced grid only the selected
cells. The whole grid of a field is never held in memory. Environment variables tune how
much is read at once and never change what is computed (:ref:`environment-variables`). Intermediate results (a dendrogram, an ecoregion
assignment) are saved in the output folder and reused only when a fingerprint of their inputs
matches.

The reduced grid
----------------

:func:`climclusterpy.grid.build_reduced_grid` writes the selected cells as NetCDF input of
their own. Every cell is written at the latitude of the cell whose climate it carries; the
cells of one latitude row are packed side by side along the longitude axis, so their
longitudes are not those of the source cells (the distributed mode keeps both coordinates). Its per-group dataset carries ``cluster_label`` (the group, :math:`1, \ldots, K`),
``latitude`` and ``longitude`` (coordinates of the selected cell), ``soil_code``,
``soil_depth``, ``center_lat`` and ``center_lon`` (the group's centre: the latitude of the
member nearest the median absolute latitude of the group, and the mean longitude of its
members; not the selected cell) and the climate variables, on the dimensions ``cluster``
(:math:`K`) and ``time``. It has no cell count.
Besides the NetCDF files it writes the two mapping tables that reconstruction needs:

``cluster_id_mapping_<K>.csv``
   One row per original valid cell: ``original_cell_id``, ``new_cell_id``,
   ``cluster_index`` and ``cluster_label``.
``cluster_compact_map_<K>.csv``
   One row per group: ``cluster_label``, ``lat_index`` (its latitude row on the reduced
   grid) and ``cluster_index_start``, ``cluster_index_end`` (its first and last column in
   that row).

:func:`climclusterpy.io.convert_netcdf_to_clm` converts the NetCDF files to the binary
format LPJmL reads by calling LPJmL's ``cdf2clm`` and ``cdf2soil``. The function takes
``tools_dir=``; the tools are looked up there, then in ``$LPJROOT/bin``, then on the ``PATH``.
The converter class :class:`~climclusterpy.io.clm.CLMConverter` also accepts ``cdf2clm_path``
and ``cdf2soil_path``, which come first.

Reconstruction
--------------

:func:`climclusterpy.reconstruct_original_grid` gives every original cell the value
simulated for its group. Writing :math:`g(i)` for the group of original cell :math:`i`,
:math:`o_g(t)` for the output simulated for group :math:`g` and :math:`\hat{y}_i(t)` for the
reconstructed value,

.. math::

   \hat{y}_i(t) = o_{g(i)}(t) \quad \text{for every valid cell } i \text{ and time step } t,

and cells that are not valid stay missing. In the representative and random modes
:math:`o_g` is the output of the group's one simulated cell
(:func:`~climclusterpy.grid.reconstruct_output_netcdf`). In the distributed mode it is the
mean, or the median with ``aggregate="median"``, over the group's drawn cells, ignoring
missing values (:func:`~climclusterpy.grid.reconstruct_from_distributed`). Cells of the
original grid are matched to groups by group label through the mapping tables. The cells in
the model output are found by their coordinates (within a quarter of a grid step).

.. _reconstruction-check:

Checking a reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~

Why check: the reduced grid is a re-arrangement of the original one: groups are packed into
latitude rows, and when :math:`K` approaches the number of cells several groups share a row.
A reconstruction that took a value from a neighbouring group's column, or placed a value in
the wrong cell, would look plausible on a map. The error would then be attributed to the
clustering, which is judged by how closely the reconstructed field agrees with a full-grid
simulation. The checks below separate the two: if the mapping is exact, any remaining
difference comes from the grouping and the cell selection.

What is checked: three things, in three places.

1. *Before anything is written*, every reconstruction checks that the inputs belong
   together. The ID mapping and the compact map must describe the same groups; the number of
   groups must equal the ``n_clusters`` attribute of the model output, when it has one;
   every group's columns must exist in the output; the output must hold no values in
   columns that no group owns (which would mean it comes from another run); and every
   mapped cell must exist on the original grid. A violation raises a ``ValueError`` that
   names the files and counts. A group whose cells are all missing in the output stays
   missing on the full grid, with a warning.
2. *After writing*, :func:`~climclusterpy.grid.validate_reconstruction_grid` compares the
   reconstructed file with the original grid. It returns ``True`` only if the variable is
   present, the latitude and longitude arrays have the original shape and values, and the
   cells that are missing are exactly the cells that are not valid on the original grid.
   On failure it returns ``False`` and logs which of the three failed.
3. *The mapping itself* is tested by the round-trip test of the test suite (marker
   ``roundtrip``, always run). It clusters a grid, writes a synthetic model output in which
   group :math:`g` has the known value :math:`10 g + t` at time step :math:`t`,
   reconstructs it, and asserts that every valid cell holds the value of its group and every invalid cell is
   missing.

How it is computed, in a small example: six valid cells with labels
:math:`g = (1, 1, 2, 3, 3, 3)` and a model output with one value per group at :math:`t = 0`:
:math:`o = (10, 20, 30)`. The reconstruction is :math:`\hat{y} = (10, 10, 20, 30, 30, 30)`.
The round-trip test compares, for every valid cell and time step, the reconstructed value
with the value of its group's column in the model output:

.. math::

   \max_{i,t} \left| \hat{y}_i(t) - o_{g(i)}(t) \right| \approx 0.

The comparison is ``numpy.allclose``, so it tolerates floating-point rounding and nothing
larger. Every cell of group 3 reads :math:`30`; had the reconstruction read the column of
group 2 for one of them, the difference would be :math:`10` and the test would fail. The test
also requires every cell outside the valid mask to be missing.

What passes and what fails: the round-trip test passes only when every valid cell matches its group's
value and every invalid cell is missing. The paper reports that the mapping reproduced
all 28 reduced grids it reconstructed (two clusterings, sixteen cluster counts from 7 to
60 678) bit for bit. The check does *not* measure how well the groups represent their cells:
that is the accuracy against a full-grid simulation described in the paper, computed in the
``climclusterpy-research`` repository.

To run the checks:

.. code-block:: python

   from climclusterpy import reconstruct_original_grid
   from climclusterpy.grid import validate_reconstruction_grid

   full = reconstruct_original_grid("vegc.nc", clusters=clusters)   # step 1 runs inside
   assert validate_reconstruction_grid(full.path, clusters.registry, var_name="vegc")  # step 2

.. code-block:: console

   $ pytest -m roundtrip     # step 3, in a clone of the repository, on the test suite's data

You can check your own model output the same way. The reconstructed value of every cell of a
group must equal the value in the reduced-grid output at that group's column, and a
``numpy`` comparison of the two files verifies this directly.
