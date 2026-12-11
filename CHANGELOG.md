# Changelog

All notable changes to `climclusterpy` are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- The installation guide installs from PyPI (`pip install climclusterpy-base`, or
  `pip install climclusterpy` with PyTorch, GeoPandas and Cartopy).
- A workflow publishes both distributions to PyPI when a GitHub release is published, built
  from the release tag (PyPI trusted publishing, no stored token).

## [1.0.0] - 2026-12-11

First published version: the version described in the paper on climclusterpy (Priesner et al., in
preparation for Geoscientific Model Development), whose results are reproduced by the defaults of
this version. Package behaviour and results are the same as in 0.8.0.

### Changed

- Continuous integration on GitHub Actions passes in every job; the actions run on Node 24.
- Tests that need PyTorch or geopandas are marked `lmnn` / `geo`, so the bare-core test run
  skips them; a CLI test ignores terminal colour codes.
- The minimum-versions constraints file pins `dask` without the `[array]` extra.

## [0.8.0] - 2026-12-11

### Results change

Two feature defaults change (decision of the maintainer, 10 December 2026). Both were options
in 0.7.0 ("planned default changes"); the old behaviour stays available by passing the old
value, so a paper can say which one it used.

- **`aridity_index="peel2007"` is the default.** The feature `kg_diag_aridity_index` is now
  annual precipitation minus the arid threshold of the climate-zone rules, both in mm
  (negative values are arid). Up to 0.7.0 it subtracted Köppen's threshold in cm from
  precipitation in mm, so the feature was nearly a copy of annual precipitation. Every
  feature table that contains `kg_diag_aridity_index` (all climate inputs with temperature
  and precipitation) gets other values in that column, so clusters and trained metrics can
  differ. Old formula: `aridity_index="climclusterpy-0.6"` (`--aridity-index
  climclusterpy-0.6`).
- **`correlation_ignores_constant=True` is the default.** A feature with the same value in
  every cell no longer decides which of two correlated features the correlation filter drops.
  Up to 0.7.0 such a column made the filter drop the later feature of each correlated pair
  whatever its correlations. Feature tables change only when a constant feature exists (on
  the test grid of the pinned-results test: one of 41 kept features differs, `tas_seasonality`
  instead of `tas_std`). Old rule: `correlation_ignores_constant=False`
  (`--correlation-keeps-constant`), also `ignore_constant=False` in
  `features.remove_correlated_features`.
- Both together reproduce the features of 0.7.0 and earlier exactly: the pinned-results test
  runs its earlier cases with `aridity_index="climclusterpy-0.6",
  correlation_ignores_constant=False` and they give the recorded results unchanged; two new
  cases pin the new defaults.
- **Saved metrics and feature tables of older versions.** A metric saved by `create_clusters`
  now records the feature options (`feature_options` in `metric.json`), and so do the run
  record (`diagnostics["feature_options"]`) and a table from `build_feature_table`
  (`attrs["feature_options"]`). Applying a metric to features built with other options is an
  error naming the options to pass. A metric saved by 0.7.0 or earlier records nothing: when
  its features include `kg_diag_aridity_index` and the new defaults are in use, a warning
  says so and names `aridity_index="climclusterpy-0.6", correlation_ignores_constant=False`.

### Renamed arguments (old names deprecated)

One concept now has one name across the functions (AI-assisted review, "one concept, several
names"). The former names still work and raise a `DeprecationWarning` that names the new
one; giving both is an error. They will be removed in a later release.

| Function | Former name | New name |
|---|---|---|
| `compute_supervision` | `kind` | `source` (still the first positional argument) |
| `compute_supervision` | `features_df` | `features` (as in `cluster_matrix`) |
| `compute_supervision` | `force_recompute` | `overwrite` (as in the builders) |
| `compute_supervision` | `n_clusters`, `linkage_method` | `supervision_granularity`, `supervision_linkage` (as in `create_clusters`; these two were already deprecated in 0.7.0) |
| `grid.build_reduced_grid`, `grid.build.create_cluster_nc_files`, `grid.build.create_netcdf_from_dataset` | `id_mapping_file` | `id_mapping_csv` (as in `reconstruct_original_grid`) |
| `grid.reconstruct_output_netcdf` | `latrow_map_csv` | `compact_map_csv` |
| `grid.reconstruct_from_distributed` | `distributed_mapping_file` | `distributed_mapping_csv` |
| `timeseries.extract_distributed_cells`, `timeseries.distributed.draw_distributed_cells` | `npatch` (meant cells per cluster there) | `cells_per_cluster` |
| `climclu supervision output` | `-k/--n-clusters`, `--linkage` | `--supervision-granularity`, `--supervision-linkage` |
| `climclu supervision ecoregions` | `--shapefile`, `--id-column`, `--min-cells` | `--ecoregions-shapefile`, `--ecoregion-id-column`, `--ecoregion-min-cells` |

Positional calls are unaffected. The error messages of `compute_supervision` name the new
arguments (`source=...`). `climclu supervision output` and `supervision ecoregions` gained
`--overwrite`.

### Repository moves to GitHub

- The code moves to <https://github.com/rimajj/climclusterpy>; the documentation stays at
  <https://rimajj.github.io/climclusterpy/>. Install commands, project links, the citation file
  and the "Edit on GitHub" links of the documentation point there; the documentation installs a
  tagged release (`pip install "climclusterpy-base @
  git+https://github.com/rimajj/climclusterpy@v0.7.0"`).
- CI runs as GitHub Actions (`.github/workflows/ci.yml`): lint, the light-core and full test
  suites (Python 3.11 on every push and pull request; 3.12 and 3.13 on release tags and manual
  runs), the minimum-versions check, both distributions with `twine check` and a test of the
  built wheel, and the strict documentation build, which a push to `main` publishes to GitHub
  Pages. The GitLab job that mirrored the site to GitHub is removed.
- Issue and pull-request templates for GitHub.

### Faster and leaner (same results)

- **Clustering under a learned per-cell metric needs about a third less memory** (AI-assisted
  review, finding 3.1). The distance matrix is now handed to SciPy's clustering once, as the
  float64 list of pairs it reads, written straight from the square matrix; the square matrix
  is dropped before the clustering runs, the medoids are read from that list, and
  `create_clusters` frees it before reading the climate. Measured peak memory of the distance
  step (distances, clustering, medoids; `benchmarks/peak_memory_learned_distances.py`, one
  node, same labels and medoids in both versions): 20,000 cells 5.2 GB before, 3.7 GB now;
  30,000 cells 10.8 GB before, 7.4 GB now. Scaled to the 67,420 cells of the global
  half-degree grid (memory grows with the square of the cells): about 55 GB before, about
  37 GB now (`cluster_matrix(..., return_distance_matrix=True)`, which returns the square
  matrix, keeps it: about 55 GB). A warning before training says when the estimate exceeds
  the memory available to the process. The labels, the medoids and the written files are
  identical (tests compare both routes; five complete runs compared before and after).
  Plain Euclidean clustering is unchanged: SciPy needs its float64 list of pairs and a copy of
  it (about 36 GB at 67,420 cells).
- **The direct file read splits its work into few, small tasks** (finding 3.3). A file stored
  one time step per compressed block (common for files written with an unlimited time
  dimension) gave one worker task per time step, each carrying the full list of cells. Short
  consecutive blocks are now read together (up to about 64 MB per read), each worker gets one
  contiguous run of reads with one task per variable, opens each file once, and reads the cell
  list from a file written once per variable. Same values. Measured on a global half-degree
  daily file of 10 years stored one day per block, 15,000 cells, 16 workers
  (`benchmarks/bench_cellread_small_blocks.py`, twice each): 30.5 s before, 1.7 s now; peak
  memory 2.5 GB before, 0.55 GB now in the calling process and 2.5 GB before, 0.29 GB now in
  a worker.

## [0.7.0] - 2026-12-09

Most of this release answers an external review of 0.6.0, which tested it with LPJmL 6
from the documentation alone.

The second part answers a second external review, which went from ISIMIP data to
clusters and back with the documentation alone, and an AI-assisted code review passed on with it
(marked "found in an AI-assisted review"; every such finding was reproduced before it was
changed).

### Results change when ...

Apart from the climate zones (first item), results for inputs that already worked are
unchanged; a test pins seven complete runs, one of them with the old climate-zone rules. They
change only in these cases, each of which gave a wrong result before or, for the climate
zones, did not follow the cited definition:

- **Köppen–Geiger climate zones follow Peel et al. (2007),** the definition Beck et al. (2018,
  2023) use unchanged for the current standard maps. This changes the training classes of
  `supervision="koppen_geiger"` and the regions of `create_regions(partition="koppen_geiger")`.
  The rules of 0.6 and earlier, which differed from Peel et al. in six points (dry summer and
  dry winter of C compared with annual precipitation; D with its own 30 mm thresholds;
  opposite tie rules for C and D; tundra over arid; `d` over `a`/`b`; summer by hemisphere
  instead of by the warmer half-year), and gave no class to a cell whose warmest month is
  exactly 10.0 °C, stay available as `koppen_rules="climclusterpy-0.6"` (also
  `--koppen-rules` on the command line). On the global half-degree grid (67,420 cells,
  GSWP3-W5E5) **1,414 cells (2.1 %) get another class from the 1901–2019 climate, 201 of them
  another main class; 1,563 cells (2.3 %, 292 main class) from the 1990–2019 climate.** The
  largest groups: Cfa→Cwa 467, Cfb→Cwb 183, Csb→Cfb 150, ET→BWk 123, Csa→Cfa 112. Published
  results are not affected: they used saved labels (made with the old rules from 1990–2019).
  Metrics trained on Köppen–Geiger classes differ when they are trained again. (Decision of
  the maintainer on finding D1 of an AI-assisted review.)

- **daily precipitation does not start on 1 January, has days missing from its time axis, or
  is on a 360-day calendar.** The monthly totals were cut from the series by position
  (blocks of 365 days from the first day), so a record starting on 1 July put July rain into
  January. They are now taken from the dates. Sub-daily precipitation is refused. (Found in
  an AI-assisted review.)
- **a climate field was recognised by letters inside its name.** `pressure`, `prsn` or
  `vapour_pressure_deficit` counted as precipitation, `tasmax` as temperature, and the first
  such field took the role. A field now needs the name, or a whole part of it
  (`air_temperature`, `pr_daily`); the variable's name inside the file counts too, and
  `t2m`, `tp`, `SWdown`, `LWdown` are recognised as the documentation said. Two fields with
  the same role are refused. (Found in an AI-assisted review.)
- **no land mask or cell list is given and the fields order an axis differently.** The
  cells with data were combined by array position, which dropped the wrong cells. The grid
  is now the first field's and every other field is matched by coordinate. (Found in an
  AI-assisted review.)
- **a `(time, longitude, latitude)` file is read without the direct file reader** with
  `cell_selection="distributed"`: the cells were picked by position without ordering the
  axes first. (Found in an AI-assisted review.)
- **a cell has values at some time steps and none at others.** It was clustered on the
  steps it had, and its daily precipitation counted missing days as 0 mm. Such a series is
  now refused, naming the field and the cells. (Found in an AI-assisted review.)
- **`drop_leap_days=True` with monthly data:** a month stamped on 29 February was deleted.
  Monthly data is now left alone. (Found in an AI-assisted review.)
- **fewer clusters exist than were asked for** (cells with identical features): the files
  were named after two different numbers and the result could not be reconstructed. There
  is now a warning, and the result and all files use the number that exists. (Found in an
  AI-assisted review.)

### Fixed (second review)

- **A static field that covers a larger area than the climate grid** (a global soil map
  beside regional climate files) ended in "operands could not be broadcast together". It is
  now cut to the grid when the cell centres agree; a field that does not cover the grid
  gives an error naming the field and both grids.
- **Console output is short by default:** one line each for the input, the features and the
  reduced grid, which lists every written field. The details are shown with
  `set_verbosity("debug")`. Debug prints are gone, and the counts of days around 29 February
  agree.
- **`_FillValue` and `missing_value` are written in one type,** so opening a reduced-grid
  file no longer warns about "multiple fill values".
- **Unit checks apply to every field recognised as temperature, precipitation, radiation or
  humidity,** not only to fields with the LPJmL names: `climate={"pr": ...}` given as a flux
  passed unchecked. Precipitation that is dry in the first time steps is no longer taken for
  a flux. (Found in an AI-assisted review.)
- **Climate fields that cover different dates are refused** (before: only the number of
  steps was compared, and every field was written under the first field's dates). (Found in
  an AI-assisted review.)
- **`overwrite=False` reuses only files of an identical earlier run.** A file of the same
  name from another seed, input or clustering was kept and returned with the new run's
  mapping tables. Each file now records what it was written from; any other existing file
  raises. (Found in an AI-assisted review.)
- **Two inputs with the same file name** are refused by `reconstruct_original_grid` and
  `subset_inputs` instead of overwriting each other's output; reconstructing a
  `create_clusters` folder skips its `original_grid.nc`. (Found in an AI-assisted review.)
- **`climclu --config`:** the off-switch of a flag pair (`euclidean: true`) set the option
  to true; a mapping (`climate: {...}`) and unknown keys were dropped without a message. All
  three are now handled or refused. Config files are read as UTF-8. (Found in an AI-assisted
  review.)
- **`validate_reconstruction_grid` fails when valid cells have no value;**
  `allow_missing=True` accepts a deliberate subset. (Found in an AI-assisted review.)
- **`ward`, `centroid` and `median` linkage are refused with a per-cell learned distance,**
  for which they are not defined. (Found in an AI-assisted review.)
- **Distributed reconstruction checks that the model output belongs to the mapping:** values
  of a time-dependent variable in cells the mapping does not use (output of another draw),
  or another `n_clusters` attribute, raise; simulated cells without a value give a warning.
  (Found in an AI-assisted review.)
- **`cluster_matrix` matches a `SupervisionResult` to the feature table by `cell_id`** when
  both carry one, as `create_clusters` does; the same labels in another row order gave other
  clusters. (Found in an AI-assisted review.)
- **`create_regions` checks the region labels:** text, fractions, negative or missing labels
  were dropped, truncated or merged later without a message and now raise; a `pathlib.Path`
  to the labels table is accepted. (Found in an AI-assisted review.)
- **The per-cell trainer refuses supervision it cannot learn from** (one class, or one cell
  per class) and says what to change when the validation share is smaller than the number
  of classes. `supervision_granularity` and `compute_supervision(n_clusters=)` are checked.
  A missing PyTorch is reported with the extra to install. Minimum versions raised to the
  ones that work: pandas 2.2, typer 0.12.4. (Found in an AI-assisted review.)
- Smaller ones, all found in an AI-assisted review: `selected_cells.cell_id` was empty on
  grids such as 0.1° (single against double precision); `converged` of the per-cell trainer
  was inverted; a longitude axis ending at exactly 180° was refused by the distributed
  grid; the correlation filter crashed with one analysed feature; a daily record without
  some calendar month gave 0 °C for it and is now refused; SPEI recognises Kelvin by
  magnitude like the other features.

- **SPEI** (all found in an AI-assisted review): `"spei"` is accepted for the generic input
  (`climate=`) when temperature, precipitation and short-wave radiation are there; a
  missing field or a missing `pyet` is reported before any feature is computed. Monthly
  input no longer subtracts PET per day from precipitation per month, and a precipitation
  flux in monthly files is converted per month (monthly SPEI values change; daily ones are
  unchanged, checked against recorded values). An undated time axis gives an error naming
  it instead of a pandas `TypeError`. The input is read once instead of five times.
- **A climate variable asked for by name that the input does not have raises**
  (`summarize_climate_features(variables=[...])`, also `"spei"` without its inputs); it was
  skipped with a log line and the table came back without it. The default variable list
  still takes what the input has. (Found in an AI-assisted review.)

- **Mistakes in a call are reported before any input is read** (findings 3.6 and 3.7 of an
  AI-assisted review; rule set by the maintainer, decision D6): an unknown linkage name,
  `n_jobs=0`, a negative or non-integer `seed`, an unknown `lmnn_kwargs` key, `lmnn_k` with a
  per-cell mode, `cell_selection="medoid"` without a per-cell metric, a missing PyTorch or
  GeoPandas, and `drop_leap_days=True` on a 360-day calendar (the documentation said it
  warned; it failed when the files were written). Before, several of these failed after the
  feature table or even after training. An option **set to something other than its
  default** that the chosen mode does not use is now refused, for example `lmnn_k`,
  `supervision_linkage` or `ecoregion_min_cells` in a Euclidean run, `koppen_rules` with
  ecoregion supervision, `cold_threshold` for a partition other than Köppen–Geiger,
  `supervision=` in `cluster_matrix` without `locally_weighted=True` (it clustered
  Euclidean without a word), `metric=` with a learned distance, `compute_supervision`
  arguments of another `kind`, `train_lmnn` options of the other trainer (they now default
  to "not set") and `hidden_dims` (never used), `land_mask=` together with `grid=`, and
  `min_grid_spacing` with native placement (was a warning). Options left at their default
  are never refused. `climclu create-clusters --dry-run` and `create-regions --dry-run` run
  the same checks. The output folder is created only once the input could be read.
- `compute_supervision(kind="output")` checks the trait columns and the lengths of
  `cell_ids`, `latitudes` and `longitudes`; `continuous_cols="sla"` is one column, not three;
  an unknown `kind` no longer leaves a temporary folder behind. (Finding 3.13.)

- **Ecoregion supervision refuses a shapefile that does not cover the grid.** A cell in no
  polygon still takes the nearest one (as before; 9 % of the global half-degree land cells,
  at most 1,437 km away), but no longer at any distance: beyond 2,000 km
  (`max_nearest_km`) it raises; before, a grid in Italy could be labelled with a polygon in
  Australia. A shapefile without a coordinate system whose coordinates are not longitudes
  and latitudes raises instead of being "assumed EPSG:4326"; the assumption, where it holds,
  is a warning now. The saved labels are reused only when the `.dbf` and `.prj` files are
  unchanged too. (Findings 2.7 and 3.16 of an AI-assisted review.)
- **Reduced-grid files say in which units their values are:** `units`, `standard_name`,
  `long_name` (and `description`, `comment`) of each input variable are written to its
  reduced-grid file, in every cell choice. The values are unchanged (the input's units).
  (Finding 2.8.)
- **0–360° input:** the distributed grid and the reconstructed files are written with an
  increasing longitude axis (−180…180), which the LPJmL converters and other readers need;
  before, the axis ran 2.5 … 177.5, −177.5 … −2.5 and the distributed grid could not be
  converted. A distributed grid of a region that crosses the date line with a gap is
  refused with an explanation. `compute_koppen_classification_from_data` finds latitude and
  longitude by name, so a `(time, longitude, latitude)` file is classified correctly.
  (Findings 2.13 and 3.14.)
- **Non-square cells** (for example 0.5° × 0.625°) are refused for the one-cell-per-cluster
  grids, which declare one cell size for both axes; the distributed choice keeps both
  axes. An uneven or non-square grid is now reported before the features are built, and
  by `check_inputs` as a warning. (Findings 2.14 and 3.11.)
- **The run record survives a move:** a supervision table from outside the output folder is
  copied into `<output_dir>/supervision/`, paths are stored with `/`, the record is written
  atomically. `load_clusters` works when the reduced-grid NetCDFs were deleted after
  conversion (a warning), returns the label types `create_clusters` returned, and names the
  file when the record is broken. (Findings 2.19, 3.27, 3.28.)
- `validate_reconstruction_grid(var_name=None)` (new default) checks the file's only
  gridded variable; it was fixed to `"VegC"`.

- **MPI:** the `[mpi]` extra was described as "clustering and grid writing across MPI
  ranks", but no work is split; under `mpirun -n 4` every rank repeated the whole run and
  wrote the same files. `check_inputs`, `create_clusters`, `create_regions` and
  `reconstruct_original_grid` now refuse to run on more than one MPI process (also without
  `mpi4py`, from the launcher's environment), and the documentation says what the extra
  is. (Finding 2.21 of an AI-assisted review.)

- More of the AI-assisted review: a static field of a generic input is reused under
  `overwrite=False` when it is identical, like the climate files, instead of always raising
  (1.4); a categorical static field without a value in a cell to cluster raises instead of
  giving that cell a row of zeros (1.9); a static field or climate variable named
  explicitly but absent raises instead of being skipped, `k_max < k_min` raises instead of
  becoming `k_min + 1`, and `margin_d0=0` is no longer read as "not set" (3.8; `k_max` equal
  to `k_min` is now used as given); dated monthly data that leaves out a calendar month (for
  example annual values) raises instead of being cut into blocks of 12 (3.17); the per-cell
  trainer warns when the validation share is too small to give a loss (2.15);
  reconstructing a folder writes nothing when one file does not fit and names that file,
  and `.nc4` files are included (3.26); the map functions say which extra to install when
  cartopy is missing (3.9); `drop_leap_days` no longer depends on how the installed xarray
  converts calendars, and the minimum xarray is 2024.9 (2.20).

- The LPJmL layout refuses a file whose only variable carries the name of another field
  (two paths swapped), instead of renaming it (3.12). `perform_hierarchical_clustering`
  has `standardize_features=` (default `True`, as before; `False` keeps features scaled by a
  global learned metric) and `linkage_method=`, and refuses Ward linkage on a distance
  matrix (3.23). An undated time axis whose length is a multiple of 365 is read as days in
  the time-series building blocks, not as months (3.18). The direct file reader is not used
  for a time axis that does not increase (3.25). Reconstructed files keep the float type of
  the model output, are compressed and keep its global attributes (3.5; a float32 output
  became an uncompressed float64 file).

- Smaller points of the AI-assisted review: the missing LPJmL tool is named correctly, and a
  conversion that needs only the other tool is not refused (2.18); the distributed cell read
  leaves no buffer files on Windows (3.31); the LPJmL tool tests are skipped on Windows and
  the examples close their input files (3.32); messages name what exists (no
  `compute_clusters`, a duplicate `cell_id` in a partition table, a text id column of a
  shapefile, a `DataFrame` passed as `clusters=`, a bad `CLIMCLUSTERPY_CHUNK_TIME`, one cell
  in `cluster_matrix`); log messages are plain ASCII (Windows consoles printed "Logging
  error"); a written file is flushed with `fsync` instead of the `sync` program, which
  flushed the whole node; the login-shell lookup of the LPJmL tools has a time-out;
  `climclu ... --representative` prints a deprecation note.
- **Command line:** `create-clusters` and `create-regions` have `--correlation-threshold`,
  `--pca-variance-threshold`, `--pca-contrib-threshold`, `--onehot-scaling`,
  `--aridity-index`, `--correlation-ignores-constant`, `--overwrite/--no-overwrite`;
  `create-clusters` also `--preload/--no-preload`, `--learned-metric`, `--lmnn-kwargs` (JSON).
  `cluster hierarchical` has `--metric`, `--feature-columns`, `--learned-metric`,
  `--lmnn-kwargs`, requires `-k` (it defaulted to 7), refuses `--supervision-csv` without
  `--locally-weighted` and names a labels table without `cluster_label`. `supervision
  ecoregions` accepts `--ecoregions-shapefile`, `--ecoregion-id-column` and
  `--ecoregion-min-cells` like the other commands; `--ecoregion-min-cells` must be 0 or more.
- **Names:** `compute_supervision(supervision_granularity=, supervision_linkage=)`, as in
  `create_clusters`; `n_clusters=` and `linkage_method=` still work there with a
  `DeprecationWarning`.
- **Tests and CI:** tests no longer depend on the global random generator or on how the
  clusters happen to fall; the round-trip tests run on a grid with non-land cells and check
  them; assertions that could not fail now check values; markers are registered strictly. CI
  imports every extra before the full test job (a broken extra no longer skips ~120 tests
  silently), tests the built wheel in a clean environment, and has a job on the lowest
  declared dependency versions (`packaging/constraints-min.txt`, release tags only). The CI
  changes could not be run here.

### Added (second review)

- **`features.fit_block_pca` / `apply_block_pca` and `features.fit_categorical_encoder` /
  `apply_categorical_encoder`**: fitting a transform and applying a saved one are separate
  calls. "Apply" checks the columns (and, for the encoder, the field and unseen classes)
  instead of reusing whatever file sits in a folder. `apply_block_pca_compression` keeps
  its fit-or-reuse behaviour (the research pipelines project future climate through the
  historical PCA) but now refuses a saved PCA of other columns and a missing monthly block.
  (Decision D5 of the AI-assisted review.)

- **Feature options, all off by default** (the defaults reproduce 0.6 and the published
  feature tables, so saved metrics still fit), in `create_clusters`, `create_regions` and
  `features.build_feature_table`:
  - `onehot_scaling="none"` or `"block"`: the 0/1 columns of a categorical field (the soil
    code) are kept as 0/1, or scaled so the field weighs as one standardized feature. The
    default `"zscore"` standardizes them like every other column, which gives a class of 10
    cells among 67,420 the value 82. (Decision D2.)
  - `aridity_index="peel2007"`: `kg_diag_aridity_index` subtracts the arid threshold of the
    climate-zone rules in mm. The default subtracts Köppen's threshold in cm from
    precipitation in mm, so the feature is nearly a copy of annual precipitation.
    **Planned default change.** (Finding 2.10.)
  - `correlation_ignores_constant=True`: a feature with the same value in every cell no
    longer decides which of two correlated features the correlation filter drops (it made
    the later one go, whatever the correlations). **Planned default change.** (Finding 3.19.)

- **`write_example_inputs()` and `run_toy_model()`**: example data and a stand-in for the
  model run, part of the installed package, so the first tutorial runs after installation.
- **`write_example_model_output()`**: invented output of an earlier model run on the full
  example grid (vegetation carbon, tree height), so the tutorials on learned distances and
  class labels run after installation too.
- **Precipitation given as a flux is converted for the features** when its units attribute
  says so (`kg m-2 s-1`, `kg/m2/s`, `mm/s`), as Kelvin is for temperature; the written files
  keep the input's values. Without such an attribute a flux is still an error.
- **`check_inputs` reports the static fields** (categorical with its classes, or continuous
  with its range) and how many cells are left out because one field has no data there; it
  also carries the loader's warnings.

### Fixed

- **`convert_netcdf_to_clm` reads the soil variable's name from the file.** It always asked
  LPJmL's `cdf2soil` for a variable called `soil_code`, so the reduced soil file of a
  generic input (whose static field keeps its own name, for example `soil`) failed with
  "No variable 'soil_code' found". The name is now `soil_code` if the file has one, else the
  file's only gridded variable; `soil_variable=` names it explicitly.
- **`convert_netcdf_to_clm` works with relative paths.** The LPJmL tools run inside
  `output_dir`, so a relative `output_dir` or input path was looked up in the wrong place.
  All paths are now made absolute first.
- **A grid-only build can name a static field of a generic input.**
  `write_fields=("soil",)` with `cell_selection="distributed"` raised "needs at least one
  field to read" unless the field was called `soil_code`. It now works for every cell
  choice, and no climate is read.
- **`validate_reconstruction_grid` no longer fails for outputs with a band dimension**
  (LPJmL's `fpc`: time, plant type, lat, lon). A land cell counts as filled when it holds a
  value in any band.
- **Reconstruction keeps the time axis of the model output.** The time values, their data
  type, units and calendar are written as the input has them, and the bounds variable
  (`time_bnds`) is copied. Before, LPJmL's `days since 1901-1-1` (182, 547, ...; double)
  became `days since 1901-07-02` (0, 365, ...; whole numbers) and the bounds were dropped.

### Changed

- **Much less memory.** A climate field is read block by block and only the land cells are
  kept. Before, the whole latitude-longitude grid of every field was loaded, ocean
  included, and copied once more; then every field was loaded again to extract one cell per
  cluster. Measured on the global half-degree grid with daily forcing 1901 to 2019 and two
  climate fields: peak memory 34 GB instead of 98 GB, same run time (6 minutes on 8 cores),
  identical clusters and identical output files. The memory no longer grows with the number
  of fields.
- **`n_jobs=-1` no longer takes every core of the machine inside a batch job.** It now
  means `CLIMCLUSTERPY_NUM_THREADS` if set, else the cores of the Slurm job
  (`SLURM_CPUS_PER_TASK`), else the CPUs the process may use. dask reads the input with at
  most four threads. With `CLIMCLUSTERPY_NUM_THREADS` set, the numerical libraries are
  limited as well.
- **A field that is not written is not read.** With `write_fields`, the cell choices
  `"medoid"`, `"centroid"` and `"random"` used to read every climate field anyway (to check
  the chosen cells for gaps). They now read only the fields they write, as `"distributed"`
  already did.
- `preload_climate` no longer loads anything. It only decides whether double-precision
  input is written in single precision (`True`, the default, as before).
- The log line of the grid writer says "Reduced grid: N latitude rows × M columns".

### Added

- **`subset_inputs(cluster_mean=[...])`**: for the named inputs, every cell of the reduced
  grid gets the mean over all cells of its cluster in place of the value of its source
  cell. This is for fractions whose totals must be right: lake fraction, land fraction,
  land-use fractions. `mean_weights="area"` (default) weights by cell area, `"equal"`
  weights all cells equally. Works for NetCDF, `.clm` and `.clm.json` inputs. Whole-number
  inputs are rounded so that the bands of one cell still add up.
- **`subset_inputs` warns about inputs that point to other cells** (LPJmL's `drainage` and
  `neighbour_irrig`). Their values are positions in the full grid and are wrong on a
  reduced grid.
- **`candidate_cells=`** in `create_clusters` and `create_regions` restricts which cells may
  be chosen to stand for a cluster, for example `landfrac >= 0.05`. Excluded cells stay in
  their cluster and are reconstructed.
- `CLIMCLUSTERPY_NUM_THREADS` (see above).
- `benchmarks/peak_memory_create_clusters.py` measures peak memory and run time on a real
  input.

### Documentation

- Tutorial 0 is listed once in the sidebar. Tutorial 2 without PyTorch prints a one-line hint
  naming the `[lmnn]` extra and exits cleanly, and no longer reports a temporary folder that
  PyTorch leaves open when Python warnings are on. The command-line, supervision and README
  examples use the variables of the example model output (`vegc`, `height`).
- One-cell-per-cluster grids (`"medoid"`, `"centroid"`) carry the **most common soil code of
  the cluster**, with the soil depth, static fields and climate of the chosen cell; this is
  the behaviour of the published runs and is kept. The how-to, the reference and
  `slot_sources` said "its own soil". (Finding 1.7 of the AI-assisted review; decided by the
  maintainer.)
- The Köppen–Geiger rules are written out in Methods, with the six differences of the old
  rules.
- Methods lists the **training settings the code actually uses** (batch 128, weight decay
  1e-4, patience 10 through `create_clusters` and `cluster_matrix`), that neighbours are
  searched within a batch, that the number of targets stays at its minimum at these batch
  sizes, and the clip and fixed seed of the jittered copies. They were called "the
  configuration of the published results", which they are not; the published studies passed
  their own values. Defaults unchanged. (Decision D3 of the AI-assisted review.)
- Methods describes the **SPEI features exactly**: one gamma fit per cell over all months
  after a shift by the minimum, mean and standard deviation as features (six columns, not
  three). (Decision D4.)
- Twenty-one statements of the documentation that no longer matched the code were
  corrected (output-file tables, monthly data and dates, missing values, recognised names,
  cell matching by coordinate, the extras of the two distributions, `--dry-run`, exit codes,
  the protected feature prefixes, and others), and Methods now describes the ecology
  diagnostics as computed (humidity, thresholds, PET in mm per month, the geometric
  dry-spell model). (AI-assisted review, Documentation table and 3.21.)
- **Restructured for new users** (website feedback of the second review). The landing page says
  in plain words what the package does, has an install section, lists the workflow as seven
  steps and links LPJmL-FIT; the class names and the heavy-dependency sentence are gone from
  it. Every tutorial is a recipe (what you learn, the steps, the code, the expected output)
  whose snippets are cut from its script, so page and script cannot differ. **All five
  tutorial scripts run after a plain `pip install`**: the repository-only helper
  `examples/_synthetic.py` is removed, the scripts write into `./tutorial_output` and leave
  out unexplained options, and a test runs each script alone in an empty folder.
- Installation page moved to the top level and the sidebar: a virtual environment first, one
  install command (from GitLab; no PyPI commands until the package is there), and a table of
  extras saying when to install which. Installing from a clone, the two distributions and
  building the documentation moved to `CONTRIBUTING.md`; version history left the page.
- New how-to page "Run large inputs: memory, time and threads" (from the installation
  guide): run the heavy steps as a batch job on a compute node, with measured memory and run
  time, a Slurm example, the thread settings and the environment variables.
- "Choose the features" describes the three feature options and the fit/apply functions;
  "Prepare the input files" says that arguments are checked before any input is read.
- A copy button on every code block (`sphinx-copybutton`, added to the `[docs]` extra).
- New page "What a reduced grid cannot represent": fluxes between cells and river routing,
  inputs that point to other cells, land use, lake and land fraction.
- "Choose the simulated cells": models with random processes or more than one stable
  state, and when to simulate several cells per group. The sentence that models with one
  patch per cell could skip the section was wrong for them and is gone.
- Where a cell is written is now described the same way everywhere: at its own latitude,
  with the longitudes of a row packed side by side (the distributed choice keeps both
  coordinates). One note in the reference still described the layout before 0.3.0.
- "Reconstruct the original grid": outputs given per cell (burnt area in hectares,
  discharge) must be converted to a value per area first; the recipe is given.
- Methods: complete linkage gives groups of very different size; what follows from it and
  which options exist.

## [0.6.0] - 2026-11-03

### Fixed

- **Daily input with 29 February no longer crashes `create_clusters`.** The reduced-grid
  writer forced a 365-day calendar on every input and failed on 29 February of a standard
  calendar. It now writes the input's own calendar and time units.
- **Warning and option for leap days.** A daily input with 29 February gives one warning
  (also in `check_inputs(...).warnings`), because LPJmL cannot read leap days. The new
  `drop_leap_days=True` (CLI `--drop-leap-days`, also a config key) on `create_clusters` and
  `create_regions` removes 29 February from the written climate files and gives them a
  365-day calendar. The clusters do not depend on it; the setting is recorded in
  `climclusterpy_run.json`.

### Removed (breaking)

- **`lmnn_mode="local"` and `"enhanced"` are removed**, with their trainers
  `train_local_lmnn` and `train_enhanced_local_lmnn`, the prototype and per-ecoregion options,
  and the `local`/`enhanced` command-line choices. They trained a diagonal metric with a
  different objective (squared hinge, a fixed margin baseline, class prototypes) from the form
  used in the paper. Passing either name raises a `ValueError` that says so; there is no
  silent alias. A saved diagonal metric written by one of them is refused on loading.

### Added

- **`lmnn_mode="diagonal"`**: the diagonal per-cell metric, one weight per feature, from the
  same trainer, loss, neighbour schedule and margin as `"lowrank"` (`rank` and `lambda_reg`
  are refused). It is the diagonal form used in the paper. `train_local_mahalanobis_lmnn`
  takes `metric_type="lowrank" | "diagonal"`; saved metrics record `metric_type`.
- **Describe the input directly.** `create_clusters`, `create_regions` and `check_inputs`
  take `climate={name: path}`, `static={name: (path, "categorical" | "continuous")}`,
  `land_mask=` and `grid=`, so any model's input can be given without building an object
  first: `create_clusters(climate={"temperature": "tas.nc", "precipitation": "pr.nc"},
  n_clusters=500)`. This is the same as passing `GenericInputs(climate=..., ...)`, which
  still works, as does the LPJmL-FIT file layout (a directory, a `DataPaths` or a mapping).
  Giving both forms, or `static=`/`land_mask=`/`grid=` without `climate=`, is refused.
  `climclu create-clusters` and `create-regions` have the same as `--climate NAME=PATH`,
  `--static NAME=PATH:KIND`, `--land-mask` and `--grid`.
- `GenericInputs(static=...)` and `static=` accept the short form `(path, kind)` besides a
  `StaticField`; a static field without a valid kind is refused.

### Changed

- **`representative` is now `cell_selection`** in `create_clusters`, `create_regions` and
  `draw_cells`, on the command line (`--cell-selection`), in config files (`cell_selection:`)
  and on the result (`CreateClustersResult.cell_selection`, and the `cell_selection` key of the
  saved run record and of `diagnostics`). The values are unchanged (`"auto"`, `"medoid"`,
  `"centroid"`, `"random"`, `"distributed"`). The random and distributed choices also stand
  for their group, so "representative" described only part of the choices. The old
  name still works, with a `DeprecationWarning`: `representative=...`, `--representative`,
  a `representative:` config key and `result.representative`. Passing both names is an error.
  Run records written by earlier versions still load.
- **Two distributions are built from this repository.** `pip install climclusterpy` installs
  the full package (including PyTorch, GeoPandas and Cartopy); `pip install climclusterpy-base`
  installs the same code without them. Extras keep their names on both: `[lmnn]`,
  `[ecoregions]`, `[viz]`, `[mpi]`, `[all]`.
- The extra for the SPEI and potential-evapotranspiration features (`pyet`) is now called
  `[spei]`; `[features]` remains as an alias.
- `scripts/build_dists.sh` builds both distributions; CI builds and checks both.
- Documentation rewritten in the terms of the paper: sections renamed to "Background" and
  "Methods", the reconstruction check explained as a method with a worked example, patches and
  `npatch` introduced for models in general, shorter pages.
- The documentation leads with this model-independent input. The six-file LPJmL-FIT layout
  is described as a preset for that model, no longer as the default.
- `cell_selection="distributed"` no longer needs a field named `soil_code`: it works for any
  input.
- Documentation: wording revised.

### Fixed

- `cell_selection="distributed"` failed to write its grid when the time axis held ordinary
  (standard-calendar) dates.

## [0.5.1] - 2026-10-26

### Added

- `CreateClustersResult.features`: the per-cell feature table the cells were clustered on
  (`cell_id`, `latitude`, `longitude` and the filtered `feature_columns`, rows in the order of
  `labels`). With it, one call to `create_clusters` gives you the table to cut a tree at several
  cluster counts with `cluster_matrix`, to inspect, or to reuse, for any input including a
  `GenericInputs`. `None` when no feature table was built and for a result read back by
  `load_clusters`. `create_regions` returns it too.

## [0.5.0] - 2026-10-23

### Changed

- **Ecoregion training classes merge small ecoregions by default.** Metric learning draws
  several same-class neighbours for every cell, which a region with a handful of cells cannot
  supply. `create_clusters(supervision="ecoregions")` and `compute_supervision("ecoregions")`
  now merge every ecoregion with fewer than 10 cells on the grid into the nearest larger one
  (nearest by the smallest distance between their cells), preferring one of the same biome and
  realm within 1,500 km, then one of the same realm, then any, and only beyond 1,500 km when
  nothing large is nearer. On the global half-degree land grid this turns the 815
  Ecoregions2017 regions present into 623 classes, exactly the classes the published
  ecoregion results were trained on. Set `ecoregion_min_cells=0` for one class per ecoregion
  (the 0.4 behaviour). `create_regions(partition="ecoregions")` keeps the map unmerged unless
  `ecoregion_min_cells` is given.

### Added

- `climclusterpy.supervision.merge_small_ecoregions` (and `DEFAULT_MERGE_MAX_KM`), the merge
  on its own; `perform_ecoregion_assignment(min_cells=, max_merge_km=)`; the
  `--ecoregion-min-cells` option of `climclu create-clusters` / `create-regions` and
  `--min-cells` of `climclu supervision ecoregions`. Each merge is listed, with its distance
  and the rule that chose the target, in `ecoregion_merges_min<n>.csv` beside the labels.

### Fixed

- A cell centre on the border of two ecoregions, or equally near two when no polygon covers it,
  was given both, so the label table had more rows than the grid has cells (one extra row on the
  global grid). Each cell now keeps the lower id, with a warning.

## [0.4.0] - 2026-10-23

The first public release. Its public interface is smaller and consistent, which breaks code
written for 0.3. The migration table at the end of this section lists every replacement.

### Changed

- **Defaults now match the published method and are reproducible.** `create_clusters` and
  `cluster_matrix` learn the low-rank per-cell metric (`lmnn_mode="lowrank"`, rank 16 or the
  number of features if smaller) and use `seed=0`, so two identical calls give identical
  clusters (`seed=None` for an unseeded run). `create_regions` and `draw_cells` also default to
  `seed=0`. The supervision dendrogram uses `"complete"` linkage, like the clustering.
- **Global metric learning runs on PyTorch.** `lmnn_mode="global"` no longer uses the
  unmaintained `metric-learn` library, so the `[lmnn]` extra installs only `torch` and no longer
  holds scikit-learn below 1.8. Results of the global mode differ slightly from 0.3 (a different
  optimiser for the same objective). Its rank is set with `rank=` like the low-rank mode
  (`rank=None`: full rank). A requested rank above the number of features is lowered to it.
- **Smaller top level.** `climclusterpy` exports the workflow, its building blocks and their
  result types; lower-level functions are imported from their sub-package (`climclusterpy.io`,
  `.grid`, `.data`, `.timeseries`, `.preprocessing`). See the table below.
- `reconstruct_original_grid` also takes the mapping files directly (`registry=`,
  `id_mapping_csv=`, `compact_map_csv=`) and replaces `reconstruct`.
- Public names no longer carry implementation suffixes (`find_center_cell`,
  `extract_representative_cells`, `extract_distributed_cells`), and every random draw takes
  `seed=`.
- `climclusterpy.viz` lists its public functions in `__all__`; layout constants are imported
  from `climclusterpy.viz.style`.
- **Errors are raised instead of swallowed.** Steps that used to log a warning and carry on
  with partial or default results now stop with an error naming the input: opening an input
  file, a soil map without any valid cell, computing cluster centres and soil fields, attaching
  the cluster labels to the reduced grid, writing the report reconstruction needs, SPEI drought
  features (all columns used to become NaN), a failed `.clm` conversion of one file, and a
  failed panel in `create_comparison_plot`.
- **Settings through environment variables are prefixed and checked.** The performance knobs
  are `CLIMCLUSTERPY_CHUNK_TIME`, `CLIMCLUSTERPY_DISTRIBUTED_TIME_CHUNK`,
  `CLIMCLUSTERPY_DISTRIBUTED_EXPAND_THRESHOLD_GB` and `CLIMCLUSTERPY_DIRECT_READ` (formerly
  without the prefix, or `CCP_DIRECT_READ`); an invalid value raises an error naming the
  variable, and an old name that is still set is ignored with a warning. They are listed in the
  installation guide.
- Köppen–Geiger `use_last_n_years` now really selects the last years on non-standard calendars
  (e.g. `noleap`), and raises when the time axis holds no dates instead of using the whole
  record.

### Added

- `[mpi]` extra (`mpi4py`), which the MPI code paths always needed but never declared.
- The package is marked as typed (`py.typed`), and Python 3.13 is supported.
- Contributing guide, code of conduct, issue templates and a how-to-cite section.

### Removed

- `climclusterpy.workflows` (`run_clustering_pipeline`, `CreateClustersConfig`), a second,
  untested pipeline runner beside `create_clusters`.
- All argument aliases kept for 0.2 compatibility, and the `scenario` argument, which never had
  an effect.
- `reconstruct_original_grid(kind="cluster")`: `kind="output"` reads the package's own
  reduced-grid files as well.
- The `climclu reconstruct` command group; use `climclu reconstruct-grid`.
- Unused dependencies: `psutil`, `tqdm`, `seaborn`, `metric-learn`.
- The `MAX_TIME_STEPS` environment variable, which silently shortened the climate series before
  clustering. Select the period in the input instead.
- Development notes and local AI-assistant configuration are no longer part of the repository.

### Fixed

- **The "centroid" cell was chosen largely by its cell number.** When picking the member
  nearest the cluster's mean, the cell ids of both input tables were counted as features. This
  affected `create_clusters` whenever it uses the centroid (Euclidean mode, the global metric,
  `representative="centroid"`) and `create_regions` by default, in every earlier version.
  Medoid, random and distributed cells and the cluster membership itself were not affected.
  Reduced grids built with the centroid choice should be rebuilt.
- A failure while writing one variable of the reduced grid was logged and skipped, so a run
  could finish with model inputs missing. It now stops with an error naming the variable.
- Cells with missing feature values were dropped before hierarchical clustering, so labels no
  longer lined up with cells; they now raise an error naming them.
- An unevenly spaced axis in `convert_netcdf_to_clm` raised a `RuntimeError` (documented:
  `ValueError`) and was skipped with `strict=False`; the LPJmL converters would shift rows on such
  a file, so it now always raises `ValueError`. An explicit converter path that does not exist
  raises instead of falling back to another converter.
- Reconstruction from a distributed grid lost the time axis when a static variable followed a
  time-varying one, and dropped unknown cells silently; it now keeps the axis and refuses them.
- A label table naming cells that are not on the grid (including `-1`) placed them silently;
  it now raises. A label table without any cluster raises instead of crashing.
- Reduced-grid coordinates are written without a fill value, as intended.
- The source distribution now contains everything its test suite needs.
- Building the original-grid registry from an input without latitude/longitude axes raised an
  `ImportError`; it now raises a clear `ValueError`.

### Migrating from 0.3

| 0.3 | 0.4 |
|---|---|
| `climclusterpy.reconstruct(out, registry, id_mapping_csv=…, compact_map_csv=…, output_path=…)` | `climclusterpy.reconstruct_original_grid(out, registry=…, id_mapping_csv=…, compact_map_csv=…, output_dir=…)` (returns a `ReconstructResult`; `.path` is the file) |
| `climclusterpy.align_coords`, `.build_features` | `climclusterpy.preprocessing.align_coords`, `.build_features` |
| `climclusterpy.build_cluster_mean_timeseries`, `.compute_mean_timeseries` | the same names in `climclusterpy.timeseries` |
| `climclusterpy.calculate_grid_parameters`, `.create_native_grid_from_dataset`, `.create_regular_grid_from_dataset` | the same names in `climclusterpy.grid` |
| `climclusterpy.cell_index_in_grid`, `.read_lpjml_grid`, `.read_nc`, `.write_nc`, `.enforce_precision`, `.inspect_structure` | the same names in `climclusterpy.io` |
| `climclusterpy.standardize_coordinates`, `.standardize_dataset_coordinates` | the same names in `climclusterpy.data` |
| `climclusterpy.api`, `climclusterpy.viz` as attributes | `from climclusterpy import …`; `import climclusterpy.viz` |
| `cluster_matrix(mode="lmnn")` | `cluster_matrix(locally_weighted=True)` |
| `cluster_matrix(output_dim=r)`, `train_lmnn(output_dim=r)`, `run_lmnn_clustering(output_dim=r)` | `rank=r` |
| `create_clusters(supervision_traits=…)` | `supervision=…` |
| `reconstruct_original_grid(distributed_mapping_file=…)` | `distributed_mapping_csv=…` |
| `scenario=` (`create_clusters`, `create_regions`, `load_climate_and_soil_data`, `create_test_data*`) | removed; `create_test_data`'s second positional argument is now `n_cells` |
| `random_seed=` (`compute_mean_timeseries`, `build_cluster_mean_timeseries`, `sample_cluster_indices`, `extract_*_cells`) | `seed=` |
| `supervision.perform_ecoregion_assignment(cache_dir=…)` | removed (it was unused) |
| `timeseries.find_center_cell_xarray`, `.extract_distributed_cells_parallel`, `.extract_representative_cells_parallel` | `find_center_cell`, `extract_distributed_cells`, `extract_representative_cells` |
| `timeseries.get_most_common_soil_xarray` | `timeseries.get_most_common_soil` (accepts a Series, DataArray or array) |
| `timeseries.calculate_summary_statistics` | removed; use NumPy's `nanmean`/`nanstd`/`nanmin`/`nanmax` |
| `grid.reconstruct_multiple_files`, `.reconstruct_netcdf_from_clusters`, `.reconstruct_da_on_original`, `.parse_cluster_filename` | removed; use `reconstruct_original_grid` or `grid.reconstruct_output_netcdf` |
| `grid.create_cluster_id_mapping`, `.create_cluster_nc_files`, `.create_netcdf_from_dataset`, `.distributed_filename` | internal; use `grid.build_reduced_grid` / `grid.write_distributed_grid` |
| `clustering.lmnn.seed_all`, `.OversamplingDataset`, `.LocalMahalanobisLMNNLoss`, `.LocalWeightNetwork`, `.LocalMahalanobisMLP` | internal |
| `viz.MARGIN_*`, `viz.HGUTTER`, `viz.DPI_*`, … | `climclusterpy.viz.style.<name>` |
| `climclusterpy.workflows.run_clustering_pipeline(paths, config)` | removed; use `create_clusters` / `create_regions` |
| `climclu reconstruct output …`, `climclu reconstruct from-cluster-nc …` | `climclu reconstruct-grid …` |
| `climclu cluster hierarchical --mode lmnn` | `--locally-weighted` |
| `climclu create-clusters --supervision-traits …` | `--supervision …` |

## [0.3.1] - 2026-10-21

No computation changed; this release only defines which import paths are public.

### Changed

- **Public = importable from `climclusterpy` or from one of its concept packages**
  (`climclusterpy.data`, `.features`, `.supervision`, `.clustering`, `.clustering.lmnn`, `.grid`,
  `.timeseries`, `.io`, `.preprocessing`, `.viz`). Each package's `__all__` is its list; the
  modules inside them are internal.
- The latitude/longitude name lists are defined once, in `climclusterpy.data`
  (`LAT_NAMES`, `LON_NAMES`).

### Added

- Building blocks that were previously only reachable through internal modules are exported from
  their package, among them the per-cell metric-learning networks and trainers
  (`climclusterpy.clustering.lmnn`, loaded lazily so the package still imports without torch),
  `InputCheck`, `regrid_to_reference`, `monthly_climatology_from_daily`, `to_celsius`,
  `select_representative_by_features`, `create_netcdf_from_dataset` and
  `mask_regions_by_assignment`.

## [0.3.0] - 2026-10-21

### Added

- **Reduced-grid round trip:** `build_reduced_grid` and `create_native_grid_from_dataset` write
  each reduced cell at the coordinates of the cell whose climate it carries;
  `convert_netcdf_to_clm` turns the result into LPJmL `.clm` inputs, refusing unevenly spaced axes
  (the LPJmL converters would silently shift rows); `calculate_grid_parameters` and
  `create_regular_grid_from_dataset` are public.
- **Drawn cell choices:** `representative="random"` and `representative="distributed"` on
  `create_clusters`, and `draw_cells` for the draw alone.
- **Existing maps as the partition:** `create_regions` (and `climclu create-regions`) builds a
  reduced grid from a categorical map without learning a distance.
- **Reusable learned metrics:** `load_metric`, `LearnedMetric` and `learned_metric=` so a trained
  distance is never retrained to recluster; `seed=` for reproducible training; a low-rank
  per-cell metric (`lmnn_mode="lowrank"`); `return_distance_matrix=` / `return_model=` on
  `cluster_matrix`.
- **Inputs from other vegetation models:** `GenericInputs`, `ClimateField`, `StaticField`.
- **Working with runs:** `check_inputs` (a pre-flight check before a long run), `load_clusters`
  (reload a finished run), `subset_inputs` (cut any other model input to the reduced grid),
  `write_fields=`, `CreateClustersResult.slot_sources`, `DataRegistry.save/load/from_soil_code`.
- `supervision=` accepts labels you already have; `supervision="ecoregions"` with a shapefile;
  `supervision_linkage=`.
- `climclusterpy.set_verbosity(...)`: all progress output goes through `logging`.

### Changed

- **Medoid and centroid cells are written at their own latitude by default**
  (`placement="native"`). The old cluster-centre placement could move a cell's climate by up to
  107° of latitude.
- One name per argument across the API; arguments that used to be silently ignored now raise
  (for example `output_dim` in a per-cell metric mode, which used to give a full-rank metric).
- Distributed grids read only the cells they need (about 55× faster on a global daily forcing).

### Fixed

- A fresh install could not run the `climclu` command (`click`, `PyYAML` and `dask` were not
  declared dependencies).
- Results that were silently wrong: reconstruction accepted model output and mapping files from
  different runs; Kelvin temperatures were not converted in the climate summaries; daily data
  with standard-calendar dates lost its monthly features; missing values reached the forcing
  file; nearest-cell mapping had no distance limit; invalid cluster counts were accepted; a
  re-run into the same folder kept the previous run's position table; cached results were reused
  for different inputs.
- `selection_method="random"` was not reproducible with `n_jobs > 1`;
  `reconstruct_from_distributed` refused real model output.
- `GenericInputs` without soil produced a soil file of fill values.
- Many error messages now name the problem and the fix.

## [0.2.0] - 2026-07-28

A breaking reorganization into a lean library fronted by two function calls.

### Added

- `create_clusters(climate_input, n_clusters, ...)`: climate/soil input in, model-ready reduced
  grid out, in Euclidean or locally-weighted metric-learning mode.
- `reconstruct_original_grid(model_output, clusters=...)`: reduced-grid model output back onto
  the original grid.
- Medoid representatives (`representative="auto"` picks them when features are available) and
  trait-based supervision read from vegetation-model output.

### Changed

- `cluster()` is now `cluster_matrix()`.
- The package is organized by concept:

  | 0.1.0 | 0.2.0 |
  |---|---|
  | `climclusterpy.netcdf` | `climclusterpy.io` |
  | `climclusterpy.processing` | `climclusterpy.grid` (+ `climclusterpy.io.clm`) |
  | `climclusterpy.pipelines.create_clusters(paths, config)` | `climclusterpy.workflows.run_clustering_pipeline(paths, config)` |
  | `climclusterpy.clustering.{koppen_geiger,ecoregions,output_hierarchical}` | `climclusterpy.supervision.{koppen_geiger,ecoregions,traits}` |

### Removed

- Experiment drivers, paper-figure scripts and the `[tuning]` extra (moved to a separate research
  repository).

### Fixed

- A latent `NameError` in the reconstruction path of the orchestrator.
- A hard-coded install path in the CLM converter.

## [0.1.0] - 2026-07-27

First packaged release.

### Added

- `src`-layout package with a light core and optional extras (`[lmnn]`, `[ecoregions]`, `[viz]`,
  `[features]`, `[all]`, `[docs]`, `[dev]`).
- Public API facades, the `climclu` command line, a test suite, Sphinx documentation and a GitLab
  CI pipeline (lint, tests, build, docs).

### Changed

- The vendored plotting helpers replace the `lpjmlfitpy` dependency.

### Fixed

- SPEI features fail loudly when their optional dependency is missing.
- Reconstruction at high cluster counts.
