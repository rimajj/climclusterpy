# climclusterpy

<p align="center"><img src="https://raw.githubusercontent.com/rimajj/climclusterpy/main/docs/src/_static/logo-wordmark.svg" alt="climclusterpy" width="420"></p>

[![PyPI](https://img.shields.io/pypi/v/climclusterpy-base.svg)](https://pypi.org/project/climclusterpy-base/)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/rimajj/climclusterpy/blob/main/LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![CI](https://github.com/rimajj/climclusterpy/actions/workflows/ci.yml/badge.svg)](https://github.com/rimajj/climclusterpy/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-rimajj.github.io-blue.svg)](https://rimajj.github.io/climclusterpy/)

**Ecologically informed clustering of climate and static fields for reduced model grids.**

`climclusterpy` divides the cells of a model's grid into groups of similar climate and
static fields (soil, elevation, land cover, ...). The model is run on one or a few cells of
each group, written as a *reduced grid*, and every original cell then receives the output
simulated for its group. The input is any set of gridded climate fields and static fields,
under the names the model uses. It was developed with the vegetation model LPJmL-FIT: its
six-file input layout is accepted as it is, and the reduced grid can be converted to
LPJmL's `.clm` input format.

The package has three parts:

- It summarises daily or monthly climate and static fields into ecological features.
- It clusters the cells under the Euclidean distance, or under a distance learned from a
  supervision signal by locally weighted large-margin nearest-neighbour (LMNN) metric
  learning. The supervision can be Köppen–Geiger classes computed from the climate, an
  ecoregion map, or traits from a previous model run.
- It writes the reduced grid as model-ready NetCDF files together with the cell mappings,
  and reconstructs the full-resolution output from the model's results.

Two calls cover the whole workflow:

```python
from climclusterpy import create_clusters, reconstruct_original_grid

# 1. Reduce the grid: writes model-ready NetCDFs and the mapping CSVs.
clusters = create_clusters(
    climate={"temperature": "/data/tas.nc", "precipitation": "/data/pr.nc"},
    static={"soil": ("/data/soil.nc", "categorical")},
    n_clusters=2000,
)

# ... run the model on clusters.netcdf_files ...

# 2. Give every original cell the output simulated for its group.
full = reconstruct_original_grid("vegc_output.nc", clusters=clusters)
```

`create_clusters` reads the whole climate input. On a large grid, run it as a batch job on
a compute node, not on a login node: a global half-degree grid with daily forcing for 119
years needs about 35 GB of memory. The installation guide gives measured numbers and a
Slurm example ("Memory, time and threads"), and the page "What a reduced grid cannot
represent" lists the model features that do not work on a reduced grid (river routing,
land use without further steps).

With `locally_weighted=True`, the package learns the distance before clustering. Without
`supervision_data`, it computes Köppen–Geiger classes from the climate input and needs no
extra data. The following call supervises the metric with traits from a previous model run:

```python
clusters = create_clusters(
    climate={"temperature": "/data/tas.nc", "precipitation": "/data/pr.nc"},
    n_clusters=2000,
    locally_weighted=True,
    supervision_data="/data/model_output/trait_grids",  # or a per-cell CSV
    supervision=["vegc", "height"],
)
```

## Installation

Requires Python 3.11 or later. Create a virtual environment, then install from PyPI:

```bash
python -m venv climclusterpy-env
source climclusterpy-env/bin/activate
pip install climclusterpy-base
```

Optional features are extras in square brackets, for example
`pip install "climclusterpy-base[lmnn]"`; `pip install climclusterpy` installs the package
with PyTorch, GeoPandas and Cartopy:

| Extra | Installs | Install it when you want to |
|---|---|---|
| `[lmnn]` | PyTorch | cluster with a learned distance (`locally_weighted=True`) |
| `[ecoregions]` | GeoPandas | use ecoregions or other polygons from a shapefile |
| `[viz]` | Cartopy | draw maps of the clusters |
| `[spei]` | pyet | add drought-index (SPEI) features |
| `[all]` | all of the above | have every optional feature |

The [installation page](https://rimajj.github.io/climclusterpy/install.html)
has the details. To change the code, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Input requirements

You describe the input with four arguments of `create_clusters`, `create_regions` and
`check_inputs`:

| Argument | What it is |
|---|---|
| `climate` | `{name: path}`, at least one NetCDF with a `time` dimension, under any names |
| `static` | *(optional)* `{name: (path, kind)}`, fields without a time axis; `kind` is `"categorical"` for a class code (one-hot encoded) or `"continuous"` for a measurement |
| `land_mask` | *(optional)* a NetCDF marking the cells to cluster (non-zero, not missing) |
| `grid` | *(optional)* the model's own cell list, a CSV with `lat` and `lon` columns |

With neither `land_mask` nor `grid`, the package clusters every cell where all fields have
data. You can also build the description first and pass it as one object:

```python
from climclusterpy import GenericInputs, create_clusters

spec = GenericInputs(
    climate={"temperature": "/data/tas.nc", "precipitation": "/data/pr.nc"},
    static={"soil": ("/data/soil.nc", "categorical"), "elevation": ("/data/dem.nc", "continuous")},
    grid="/data/gridlist.csv",
)
clusters = create_clusters(spec, n_clusters=2000)
```

- A climate field recognised as temperature, precipitation, short- or long-wave
  radiation or relative humidity (by its name or its variable's, e.g. `tas`, `pr`,
  `rsds`) gets features of its own and is unit-checked. Temperature must be in °C or K,
  precipitation per time step (mm/month or mm/day, not a flux in kg m⁻² s⁻¹), radiation
  in W m⁻² and humidity in %. Temperature and precipitation together also give the
  Köppen–Geiger features. Any other field is summarised generically by its annual mean
  (or sum), spread and monthly cycle.
- Every file must be on the same latitude–longitude grid. Coordinates may be called
  `latitude`/`lat`/`Latitude`/`LAT` and `longitude`/`lon`/`Longitude`/`LON`; longitudes in
  0–360° are converted to −180–180°.
- The data can be monthly or daily, with the same time axis in every climate file. Give the
  time axis real dates (CF `units`/`calendar`); the months then come from the dates, and
  dated monthly data that leaves out a calendar month is refused. Without dates, monthly
  data is cut into blocks of 12 and must start in January and cover whole years.
- The package does not fill missing values. A cell with no climate at all, or with climate
  at some time steps and none at others, stops the run with an error naming the field and
  cells. So does a categorical static field with no value in a cell to cluster.
- The reduced-grid files written for your model carry your values unchanged, in your
  units, each field under its own name.

Before a long run, call `check_inputs(climate={...}, static={...})`. It reports every
problem above, including gaps in the climate, without building anything.

For the LPJmL-FIT file layout, you can pass a directory that holds `temperature.nc`,
`precipitation.nc`, `short_wave_radiation.nc`, `long_wave_radiation.nc`, `soil_code.nc` and
`soil_depth.nc` (and optionally `humid.nc`) as it is, `create_clusters("/data/lpjml_input", ...)`,
or as a `DataPaths`. In this layout the soil code defines the land cells: a cell exists where
its soil code is present and not 0, which LPJmL reads as "no soil".

[Prepare the input files](https://rimajj.github.io/climclusterpy/howto/inputs.html)
gives the full rules, including the edge cases the code does not guard against.

## What `create_clusters` does

| Step | What happens |
|---|---|
| **Input** | `climate=` / `static=` / `land_mask=` / `grid=`, a `GenericInputs`, or the LPJmL-FIT file layout |
| **Features** | ecological summaries (annual means, seasonality, Köppen diagnostics, soil) → standardize → de-correlate → PCA-filter |
| **Supervision** *(LMNN only)* | model-output traits (NetCDF directory or per-cell CSV, detected automatically) or Köppen–Geiger from the climate itself |
| **Clustering** | agglomerative, under plain Euclidean distance or the learned LMNN metric |
| **Cell selection** | the cells the model is run on in each group: the medoid under the learned distance, the member nearest the group centroid (the default without a learned distance), one cell drawn at random, or several cells drawn at random so that the group's patches are distributed over them (`cell_selection="medoid"`, `"centroid"`, `"random"` or `"distributed"`) |
| **Output** | one NetCDF per input variable on the reduced grid, plus the mapping files and a run record (listed below) |

The returned `CreateClustersResult` holds the written files, the per-cell labels, the
mapping CSVs and the grid description. You can pass it directly to `reconstruct_original_grid`,
which also accepts a single file, a list, or a whole directory of model output. Each original
cell gets the output of its group; the group's cell in the model output is found by its
coordinates (within a quarter of a grid step).

### Output files

`create_clusters` writes everything into `output_dir` (default `./climcluster_output`). For `K` clusters, the files are:

| File | What it is |
|---|---|
| `<variable>_<K>_clusters_….nc` | one NetCDF per input field, under its own name, on the reduced grid; this is what the vegetation model runs on |
| `cluster_labels_with_coords_nr_of_clusters_<K>.csv` | every original cell: `cell_id, latitude, longitude, cluster_label` |
| `cluster_id_mapping_<K>.csv` | which reduced-grid cell stands for which original cells (not written for `"distributed"`) |
| `cluster_compact_map_<K>.csv` | where each group sits on the reduced grid (row and column span) (not written for `"distributed"`) |
| `cluster_distributed_mapping_<K>.csv` | `"distributed"` only: where each drawn cell sits on the written grid |
| `selected_cells_<K>.csv` | which original cells were simulated for each cluster |
| `latitude_adjustments_<K>.csv` | the latitude each cluster was meant to sit at and the latitude it was written at (not written for `"distributed"`) |
| `cell_placement_<K>.csv` | each selected cell's own coordinates and the grid position it was written to (same latitude, packed longitude); not written for `"distributed"` |
| `original_grid.nc` | the original grid's coordinates, cell ids and land mask |
| `climclusterpy_run.json` | the run record that `load_clusters` reads |
| `supervision/` | LMNN mode only: the supervision labels the metric was trained on (a table passed in from outside is copied here) |
| `learned_metric/` | written when the run trains a metric; `load_metric` reads it back |
| `partition/` | `create_regions` only: the Köppen–Geiger or ecoregion partition it computed |

The NetCDF file names encode `K`, the number of written cells and the cell choice, for
example `temperature_67_clusters_clustering_ncells_67_representative_euclidean.nc`. Read
them from `clusters.netcdf_files` instead of building them yourself.

## Restore a result in a later session

A model run can take days. `load_clusters` restores the result from its output folder:

```python
from climclusterpy import load_clusters, reconstruct_original_grid

clusters = load_clusters("./clusters_2000")  # the output_dir of create_clusters
full = reconstruct_original_grid("vegc.nc", clusters=clusters)

# or in one step:
full = reconstruct_original_grid("vegc.nc", clusters="./clusters_2000")
```

You can move or copy the folder as a whole, because the paths inside it are relative.

## Less output

To keep only warnings and errors in a long batch run, set the verbosity:

```python
import climclusterpy

climclusterpy.set_verbosity("warning")  # or "quiet"; "info" (a few lines per run) is the default
climclusterpy.set_verbosity("debug")  # every step in detail
```

The messages go through Python's `logging` under the `"climclusterpy"` logger, so your own
`logging.basicConfig(...)` takes them over.

## Building blocks

To run the steps yourself, import the individual functions:

```python
from climclusterpy import cluster_matrix, compute_supervision, reconstruct_original_grid
```

Cluster a feature matrix that you built:

```python
import numpy as np
from climclusterpy import cluster_matrix

X = np.random.default_rng(0).normal(size=(120, 8))  # 120 cells × 8 features
result = cluster_matrix(X, n_clusters=7, locally_weighted=False, standardize=True)
result.labels  # cluster label per cell, shape (120,)
result.to_frame()  # DataFrame: cell metadata + cluster_label
```

To learn a metric first, which needs `[lmnn]`:

```python
import numpy as np
from climclusterpy import cluster_matrix

X = np.random.default_rng(0).normal(size=(120, 8))
y = np.random.default_rng(1).integers(0, 3, size=120)  # supervision, aligned to X rows
result = cluster_matrix(X, n_clusters=7, locally_weighted=True, supervision=y)
# default: the low-rank per-cell metric (lmnn_mode="lowrank"), seed=0 for reproducible results
```

To build a supervision signal on its own, use `compute_supervision`. It accepts climate
(Köppen–Geiger), model-output traits or an ecoregions shapefile. This example uses output traits:

```python
import numpy as np, pandas as pd
from climclusterpy import compute_supervision

traits = pd.DataFrame(
    {
        "cell_id": np.arange(120),
        "latitude": np.random.default_rng(0).uniform(-60, 80, 120),
        "longitude": np.random.default_rng(1).uniform(-180, 180, 120),
        "vegc": np.random.default_rng(2).normal(5, 2, 120),
        "height": np.random.default_rng(3).normal(15, 5, 120),
    }
)
sup = compute_supervision(
    "output",
    features=traits,
    cell_ids=traits["cell_id"],
    latitudes=traits["latitude"],
    longitudes=traits["longitude"],
    continuous_cols=["vegc", "height"],
    supervision_granularity=7,
)
sup.n_classes  # number of supervision classes
# Köppen–Geiger:  compute_supervision("koppen_geiger", features=monthly_climatology)
# Ecoregions:     compute_supervision("ecoregions", registry=DataRegistry.from_mask("land_mask.nc"),
#                                     ecoregions_shapefile="Ecoregions2017.shp")
```

If you have neither a `CreateClustersResult` nor its output folder, for example because an
older version built the grid, you can reconstruct from the mapping CSVs. The function rebuilds the original-grid description from whatever defined the cells
when you made the grid: the land mask, the cell list, or for the LPJmL-FIT layout the soil
code:

```python
from climclusterpy import DataRegistry, reconstruct_original_grid

registry = DataRegistry.from_mask("/data/land_mask.nc")
# or DataRegistry.from_cell_list("gridlist.csv"), DataRegistry.from_soil_code("soil_code.nc"),
# or DataRegistry.load("clusters_67/original_grid.nc") for a run that saved one

result = reconstruct_original_grid(
    "vegc_clustered.nc",  # output simulated on the cluster grid
    registry=registry,
    id_mapping_csv="cluster_id_mapping_67.csv",
    compact_map_csv="cluster_compact_map_67.csv",
    output_dir="reconstructed",
)
result.path  # reconstructed/vegc_clustered_reconstructed.nc
```

The [tutorials](https://rimajj.github.io/climclusterpy/tutorials/index.html) run all of this from top to bottom on small example data that the package writes, right after `pip install`. Their scripts are in [`examples/`](https://github.com/rimajj/climclusterpy/blob/main/examples); start with
[`example_0_one_call_roundtrip.py`](https://github.com/rimajj/climclusterpy/blob/main/examples/example_0_one_call_roundtrip.py).

## Other tools

| Function | What it is for | Where |
|---|---|---|
| `create_regions` | Builds the reduced grid from a map you already have (Köppen–Geiger classes, an ecoregion shapefile, your own label table). It learns no distance and does no clustering, so it is the cheapest route. | [reference](https://rimajj.github.io/climclusterpy/reference/api.html) |
| `load_metric` | Loads a trained distance metric (every `create_clusters` run with a learned metric saves one), so that you can cluster under it again with `learned_metric=` without retraining. | [reference](https://rimajj.github.io/climclusterpy/reference/api.html) |
| `subset_inputs` | Cuts any other model input (NetCDF, LPJmL `.clm`/`.clm.json`/raw) down to the reduced grid's cells and keeps its format. `slot_sources` records where each cell sits and whose data it carries. | [how-to](https://rimajj.github.io/climclusterpy/howto/cell_selection.html) |
| `draw_cells` | Previews which cells `cell_selection="random"` and `"distributed"` would pick, without building a grid. | [how-to](https://rimajj.github.io/climclusterpy/howto/cell_selection.html) |
| `check_inputs` | Checks the input grids, units, time axis and missing values before a long run and returns a report. | [how-to](https://rimajj.github.io/climclusterpy/howto/inputs.html) |
| `build_reduced_grid` | Writes a reduced grid from a per-cluster timeseries dataset, with each cell at its own coordinates on the source grid's lattice. | [reference](https://rimajj.github.io/climclusterpy/reference/grid.html) |
| `convert_netcdf_to_clm` | Converts the reduced-grid NetCDFs into LPJmL's `.clm` input files. It needs LPJmL's `cdf2clm` and `cdf2soil` tools. | [reference](https://rimajj.github.io/climclusterpy/reference/grid.html) |

The [reference](https://rimajj.github.io/climclusterpy/reference/index.html)
lists which of several similar functions to use.

## Command-line interface

The `climclu` command covers the main workflow and the building blocks:
`create-clusters`, `create-regions`, `reconstruct-grid`, `cluster` and `supervision`.
It does not cover `draw_cells`, `subset_inputs`, `load_metric`, the grid builders or the
CLM conversion. Use the Python API for those.

```bash
climclu --help

# the two headline commands
climclu create-clusters --climate temperature=/data/tas.nc --climate precipitation=/data/pr.nc \
    --static soil=/data/soil.nc:categorical --n-clusters 2000 --output-dir ./clusters
# the LPJmL-FIT file layout as a directory, with a learned metric
climclu create-clusters /data/lpjml_input -k 2000 --locally-weighted \
    --supervision-data /data/model_output/trait_grids \
    --supervision vegc,height
climclu reconstruct-grid vegc_output.nc --clusters-dir ./clusters
# alternative, for a folder without a run record (made by an older version):
climclu reconstruct-grid vegc_output.nc --clusters-dir ./clusters -k 2000 \
    --input-config inputs.json

# building blocks
climclu cluster hierarchical --features-csv features.csv --n-clusters 7 --standardize
climclu supervision koppen-geiger --features-csv monthly_climatology.csv
```

## Documentation

The documentation is built with Sphinx (Diátaxis layout) from `docs/src/`. To build it, run:

```bash
pip install -e '.[docs]'
sphinx-build -W docs/src docs/_build/html   # open docs/_build/html/index.html
```

- Tutorials: walkthroughs on synthetic data.
- How-to guides: install, prepare the input files, choose a mode, attach supervision,
  choose the simulated cells, reconstruct.
- Reference: the public API and the command line.
- Background: the design and the methods, including how a reconstruction is checked.

## Package layout

```
climclusterpy/
├── api/           # the functions behind the top-level interface (one module per step)
├── cli.py         # the `climclu` command line
├── data/          # loading, coordinates, the cell-identity registry
├── features/      # ecological summaries, filtering, climatology, trait ingest
├── supervision/   # class labels: Köppen–Geiger, ecoregions, model-output traits
├── clustering/    # hierarchical clustering; lmnn/ metric learning; medoid selection
├── timeseries/    # per-group mean, selected-cell and distributed extraction
├── grid/          # build the reduced grid; reconstruct the original one
├── io/            # NetCDF read/write; LPJmL CLM conversion
├── preprocessing/ # coordinate alignment, region masking by Köppen–Geiger class or ecoregion
└── viz/           # plotting helpers
```

Experiment drivers, paper figures and the metric-learning study are kept in a separate
research repository that installs this package and calls only its public API.

## Contributing

Bug reports, questions and merge requests are welcome. See the
[contributing guide](https://github.com/rimajj/climclusterpy/blob/main/CONTRIBUTING.md) and the [code of conduct](https://github.com/rimajj/climclusterpy/blob/main/CODE_OF_CONDUCT.md).
Changes between versions are listed in the [changelog](https://github.com/rimajj/climclusterpy/blob/main/CHANGELOG.md).

## How to cite

If you use `climclusterpy` in published work, please cite the software. The metadata are in
[`CITATION.cff`](https://github.com/rimajj/climclusterpy/blob/main/CITATION.cff); GitHub shows a ready-made citation from it ("Cite this repository"), and
`cffconvert` turns it into BibTeX:

```bibtex
@software{climclusterpy,
  author  = {Priesner, Jamir},
  title   = {climclusterpy: ecologically informed clustering of climate and soil grids
             for reduced vegetation-model runs},
  url     = {https://github.com/rimajj/climclusterpy},
  version = {1.0.0},
  year    = {2026},
}
```

## License

MIT. See [LICENSE](https://github.com/rimajj/climclusterpy/blob/main/LICENSE).
