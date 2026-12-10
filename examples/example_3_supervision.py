#!/usr/bin/env python3
"""Tutorial 3: make the class labels for a learned distance yourself.

Runs right after installation, with the core dependencies only::

    python example_3_supervision.py

It writes everything into ``./tutorial_output``.
"""

import climclusterpy as ccp
from climclusterpy.data import DataPaths, load_climate_and_soil_data
from climclusterpy.features import build_trait_features_df, summarize_climate_features
from climclusterpy.supervision import KG_LABELS

example = ccp.write_example_inputs("tutorial_output/input")
datasets, registry = load_climate_and_soil_data(DataPaths(**example.paths))

# Labels 1: the Koeppen-Geiger climate zone of every cell.
climate = summarize_climate_features(datasets, registry, variables=["tas", "pr"])
zones = ccp.compute_supervision(
    "koppen_geiger", features=climate, output_dir="tutorial_output/labels"
)
print(zones.labels["cluster_label"].map(KG_LABELS).value_counts())

# Labels 2: groups of cells where an earlier model run simulated similar output.
folder = ccp.write_example_model_output("tutorial_output/full_grid_model_output")
outputs = build_trait_features_df(folder, registry, traits=["vegc", "height"])
groups = ccp.compute_supervision(
    "output",
    features=outputs,
    cell_ids=outputs["cell_id"],
    latitudes=outputs["latitude"],
    longitudes=outputs["longitude"],
    continuous_cols=["vegc", "height"],
    supervision_granularity=4,
    output_dir="tutorial_output/labels",
)
print(groups.labels["cluster_label"].value_counts())
print("Label files:", zones.labels_csv, groups.labels_csv)
