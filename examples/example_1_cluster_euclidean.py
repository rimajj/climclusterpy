#!/usr/bin/env python3
"""Tutorial 1: build a feature table yourself and cluster it.

Runs right after installation, with the core dependencies only::

    python example_1_cluster_euclidean.py

It writes everything into ``./tutorial_output``.
"""

import climclusterpy as ccp
from climclusterpy.data import DataPaths, load_climate_and_soil_data
from climclusterpy.features import (
    combine_features,
    summarize_climate_features,
    summarize_soil_features,
)

# Example data: four climate fields and two soil fields on an 8 x 8 grid.
example = ccp.write_example_inputs("tutorial_output/input")

# Step 1: read the files.
datasets, registry = load_climate_and_soil_data(DataPaths(**example.paths))

# Step 2: describe every cell by features (one row per cell, one column per feature).
climate = summarize_climate_features(datasets, registry, variables=["tas", "pr"])
soil = summarize_soil_features(datasets, registry, soil_vars=["soil_depth"])
table = combine_features(climate, soil)

# Step 3: choose five features and group the cells into 6 clusters.
columns = ["tas_mean_annual", "tas_seasonality", "pr_mean_annual", "pr_cv_monthly", "soil_depth"]
result = ccp.cluster_matrix(table, n_clusters=6, feature_columns=columns, standardize=True)

# Step 4: save the cluster of every cell and show the clusters as a map.
labels = result.to_frame()
labels.to_csv("tutorial_output/tutorial1_clusters.csv", index=False)
print(labels.pivot(index="latitude", columns="longitude", values="cluster_label"))
