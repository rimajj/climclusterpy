#!/usr/bin/env python3
"""Tutorial 4: rebuild the full grid in a later session and look at the result.

Runs right after installation, with the core dependencies only::

    python example_4_reconstruct.py

It writes everything into ``./tutorial_output``.
"""

import xarray as xr

import climclusterpy as ccp

# Session 1: make the reduced grid, as in Tutorial 0.
example = ccp.write_example_inputs("tutorial_output/input")
ccp.create_clusters(
    climate=example.climate,
    static=example.static,
    n_clusters=6,
    output_dir="tutorial_output/clusters",
)

# Session 2, after the model run: reload what create_clusters wrote.
clusters = ccp.load_clusters("tutorial_output/clusters")
model_output = ccp.run_toy_model(clusters, "tutorial_output/model_output.nc")
full = ccp.reconstruct_original_grid(
    model_output, clusters=clusters, output_dir="tutorial_output/reconstructed"
)

# Look at the result: the cluster of every cell, and the value it received.
print(clusters.labels.pivot(index="latitude", columns="longitude", values="cluster_label"))
with xr.open_dataset(full.path) as ds:
    print(ds["vegc"].isel(time=0).values.round(1))
