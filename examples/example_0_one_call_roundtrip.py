#!/usr/bin/env python3
"""Tutorial 0: reduce a grid, run a model on the reduced grid, rebuild the full grid.

Runs right after installation, with the core dependencies only::

    python example_0_one_call_roundtrip.py

It writes everything into ``./tutorial_output`` so you can look at the files afterwards.
"""

import xarray as xr

import climclusterpy as ccp

# Step 1: write the example input and look at one of its files.
example = ccp.write_example_inputs("tutorial_output/input")
print(xr.open_dataset(example.climate["temperature"]))

# Step 2: reduce the grid to 6 cells.
clusters = ccp.create_clusters(
    climate=example.climate,
    static=example.static,
    n_clusters=6,
    output_dir="tutorial_output/clusters",
)

# Step 3: run the model on the reduced grid. Here a stand-in writes the "output".
model_output = ccp.run_toy_model(clusters, "tutorial_output/model_output.nc")

# Step 4: put the model output back on the full grid.
full = ccp.reconstruct_original_grid(
    model_output, clusters=clusters, output_dir="tutorial_output/reconstructed"
)
print(f"Reconstructed file: {full.path}")
