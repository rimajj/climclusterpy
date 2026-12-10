#!/usr/bin/env python3
"""Tutorial 2: cluster with a learned distance.

Needs PyTorch, which the full package installs (or the ``[lmnn]`` extra)::

    python example_2_cluster_lmnn.py

It writes everything into ``./tutorial_output``.
"""

import warnings

# PyTorch makes a temporary folder when it loads and never closes it; with ``python -W default``
# Python reports that at exit. It is harmless and not from climclusterpy.
warnings.filterwarnings("ignore", message="Implicitly cleaning up", category=ResourceWarning)

try:
    import torch  # noqa: F401
except ImportError:
    print('PyTorch is missing: pip install "climclusterpy[lmnn]"')
    raise SystemExit(0)

import climclusterpy as ccp

example = ccp.write_example_inputs("tutorial_output/input")

# Run 1: climate zones, computed from the climate input, guide the distance.
by_zones = ccp.create_clusters(
    climate=example.climate,
    static=example.static,
    n_clusters=6,
    locally_weighted=True,
    output_dir="tutorial_output/clusters_by_zones",
)
print(by_zones.selected_cells)

# Run 2: the output of an earlier model run on the full grid guides the distance.
model_output = ccp.write_example_model_output("tutorial_output/full_grid_model_output")
by_output = ccp.create_clusters(
    climate=example.climate,
    static=example.static,
    n_clusters=6,
    locally_weighted=True,
    supervision_data=model_output,
    supervision=["vegc", "height"],
    output_dir="tutorial_output/clusters_by_output",
)
print(by_output.selected_cells)
