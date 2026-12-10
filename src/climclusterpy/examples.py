"""Example data and a stand-in model, so the tutorials run right after installation.

:func:`write_example_inputs` writes a small set of climate and soil NetCDF files, and
:func:`run_toy_model` plays the part of the vegetation model between
:func:`~climclusterpy.create_clusters` and
:func:`~climclusterpy.reconstruct_original_grid`. :func:`write_example_model_output` writes
invented output of an earlier model run on the full grid, for the tutorials that use model
output as supervision::

    import climclusterpy as ccp

    example = ccp.write_example_inputs("example_input")
    clusters = ccp.create_clusters(
        climate=example.climate, static=example.static, n_clusters=6, output_dir="clusters"
    )
    model_output = ccp.run_toy_model(clusters, "model_output.nc")
    full = ccp.reconstruct_original_grid(model_output, clusters=clusters)

Both use the core dependencies only. The data are invented: smooth gradients with a
seasonal cycle and some noise, on a regular half-degree grid.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xarray as xr

__all__ = ["ExampleInputs", "run_toy_model", "write_example_inputs", "write_example_model_output"]


@dataclass
class ExampleInputs:
    """The files :func:`write_example_inputs` wrote.

    Attributes
    ----------
    folder : str
        The folder holding the files.
    climate : dict
        ``{"temperature": path, "precipitation": path, "short_wave_radiation": path,
        "long_wave_radiation": path}``, ready for ``create_clusters(climate=...)``.
    static : dict
        ``{"soil_code": (path, "categorical"), "soil_depth": (path, "continuous")}``, ready
        for ``create_clusters(static=...)``.
    paths : dict
        Every file by name, without the kind: the same six names the LPJmL-FIT layout uses,
        so ``create_clusters(example.folder, ...)`` and ``DataPaths(**example.paths)`` work
        too.
    """

    folder: str
    climate: dict = field(default_factory=dict)
    static: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)


def write_example_inputs(
    folder: str = "climclusterpy_example_input",
    *,
    n_lat: int = 8,
    n_lon: int = 8,
    n_years: int = 2,
    step: str = "monthly",
    seed: int = 0,
) -> ExampleInputs:
    """Write a small invented climate and soil input and return where the files are.

    Parameters
    ----------
    folder : str, optional
        Where to write; created if needed. Existing example files in it are replaced.
    n_lat, n_lon : int, optional
        Size of the grid (half-degree cells from 40° N, 10° E). Every cell has data.
    n_years : int, optional
        Length of the record, from January 2001.
    step : {"monthly", "daily"}, optional
        Monthly means and totals (the default, small and fast) or daily values on a
        365-day calendar.
    seed : int, optional
        Seed of the noise; the same seed writes the same files.

    Returns
    -------
    ExampleInputs
        The file paths, grouped the way :func:`~climclusterpy.create_clusters` takes them.

    Notes
    -----
    Temperature is in °C, precipitation in mm per time step, radiation in W m-2. The files
    are: ``temperature.nc``, ``precipitation.nc``, ``short_wave_radiation.nc``,
    ``long_wave_radiation.nc`` (dimensions ``time, latitude, longitude``), ``soil_code.nc``
    (three classes) and ``soil_depth.nc`` (metres).
    """
    if step not in ("monthly", "daily"):
        raise ValueError(f"step must be 'monthly' or 'daily'; got {step!r}.")
    if min(n_lat, n_lon, n_years) < 1:
        raise ValueError("n_lat, n_lon and n_years must be at least 1.")
    folder = os.path.abspath(folder)
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    lat = 40.0 + 0.5 * np.arange(n_lat)
    lon = 10.0 + 0.5 * np.arange(n_lon)
    if step == "monthly":
        time = xr.date_range(
            "2001-01-01", periods=12 * n_years, freq="MS", calendar="noleap", use_cftime=True
        )
        days = 30.4
    else:
        time = xr.date_range(
            "2001-01-01", periods=365 * n_years, freq="D", calendar="noleap", use_cftime=True
        )
        days = 1.0
    phase = np.array([(t.dayofyr - 15) / 365.0 for t in time.values])
    season = -np.cos(2 * np.pi * phase)[:, None, None]  # coldest in January
    north = np.linspace(0, 1, n_lat)[None, :, None]
    east = np.linspace(0, 1, n_lon)[None, None, :]
    shape = (time.size, n_lat, n_lon)

    def noise(scale):
        return rng.normal(0.0, scale, shape)

    fields = {
        "temperature": (16.0 - 8.0 * north + 2.0 * east + (9.0 + 3.0 * east) * season + noise(0.5), "degC"),
        "precipitation": (
            np.clip((2.2 + 1.5 * north - 1.2 * east - (0.8 - 1.2 * north) * season) * days + noise(0.15 * days), 0, None),
            "mm/day" if step == "daily" else "mm/month",
        ),
        "short_wave_radiation": (np.clip(170.0 - 40.0 * north + 80.0 * season + noise(4.0), 1, None), "W m-2"),
        "long_wave_radiation": (320.0 - 25.0 * north + 30.0 * season + noise(3.0), "W m-2"),
    }  # fmt: skip
    paths: dict[str, str] = {}
    for name, (data, units) in fields.items():
        paths[name] = os.path.join(folder, f"{name}.nc")
        xr.Dataset(
            {name: (("time", "latitude", "longitude"), data.astype("float32"), {"units": units})},
            coords={"time": time, "latitude": lat, "longitude": lon},
        ).to_netcdf(paths[name])

    soil_code = (1 + (np.add.outer(np.arange(n_lat), 2 * np.arange(n_lon)) // 5) % 3).astype(
        "int32"
    )
    soil_depth = (0.5 + 1.5 * east[0] * np.ones((n_lat, 1))).astype("float32")
    for name, data, units in (("soil_code", soil_code, "1"), ("soil_depth", soil_depth, "m")):
        paths[name] = os.path.join(folder, f"{name}.nc")
        xr.Dataset(
            {name: (("latitude", "longitude"), data, {"units": units})},
            coords={"latitude": lat, "longitude": lon},
        ).to_netcdf(paths[name])

    climate = {name: paths[name] for name in fields}
    static = {
        "soil_code": (paths["soil_code"], "categorical"),
        "soil_depth": (paths["soil_depth"], "continuous"),
    }
    return ExampleInputs(folder=folder, climate=climate, static=static, paths=paths)


def write_example_model_output(
    folder: str = "climclusterpy_example_model_output",
    *,
    n_lat: int = 8,
    n_lon: int = 8,
    n_years: int = 2,
    seed: int = 0,
) -> str:
    """Write invented output of a model run on the full example grid, one file per variable.

    Some ways of learning the distance between cells use the output of an earlier model run:
    cells where the model simulated similar vegetation should end up in the same group.
    This function writes such output for the grid of :func:`write_example_inputs` (same
    ``n_lat`` and ``n_lon``), so that ``create_clusters(..., supervision_data=folder)`` and
    :func:`~climclusterpy.features.build_trait_features_df` have something to read.

    Parameters
    ----------
    folder : str, optional
        Where to write; created if needed. Existing files of the same names are replaced.
    n_lat, n_lon : int, optional
        Size of the grid; use the values you gave :func:`write_example_inputs`.
    n_years : int, optional
        Number of annual values per cell, from 2001.
    seed : int, optional
        Seed of the noise; the same seed writes the same files.

    Returns
    -------
    str
        ``folder``, absolute.

    Notes
    -----
    Two files, each with dimensions ``time, latitude, longitude``: ``vegc.nc``, vegetation
    carbon in kg C m-2, higher where the example climate is warm and wet; and
    ``height.nc``, mean tree height in m, higher in the deeper soils of the east. The
    numbers are invented; no model was run.
    """
    if min(n_lat, n_lon, n_years) < 1:
        raise ValueError("n_lat, n_lon and n_years must be at least 1.")
    folder = os.path.abspath(folder)
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    lat = 40.0 + 0.5 * np.arange(n_lat)
    lon = 10.0 + 0.5 * np.arange(n_lon)
    north = np.linspace(0, 1, n_lat)[None, :, None]
    east = np.linspace(0, 1, n_lon)[None, None, :]
    shape = (n_years, n_lat, n_lon)
    fields = {
        "vegc": (8.0 - 4.0 * north - 3.0 * east + rng.normal(0.0, 0.2, shape), "kg C m-2"),
        "height": (12.0 + 10.0 * east - 3.0 * north + rng.normal(0.0, 0.5, shape), "m"),
    }
    time = pd.Index(2001 + np.arange(n_years), name="time")
    for name, (data, units) in fields.items():
        xr.Dataset(
            {name: (("time", "latitude", "longitude"), data.astype("float32"), {"units": units})},
            coords={"time": time, "latitude": lat, "longitude": lon},
        ).to_netcdf(os.path.join(folder, f"{name}.nc"))
    return folder


def run_toy_model(clusters, path: str = "toy_model_output.nc", *, variable: str = "vegc") -> str:
    """Stand in for the vegetation model: write an "output" on the reduced grid.

    A real model reads the reduced-grid files, simulates, and writes its results on that
    same grid. This stand-in reads one of the files ``clusters`` wrote and gives every cell
    of the reduced grid one number, the mean over time of that field, so there is something
    to pass to :func:`~climclusterpy.reconstruct_original_grid`. It simulates nothing.

    Parameters
    ----------
    clusters : CreateClustersResult
        What :func:`~climclusterpy.create_clusters` (or ``create_regions``,
        ``load_clusters``) returned.
    path : str, optional
        The NetCDF file to write.
    variable : str, optional
        The name of the output variable.

    Returns
    -------
    str
        ``path``, absolute.
    """
    candidates = [
        (name, p) for name, p in sorted(clusters.netcdf_files.items()) if not name.startswith("__")
    ]
    source = None
    for name, p in candidates:
        with xr.open_dataset(p) as ds:
            if name in ds and "time" in ds[name].dims:
                field_values = ds[name].load()
                source = name
                break
    if source is None:
        raise ValueError(
            "run_toy_model needs a climate field on the reduced grid, but the result holds "
            f"none with a time axis (files: {[n for n, _ in candidates]})."
        )
    mean = field_values.mean("time", skipna=True).astype("float32")
    out = mean.expand_dims(time=pd.Index([0], name="time")).rename(variable)
    out.attrs = {"long_name": f"toy model output (time mean of {source})"}
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_dataset().to_netcdf(path)
    return path
