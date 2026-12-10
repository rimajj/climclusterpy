"""
Spatial comparison plots for NetCDF reconstruction results.

Creates 3-panel maps (reconstructed ‖ reference ‖ difference) using the
physical-unit layout engine from :func:`~climclusterpy.viz.style.create_figure`
— Robinson projection, thin coastlines, deterministic colorbar placement.

Moved from ``climclusterpy.analysis.plotting_comparison`` — all public
symbols remain importable from both locations for backward compatibility.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from .style import (
    FONT_SIZE,
    add_colorbar,
    apply_style,
    create_figure,
    get_cmap,
    save_figure,
    setup_map_ax,
)

logger = logging.getLogger(__name__)


def create_comparison_plot(
    ds1_da: xr.DataArray,
    ds2_da: xr.DataArray,
    diff_da: xr.DataArray,
    title_suffix: str,
    output_path: Path | str,
    variable_name: str = "VegC",
    font_size: int = FONT_SIZE,
    outlier_percentile: float = 95.0,
    convert_vegc_units: bool = True,
    diff_label: str | None = None,
    diff_unit: str | None = None,
) -> None:
    """Create a 3-panel comparison plot (cluster-based | cell-based | difference).

    Uses the physical-unit layout engine with ``cbar_mode="each"``
    for deterministic colorbar placement.

    Parameters
    ----------
    ds1_da : DataArray
        Cluster-based (reconstructed) field.
    ds2_da : DataArray
        Cell-based (reference) field.
    diff_da : DataArray
        Difference field (percentage or absolute).
    title_suffix : str
        Text appended to the suptitle.
    output_path : Path or str
        Where to save the figure.
    variable_name : str
        Variable being compared (used in titles/labels).
    font_size : int
        Override the default font size for this figure.
    outlier_percentile : float
        Percentile used to clip the difference colour scale.
    convert_vegc_units : bool
        If *True* and *variable_name* is ``"VegC"``, convert gC/m² → kgC/m².
    diff_label : str or None
        Custom title for the difference panel.
    diff_unit : str or None
        Custom colorbar label for the difference panel.
    """
    cfg = apply_style(font_size=font_size)

    try:
        import cartopy.crs as ccrs  # lazy: only needed to render maps (install climclusterpy[viz])
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "create_comparison_plot needs cartopy — install the full package (pip install climclusterpy) or climclusterpy-base[viz]"
        ) from exc

    try:
        diff_title = diff_label if diff_label else "Difference in %"
        titles = [
            "Cluster-based simulation",
            "Cell-based simulation",
            diff_title,
        ]

        fig, axes = create_figure(
            3,
            1,
            aspect="regional",
            projection=ccrs.Robinson(),
            cbar_mode="each",
            config=cfg,
            panel_labels=["(a)", "(b)", "(c)"],
        )

        datasets = [ds1_da, ds2_da, diff_da]
        cmaps = [get_cmap("batlow"), get_cmap("batlow"), get_cmap("vik")]

        # Unit conversion (VegC gC/m² → kgC/m²)
        if variable_name == "VegC" and convert_vegc_units:
            datasets[0] = datasets[0] / 1000
            datasets[1] = datasets[1] / 1000
            if diff_label and "Absolute" in diff_label:
                datasets[2] = datasets[2] / 1000

        # Shared colour limits for the two absolute panels
        vmin_overall = float(min(np.nanmin(datasets[0].values), np.nanmin(datasets[1].values)))
        vmax_overall = float(max(np.nanmax(datasets[0].values), np.nanmax(datasets[1].values)))

        for _i, (ax, data, title, cmap) in enumerate(zip(axes, datasets, titles, cmaps)):
            is_diff = "Difference" in title or "%" in title

            if is_diff:
                raw_vals = data.values.ravel()
                finite_mask = np.isfinite(raw_vals)
                abs_vals = np.abs(raw_vals[finite_mask])
                if len(abs_vals) > 0:
                    plausible_limit = (
                        1e6 if (diff_unit is None or "%" in (diff_unit or "")) else 1e15
                    )
                    abs_vals = abs_vals[abs_vals <= plausible_limit]
                if len(abs_vals) > 0:
                    vmax = float(np.percentile(abs_vals, outlier_percentile))
                    vmin = -vmax
                    max_diff = float(np.nanmax(abs_vals))
                    if max_diff > vmax:
                        logger.debug(
                            f"Excluding extreme differences: max={max_diff:.3f}, "
                            f"using {outlier_percentile}th pctl={vmax:.3f}"
                        )
                else:
                    vmax = 1.0
                    vmin = -vmax
            else:
                vmin, vmax = vmin_overall, vmax_overall

            norm = plt.Normalize(vmin, vmax)

            im = data.plot(
                ax=ax,
                transform=ccrs.PlateCarree(),
                cmap=cmap,
                add_colorbar=False,
                norm=norm,
            )

            # Map chrome — canonical style
            setup_map_ax(ax, title, global_view=False, config=cfg)

            # Zoom to data extent
            unique_lats = sorted(data.latitude.values)
            unique_lons = sorted(data.longitude.values)
            ax.set_extent(
                [
                    float(min(unique_lons)),
                    float(max(unique_lons)),
                    float(min(unique_lats)),
                    float(max(unique_lats)),
                ],
                crs=ccrs.PlateCarree(),
            )

            # Colorbar label
            if is_diff:
                cbar_label = diff_unit if diff_unit else "% Difference"
            else:
                if variable_name == "VegC" and convert_vegc_units:
                    cbar_label = f"{variable_name} [kgC/m²]"
                else:
                    cbar_label = variable_name

            add_colorbar(
                fig,
                im,
                ax,
                label=cbar_label,
                config=cfg,
            )

        save_figure(output_path, cfg)
        plt.close()
        logger.debug(f"Plot saved to {output_path}")

    except Exception as e:
        logger.error(f"Error creating comparison plot: {e}")
        plt.close()
        raise


def create_multiple_comparison_plots(
    results_list: list,
    output_dir: Path | str,
    variable_name: str = "VegC",
    font_size: int = FONT_SIZE,
    outlier_percentile: float = 95.0,
    convert_vegc_units: bool = True,
) -> None:
    """Create comparison plots for a list of results dicts.

    Parameters
    ----------
    results_list : list[dict]
        Each dict should have ``success``, ``stats``, and ``gridded_data`` keys.
    output_dir : Path or str
    variable_name, font_size, outlier_percentile, convert_vegc_units
        Forwarded to :func:`create_comparison_plot`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for result in results_list:
        if not result.get("success", False):
            logger.warning(f"Skipping failed comparison: {result.get('error', 'Unknown error')}")
            continue

        stats = result.get("stats", {})
        gridded = result.get("gridded_data", {})
        if not gridded:
            logger.warning("No gridded data available for plotting")
            continue

        n_clusters = stats.get("n_clusters", "unknown")
        aggregation_type = stats.get("aggregation_type", "unknown")

        title_suffix = f"{n_clusters} Clusters, {str(aggregation_type).title()}"
        output_path = (
            output_dir
            / f"comparison_percentage_{variable_name}_ncluster_{n_clusters}_{aggregation_type}.png"
        )

        create_comparison_plot(
            ds1_da=gridded["reconstructed"],
            ds2_da=gridded["reference"],
            diff_da=gridded["percentage_diff"],
            title_suffix=title_suffix,
            output_path=output_path,
            variable_name=variable_name,
            font_size=font_size,
            outlier_percentile=outlier_percentile,
            convert_vegc_units=convert_vegc_units,
        )
