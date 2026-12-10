"""Water-balance features: potential evapotranspiration and drought indices.

Temperature and precipitation alone do not say whether water is actually *available*
to vegetation. PET (Priestley–Taylor) and SPEI — the standardized difference between
precipitation and PET, accumulated over several months — capture that, and are what
separate a wet-cool site from a dry-warm one with the same annual rainfall.

SPEI needs the ``[spei]`` extra (``pyet``) for its PET step. Absent it, the
functions here raise an actionable :class:`ImportError` rather than quietly
returning NaN columns.
"""

from __future__ import annotations

import logging

import numpy as np
import xarray as xr

from climclusterpy.data.registry import DataRegistry

logger = logging.getLogger(__name__)

__all__ = ["compute_priestley_taylor_pet", "summarize_spei_features"]


def compute_priestley_taylor_pet(tas, rsds, rh=None, lat=None):
    """
    Compute Potential Evapotranspiration using Priestley-Taylor method via pyet package.

    Uses the pyet.priestley_taylor() function which implements:
        PET = α_PT * (Δ * (R_n - G)) / (λ * (Δ + γ))

    Where:
        α_PT = 1.26 (Priestley-Taylor coefficient)
        Δ = slope of saturation vapor pressure curve
        R_n = net radiation
        G = soil heat flux (assumed 0 for daily)
        λ = latent heat of vaporization
        γ = psychrometric constant

    Args:
        tas: Temperature in Celsius (xr.DataArray)
        rsds: Shortwave radiation in W/m² (xr.DataArray)
        rh: Relative humidity in % (xr.DataArray, optional)
        lat: Latitude (optional, for day length correction)

    Returns
    -------
        PET in mm/day (xr.DataArray)
    """
    try:
        import pyet
    except ImportError as exc:
        raise ImportError(
            "SPEI/PET features need the 'pyet' package (an optional extra, not part of either "
            "install). Install it with: pip install pyet, or pip install 'climclusterpy[spei]'."
        ) from exc

    # Convert rsds from W/m² to MJ/m²/day for net radiation calculation
    # 1 W/m² = 0.0864 MJ/m²/day (since 1 W = 1 J/s and 1 day = 86400 s)
    rsds_MJ = rsds * 0.0864

    # Approximate net radiation as fraction of incoming solar radiation
    # Rn ≈ 0.77 * Rs (empirical for daily values, accounts for albedo ~0.23 and net longwave)
    rn = 0.77 * rsds_MJ

    # Call pyet.priestley_taylor
    # tmean: mean temperature in Celsius (required)
    # rn: net radiation in MJ/m²/day (optional but we provide it)
    # rh: relative humidity in % (optional, improves accuracy if available)
    # elevation: needed for atmospheric pressure calculation (default to sea level)
    # Returns: PET in mm/day
    if rh is not None:
        # Use relative humidity for more accurate vapor pressure deficit calculation
        # Still need elevation for atmospheric pressure
        pet = pyet.priestley_taylor(tmean=tas, rn=rn, rh=rh, elevation=0)
    else:
        # Fallback to elevation only if humidity not available
        pet = pyet.priestley_taylor(tmean=tas, rn=rn, elevation=0)

    # Set attributes
    pet.attrs["units"] = "mm/day"
    pet.attrs["long_name"] = "Potential Evapotranspiration (Priestley-Taylor via pyet)"

    return pet


def _require_dated_daily_or_monthly(da: xr.DataArray) -> float:
    """Return the time step in days; refuse an undated axis or another step."""
    time = da["time"]
    if not (np.issubdtype(time.dtype, np.datetime64) or time.dtype == object):
        raise ValueError(
            "'spei' needs a time axis with dates (it sums the water balance per calendar "
            f"month); this input's time axis holds {time.dtype} values without dates. Give "
            "the files a time axis with units such as 'days since 1901-01-01', or leave "
            "'spei' out."
        )
    if time.size < 2:
        raise ValueError("'spei' needs more than one time step.")
    steps = np.diff(time.values).astype("timedelta64[s]").astype(float) / 86400.0
    step = float(np.median(steps))
    if 0.9 <= step <= 1.1:
        return 1.0
    if 27.5 <= step <= 31.5:
        return step
    raise ValueError(
        f"'spei' needs daily or monthly data; this input has a time step of {step:g} days."
    )


def monthly_water_balance(
    tas: xr.DataArray, pr: xr.DataArray, rsds: xr.DataArray, hurs: xr.DataArray | None = None
) -> xr.DataArray:
    """Monthly totals of precipitation minus Priestley–Taylor PET, in mm, computed in memory.

    Temperature in °C or K (recognised by magnitude), precipitation in mm per time step or
    as a flux with a units attribute, short-wave radiation in W m-2, relative humidity in %
    (optional). Daily or monthly steps; for monthly input PET (a rate per day) is multiplied
    by the days of each month. Used by :func:`summarize_spei_features`.
    """
    # Check units and convert if needed
    # SPEI expects: tas in Celsius, pr in mm/day, rsds in W/m^2

    # Temperature: convert from Kelvin to Celsius if needed
    # Recognised by magnitude, as for the temperature features; the units attribute is
    # often missing in model output.
    from climclusterpy.features.climate import is_precipitation_flux, to_celsius

    tas = to_celsius(tas)

    step_days = _require_dated_daily_or_monthly(pr)

    # Precipitation: a flux (kg m-2 s-1) becomes mm per time step
    if is_precipitation_flux(pr.attrs.get("units")):
        logger.debug("[SPEI] Converting precipitation from kg/m^2/s to mm per time step")
        pr = pr * 86400  # 1 kg/m^2/s = 86400 mm/day
        if step_days > 1:
            pr = pr * pr["time"].dt.days_in_month

    # Ensure consistent time coordinates across all variables
    # xclim requires matching time dimensions
    if not np.array_equal(tas.time.values, pr.time.values):
        logger.warning(
            "[SPEI] WARNING: Temperature and precipitation have different time coordinates - aligning"
        )
        # Find common time period
        common_time = np.intersect1d(tas.time.values, pr.time.values)
        tas = tas.sel(time=common_time)
        pr = pr.sel(time=common_time)
        rsds = rsds.sel(time=common_time)
        if hurs is not None:
            hurs = hurs.sel(time=common_time)

    logger.debug(
        f"[SPEI] Input data shape: {tas.shape}, time range: {tas.time.values[0]} to {tas.time.values[-1]}"
    )
    # Step 1: Compute PET using pyet package's Priestley-Taylor implementation
    logger.debug("[SPEI] Computing Potential Evapotranspiration (Priestley-Taylor via pyet)")

    # Use pyet package's Priestley-Taylor implementation
    # pyet.priestley_taylor() provides a validated implementation of the PT method
    pet = compute_priestley_taylor_pet(tas, rsds, rh=hurs)

    if step_days > 1:
        # Monthly input: precipitation is a total per month, PET a rate per day.
        pet = pet * pet["time"].dt.days_in_month

    # Step 2: Compute water balance (P - PET), in mm per time step
    water_balance = pr - pet

    # Step 3: Compute SPEI at different timescales

    # Monthly totals of the water balance, computed once (the windows below used to
    # recompute it from the files, and a log line computed PET twice more: every input was
    # read five times). The monthly grid is small next to the daily input.
    logger.debug("[SPEI] Resampling the water balance to monthly totals")
    wb_monthly = water_balance.resample(time="ME").sum().compute()
    return wb_monthly


def summarize_spei_features(
    datasets: dict[str, xr.Dataset],
    registry: DataRegistry,
) -> dict:
    """
    Compute SPEI (Standardized Precipitation-Evapotranspiration Index) features.

    SPEI is a drought index that combines precipitation and potential evapotranspiration (PET).
    It uses the Priestley-Taylor method (via pyet package) for PET calculation, which requires:
    - Temperature (tas)
    - Precipitation (pr)
    - Shortwave radiation (rsds)
    - Relative humidity (hurs) - optional, improves PET accuracy

    We compute SPEI at multiple timescales:
    - 3-month: Short-term drought (agricultural drought)
    - 6-month: Medium-term drought (groundwater)
    - 12-month: Long-term drought (hydrological drought)

    How the index is computed, exactly (it differs from the usual SPEI, which fits a
    log-logistic distribution for each calendar month):

    1. Potential evapotranspiration (Priestley–Taylor, ``pyet``) from daily mean temperature
       (Kelvin is recognised by magnitude), net radiation taken as 0.77 × short-wave
       radiation, relative humidity if given, elevation 0. For monthly input it is
       multiplied by the days of each month, so precipitation and PET are both totals per
       time step.
    2. Water balance P − PET, summed per calendar month, then summed over a moving window of
       3, 6 or 12 months.
    3. For each cell and window, one gamma distribution (location 0) is fitted to all its
       window sums together, over every calendar month, after shifting the series by its
       minimum (plus 0.01) when that is 0 or below. Each window sum is turned into a
       standard normal value through the fitted CDF, clipped to [0.001, 0.999].
    4. The features are the time mean and the standard deviation of that series:
       ``spei_<k>_mean`` and ``spei_<k>_std``. Because each cell is standardized on its own
       record, the means lie near 0 and the standard deviations near 1 everywhere; they
       describe the shape of each cell's water-balance distribution, not how dry it is.

    The input needs a time axis with dates and a daily or monthly step.

    Args:
        datasets: Dict containing 'tas', 'pr', 'rsds', and optionally 'hurs' xarray Datasets
        registry: DataRegistry for spatial subsetting to valid cells

    Returns
    -------
        Dict with six SPEI features, ``spei_3_mean``, ``spei_3_std``, ``spei_6_mean``,
        ``spei_6_std``, ``spei_12_mean``, ``spei_12_std``.

    Raises
    ------
        ValueError: undated time axis, or a step that is neither daily nor monthly.
        RuntimeError: the gamma fit fails for a cell (the message names the cell).
    """
    logger.debug("[SPEI] Computing SPEI drought indices using Priestley-Taylor PET (pyet package)")

    features = {}

    # Extract datasets
    tas_ds = datasets["tas"]
    pr_ds = datasets["pr"]
    rsds_ds = datasets["rsds"]

    # Try to extract humidity data (optional, improves PET accuracy)
    hurs_ds = datasets.get("hurs", None)

    # Extract data arrays
    tas = tas_ds["tas"] if "tas" in tas_ds.data_vars else tas_ds[next(iter(tas_ds.data_vars))]
    pr = pr_ds["pr"] if "pr" in pr_ds.data_vars else pr_ds[next(iter(pr_ds.data_vars))]
    rsds = (
        rsds_ds["rsds"] if "rsds" in rsds_ds.data_vars else rsds_ds[next(iter(rsds_ds.data_vars))]
    )

    # Extract humidity if available
    hurs = None
    if hurs_ds is not None:
        hurs = (
            hurs_ds["hurs"]
            if "hurs" in hurs_ds.data_vars
            else hurs_ds[next(iter(hurs_ds.data_vars))]
        )
        logger.debug("[SPEI] Using relative humidity data for improved PET calculation")
    else:
        logger.debug("[SPEI] No humidity data available - using elevation=0 fallback")

    wb_monthly = monthly_water_balance(tas, pr, rsds, hurs)

    logger.debug(f"[SPEI] Monthly water balance shape: {wb_monthly.shape}")

    # Compute SPEI at multiple timescales (in months)
    spei_scales = {
        3: "spei_3",  # 3-month (short-term agricultural drought)
        6: "spei_6",  # 6-month (medium-term)
        12: "spei_12",  # 12-month (long-term hydrological drought)
    }

    from scipy import stats

    for window, feature_name in spei_scales.items():
        logger.debug(f"[SPEI] Computing SPEI at {window}-month timescale")

        # Compute rolling sum of water balance
        wb_rolled = wb_monthly.rolling(time=window, center=False).sum()

        # Skip initial NaN values from rolling window
        wb_rolled = wb_rolled.isel(time=slice(window - 1, None))

        logger.debug(f"[SPEI] Rolled water balance shape: {wb_rolled.shape}")

        # Flatten to (cells, time) for processing
        wb_flat = np.asarray(registry.flatten_on_valid(wb_rolled), dtype=np.float32)

        # Standardize to SPEI: fit gamma distribution and transform to standard normal
        # SPEI(x) = Φ⁻¹(F(x)) where F is CDF of fitted gamma, Φ⁻¹ is inverse normal CDF
        spei_values = np.zeros_like(wb_flat, dtype=np.float32)

        # Process each cell separately to fit distribution
        for i in range(wb_flat.shape[0]):
            cell_wb = wb_flat[i, :]

            # Remove NaN values for fitting
            valid = ~np.isnan(cell_wb)
            if valid.sum() < 10:  # Need enough data points
                spei_values[i, :] = np.nan
                continue

            # Shift to positive values for gamma distribution (add offset)
            offset = 0
            if cell_wb[valid].min() <= 0:
                offset = -cell_wb[valid].min() + 0.01
            wb_pos = cell_wb[valid] + offset

            # Fit gamma distribution. scipy raises FitError (a RuntimeError) or ValueError
            # when it cannot; a cell without a drought index would silently drop out later.
            try:
                shape, loc, scale = stats.gamma.fit(wb_pos, floc=0)
            except (RuntimeError, ValueError) as err:
                lat, lon = (v[i] for v in registry.get_valid_lat_lon())
                raise RuntimeError(
                    f"SPEI-{window}: could not fit a gamma distribution to the water balance "
                    f"of the cell at latitude {lat}, longitude {lon} ({err}). Check that "
                    "cell's precipitation, temperature and radiation, or leave 'spei' out "
                    "of the climate variables."
                ) from err

            # Compute CDF for all values
            cdf = stats.gamma.cdf(cell_wb + offset, shape, loc, scale)

            # Clip CDF to avoid numerical issues at extremes
            cdf = np.clip(cdf, 0.001, 0.999)

            # Transform to standard normal (SPEI)
            spei_values[i, :] = stats.norm.ppf(cdf)

        logger.debug(f"[SPEI] SPEI-{window} computed, shape: {spei_values.shape}")

        # Compute mean and std SPEI across time for each cell
        features[f"{feature_name}_mean"] = np.nanmean(spei_values, axis=1)
        features[f"{feature_name}_std"] = np.nanstd(spei_values, axis=1)

        valid_means = features[f"{feature_name}_mean"][~np.isnan(features[f"{feature_name}_mean"])]
        if len(valid_means) > 0:
            logger.debug(
                f"[SPEI] {feature_name}_mean range: {np.min(valid_means):.2f} to {np.max(valid_means):.2f}"
            )

    logger.debug(f"[SPEI] Successfully computed {len(features)} SPEI features")

    return features
