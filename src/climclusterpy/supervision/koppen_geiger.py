"""Supervision from Köppen–Geiger climate zones.

Assigns each grid cell one of the 30 Köppen–Geiger subclasses from its monthly
temperature and precipitation climatology, by the definition of Peel et al. (2007)
that Beck et al. (2018, 2023) use for the current standard maps (the rules of
climclusterpy 0.6 and earlier stay available as ``rules="climclusterpy-0.6"``), and writes the
standard ``cell_id, latitude, longitude, cluster_label`` supervision table. This
is the zero-extra-data option: the labels come from the same climate input that
is being clustered, so no shapefile or model output is required.

Input is the monthly climatology already computed by
:mod:`climclusterpy.features`. To classify straight from
daily files, reduce them first with
:func:`climclusterpy.features.climate.monthly_climatology_from_daily`.
"""

from __future__ import annotations

import logging
import os
import warnings

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Integer code -> Köppen–Geiger subclass label (Peel et al. 2007, 30 classes).
KG_LABELS = {
    1: "Af",
    2: "Am",
    3: "Aw",
    4: "BWh",
    5: "BWk",
    6: "BSh",
    7: "BSk",
    8: "Csa",
    9: "Csb",
    10: "Csc",
    11: "Cfa",
    12: "Cfb",
    13: "Cfc",
    14: "Cwa",
    15: "Cwb",
    16: "Cwc",
    17: "Dsa",
    18: "Dsb",
    19: "Dsc",
    20: "Dsd",
    21: "Dfa",
    22: "Dfb",
    23: "Dfc",
    24: "Dfd",
    25: "Dwa",
    26: "Dwb",
    27: "Dwc",
    28: "Dwd",
    29: "ET",
    30: "EF",
}

# Reverse mapping
LABEL_TO_CODE = {v: k for k, v in KG_LABELS.items()}


#: Rule sets understood by :func:`classify_koppen_from_features`.
#:
#: ``"peel2007"`` (default since 0.7.0): the definition of Peel et al. (2007, Table 1), used
#: unchanged for the current standard maps of Beck et al. (2018, 2023).
#: ``"climclusterpy-0.6"``: the rules of climclusterpy 0.1-0.6, kept so that labels of
#: earlier runs can be reproduced. They differ from Peel et al. in six points (see
#: :func:`classify_koppen_from_features`).
KOPPEN_RULES = ("peel2007", "climclusterpy-0.6")
DEFAULT_KOPPEN_RULES = "peel2007"


def _require_rules(rules: str) -> str:
    if rules not in KOPPEN_RULES:
        raise ValueError(
            f"rules={rules!r} is not a known Köppen–Geiger rule set; use one of {KOPPEN_RULES} "
            f"(default {DEFAULT_KOPPEN_RULES!r})."
        )
    return rules


def _monthly_arrays(features_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    temp_cols = [f"tas_month_{m:02d}" for m in range(1, 13)]
    prec_cols = [f"pr_month_{m:02d}" for m in range(1, 13)]
    for kind, cols in (("temperature", temp_cols), ("precipitation", prec_cols)):
        missing = [c for c in cols if c not in features_df.columns]
        if not missing:
            continue
        raise ValueError(
            f"Missing {kind} monthly features: {missing}. Köppen–Geiger classes need the "
            "monthly climatology columns tas_month_01..12 (°C) and pr_month_01..12 (mm per "
            "month). They are computed from "
            "daily or monthly temperature and precipitation by "
            "climclusterpy.features.build_feature_table (or summarize_climate_features with "
            "include_monthly_climatology=True)."
        )
    if "latitude" not in features_df.columns:
        raise ValueError("Missing 'latitude' column needed for hemisphere determination.")
    Tm = np.column_stack([features_df[c].to_numpy(dtype=float) for c in temp_cols])
    Pm = np.column_stack([features_df[c].to_numpy(dtype=float) for c in prec_cols])
    lat = features_df["latitude"].to_numpy(dtype=float)
    return Tm, Pm, lat


def classify_koppen_from_features(
    features_df: pd.DataFrame,
    cold_threshold: float = 0.0,
    rules: str = DEFAULT_KOPPEN_RULES,
) -> np.ndarray:
    """Classify cells into the 30 Köppen–Geiger classes from their monthly climatology.

    The default rules (``rules="peel2007"``) are the definition of Peel et al. (2007, Table 1),
    which Beck et al. (2018, *Sci. Data* 5:180214; 2023, *Sci. Data* 10:724) use unchanged for
    the current standard maps. With MAT the annual mean temperature, MAP the annual
    precipitation, Thot/Tcold the warmest/coldest month, Tmon10 the number of months above
    10 °C, Pdry the driest month, and Psdry/Pswet/Pwdry/Pwwet the driest and wettest month of
    summer and winter:

    * **B** (arid) takes precedence over all other classes: B if MAP < 10 Pth, BW if
      MAP < 5 Pth, else BS; h if MAT ≥ 18 °C, else k. Pth = 2 MAT if more than 70 % of MAP
      falls in winter, 2 MAT + 28 if more than 70 % falls in summer, else 2 MAT + 14.
    * **A**: not B, Tcold ≥ 18 °C. Af: Pdry ≥ 60 mm; Am: not Af, Pdry ≥ 100 − MAP/25;
      Aw: not Af, Pdry < 100 − MAP/25.
    * **C**: not B, Thot > 10 °C, ``cold_threshold`` < Tcold < 18 °C. **D**: not B,
      Thot > 10 °C, Tcold ≤ ``cold_threshold``. **E**: not B, Thot ≤ 10 °C (ET: Thot > 0 °C,
      EF: Thot ≤ 0 °C).
    * Second letter of C and D: s if Psdry < 40 mm and Psdry < Pwwet/3; w if
      Pwdry < Pswet/10; f otherwise. When both s and w hold, s if more precipitation falls
      in winter than in summer, else w (Beck et al. 2018).
    * Third letter: a if Thot ≥ 22 °C; b if not a and Tmon10 ≥ 4; d (D only) if not a or b
      and Tcold < −38 °C; c otherwise.
    * Summer and winter are the warmer and the colder of the half-years April–September and
      October–March, decided for each cell by their mean temperature (April–September counts
      as summer when the two are equal).

    ``rules="climclusterpy-0.6"`` reproduces the rules of climclusterpy 0.1 to 0.6. They differ
    from Peel et al. in six points: dry summer/winter in C compare the driest month with
    annual precipitation (MAP/3, MAP/10) instead of the wettest month of the other half-year;
    D uses 30 mm and its own dry-season tests; when both s and w hold, C becomes w and D
    becomes s; polar (E) overrides arid (B); d overrides a and b; summer is April–September
    in the northern and October–March in the southern hemisphere; and a cell whose warmest
    month is exactly 10 °C gets no class.

    Parameters
    ----------
    features_df : pandas.DataFrame
        Columns ``tas_month_01`` … ``tas_month_12`` (monthly mean temperature, °C),
        ``pr_month_01`` … ``pr_month_12`` (monthly precipitation, mm per month) and
        ``latitude`` (degrees).
    cold_threshold : float, optional
        The coldest-month temperature, in °C, that separates C from D (default 0.0, as in
        Peel et al.; −3.0 is the other common convention).
    rules : {"peel2007", "climclusterpy-0.6"}, optional
        The rule set (default ``"peel2007"``).

    Returns
    -------
    numpy.ndarray
        One integer code per cell (1-30, see :data:`KG_LABELS`); 0 where the monthly values
        are missing.

    Raises
    ------
    ValueError
        If a monthly column or ``latitude`` is missing, or ``rules`` is unknown.

    References
    ----------
    Peel, M. C., Finlayson, B. L., McMahon, T. A. (2007): Updated world map of the
    Köppen-Geiger climate classification. *Hydrol. Earth Syst. Sci.* 11, 1633-1644.
    Beck, H. E. et al. (2018): Present and future Köppen-Geiger climate classification maps at
    1-km resolution. *Sci. Data* 5, 180214. Beck, H. E. et al. (2023): High-resolution (1 km)
    Köppen-Geiger maps for 1901-2099 based on constrained CMIP6 projections. *Sci. Data* 10, 724.
    """
    _require_rules(rules)
    Tm, Pm, lat = _monthly_arrays(features_df)
    if rules == "climclusterpy-0.6":
        return _classify_v06(Tm, Pm, lat, cold_threshold)
    return _classify_peel2007(Tm, Pm, cold_threshold)


def _classify_peel2007(Tm: np.ndarray, Pm: np.ndarray, cold_threshold: float) -> np.ndarray:
    """Peel et al. (2007) / Beck et al. (2018, 2023); see :func:`classify_koppen_from_features`."""
    with warnings.catch_warnings():  # all-missing cells: "mean of empty slice"; they get 0
        warnings.simplefilter("ignore", RuntimeWarning)
        return _classify_peel2007_arrays(Tm, Pm, cold_threshold)


def _classify_peel2007_arrays(Tm: np.ndarray, Pm: np.ndarray, cold_threshold: float) -> np.ndarray:
    n_cells = Tm.shape[0]
    kg = np.zeros(n_cells, dtype=np.int16)

    if not n_cells:
        return kg
    MAT = np.nanmean(Tm, axis=1)
    Thot = np.nanmax(Tm, axis=1)
    Tcold = np.nanmin(Tm, axis=1)
    MAP = np.nansum(Pm, axis=1)
    valid = ~(np.isnan(MAT) | np.all(np.isnan(Pm), axis=1))

    # Summer = the warmer of April-September and October-March, per cell.
    apr_sep = np.zeros(12, dtype=bool)
    apr_sep[3:9] = True
    t_aprsep = np.nanmean(Tm[:, apr_sep], axis=1)
    t_octmar = np.nanmean(Tm[:, ~apr_sep], axis=1)
    summer_is_aprsep = ~(t_octmar > t_aprsep)
    summer = np.where(summer_is_aprsep[:, None], apr_sep[None, :], ~apr_sep[None, :])

    P_summer = np.nansum(np.where(summer, Pm, 0.0), axis=1)
    P_winter = np.nansum(np.where(~summer, Pm, 0.0), axis=1)
    Psdry = np.nanmin(np.where(summer, Pm, np.nan), axis=1)
    Pswet = np.nanmax(np.where(summer, Pm, np.nan), axis=1)
    Pwdry = np.nanmin(np.where(~summer, Pm, np.nan), axis=1)
    Pwwet = np.nanmax(np.where(~summer, Pm, np.nan), axis=1)
    Pdry = np.nanmin(Pm, axis=1)

    # B: Pth as in Peel et al.; the tests compare MAP (mm) with 10*Pth and 5*Pth
    winter_heavy = P_winter > 0.7 * MAP
    summer_heavy = P_summer > 0.7 * MAP
    Pth = np.where(
        winter_heavy, 2.0 * MAT, np.where(summer_heavy, 2.0 * MAT + 28.0, 2.0 * MAT + 14.0)
    )
    is_B = MAP < 10.0 * Pth
    is_BW = is_B & (MAP < 5.0 * Pth)
    is_BS = is_B & ~is_BW
    hot = MAT >= 18.0

    not_B = ~is_B
    is_A = not_B & (Tcold >= 18.0)
    is_E = not_B & ~is_A & (Thot <= 10.0)
    is_C = not_B & ~is_A & (Thot > 10.0) & (Tcold > cold_threshold)
    is_D = not_B & ~is_A & (Thot > 10.0) & (Tcold <= cold_threshold)

    Af = is_A & (Pdry >= 60.0)
    Am = is_A & ~Af & (Pdry >= 100.0 - MAP / 25.0)
    Aw = is_A & ~Af & ~Am

    s = (Psdry < 40.0) & (Psdry < Pwwet / 3.0)
    w = Pwdry < Pswet / 10.0
    both = s & w
    s_final = np.where(both, P_winter > P_summer, s)
    w_final = np.where(both, ~(P_winter > P_summer), w)
    second = np.where(s_final, "s", np.where(w_final, "w", "f"))

    tmon10 = np.sum(Tm > 10.0, axis=1)
    t_a = Thot >= 22.0
    t_b = ~t_a & (tmon10 >= 4)
    t_d = ~t_a & ~t_b & (Tcold < -38.0)
    third_c = np.where(t_a, "a", np.where(t_b, "b", "c"))
    third_d = np.where(t_a, "a", np.where(t_b, "b", np.where(t_d, "d", "c")))

    def put(mask: np.ndarray, name: str) -> None:
        kg[mask & valid] = LABEL_TO_CODE[name]

    put(is_BW & hot, "BWh")
    put(is_BW & ~hot, "BWk")
    put(is_BS & hot, "BSh")
    put(is_BS & ~hot, "BSk")
    put(Af, "Af")
    put(Am, "Am")
    put(Aw, "Aw")
    put(is_E & (Thot > 0.0), "ET")
    put(is_E & (Thot <= 0.0), "EF")
    for p2 in ("s", "w", "f"):
        for p3 in ("a", "b", "c"):
            put(is_C & (second == p2) & (third_c == p3), f"C{p2}{p3}")
        for p3 in ("a", "b", "c", "d"):
            put(is_D & (second == p2) & (third_d == p3), f"D{p2}{p3}")
    return kg


def _classify_v06(
    Tm: np.ndarray, Pm: np.ndarray, lat: np.ndarray, cold_threshold: float
) -> np.ndarray:
    """The rules of climclusterpy 0.1-0.6, unchanged (``rules="climclusterpy-0.6"``)."""
    with warnings.catch_warnings():  # all-missing cells divide 0 by 0; they get 0
        warnings.simplefilter("ignore", RuntimeWarning)
        return _classify_v06_arrays(Tm, Pm, lat, cold_threshold)


def _classify_v06_arrays(
    Tm: np.ndarray, Pm: np.ndarray, lat: np.ndarray, cold_threshold: float
) -> np.ndarray:
    n_cells = Tm.shape[0]
    # Initialize output
    kg = np.zeros(n_cells, dtype=np.int16)

    # Basic temperature statistics
    T_ann = np.nanmean(Tm, axis=1)  # Annual mean temperature
    T_warm = np.nanmax(Tm, axis=1)  # Warmest month temperature
    T_cold = np.nanmin(Tm, axis=1)  # Coldest month temperature

    # Basic precipitation statistics
    P_ann = np.nansum(Pm, axis=1)  # Annual total precipitation (mm/year)
    P_min = np.nanmin(Pm, axis=1)  # Driest month

    # Valid cells mask (no NaN in critical variables)
    mask_valid = ~(np.isnan(T_ann) | np.isnan(P_ann))

    # --- A: Tropical climates (T_cold >= 18°C) ---
    is_A = T_cold >= 18.0
    # Af: No dry season (P_min >= 60 mm)
    Af = is_A & (P_min >= 60.0)
    # Am: Monsoon (P_min < 60 but P_min >= 100 - P_ann/25)
    Am = is_A & (~Af) & (P_min >= (100.0 - P_ann / 25.0))
    # Aw: Savanna (everything else in A)
    Aw = is_A & (~Af) & (~Am)

    # --- B: Arid climates ---
    # Aridity threshold depends on precipitation seasonality
    # Determine warm-half months based on hemisphere
    # Northern hemisphere: Apr-Sep (months 4-9), Southern: Oct-Mar (10-12, 1-3)
    wh_mask = np.zeros((n_cells, 12), dtype=bool)
    for i in range(n_cells):
        if lat[i] >= 0:
            wh_mask[i, 3:9] = True  # months 4-9 (0-indexed: 3-8)
        else:
            wh_mask[i, [9, 10, 11, 0, 1, 2]] = True  # months 10-12, 1-3

    # Fraction of precipitation in warm half
    P_warm_half = np.nansum(Pm * wh_mask, axis=1)
    frac_warm = np.where(P_ann > 0, P_warm_half / P_ann, 0.5)

    # Aridity threshold
    adjust = np.zeros(n_cells)
    adjust[frac_warm >= 0.7] = 280.0
    adjust[frac_warm < 0.3] = 0.0
    adjust[(frac_warm >= 0.3) & (frac_warm < 0.7)] = 140.0
    P_th = 20.0 * T_ann + adjust
    P_th = np.maximum(P_th, 0.0)

    is_B = P_ann < P_th
    is_BW = is_B & (P_ann < 0.5 * P_th)  # Desert
    is_BS = is_B & (~is_BW)  # Steppe

    # --- E: Polar climates (T_warm < 10°C) ---
    is_E = T_warm < 10.0
    is_ET = is_E & (T_warm >= 0.0)  # Tundra
    is_EF = is_E & (T_warm < 0.0)  # Ice cap

    # --- C and D: Temperate and Continental ---
    remaining = ~(is_A | is_B | is_E)
    is_C = remaining & (T_cold > cold_threshold)
    is_D = remaining & (~is_C)

    # Precipitation seasonality for C and D
    p_summer_only = np.where(wh_mask, Pm, np.nan)
    p_winter_only = np.where(~wh_mask, Pm, np.nan)
    pmin_summer = np.nanmin(p_summer_only, axis=1)
    pmin_winter = np.nanmin(p_winter_only, axis=1)
    pmax_summer = np.nanmax(p_summer_only, axis=1)
    pmax_winter = np.nanmax(p_winter_only, axis=1)

    # C precipitation subtypes
    c_is_s = (pmin_summer < 40.0) & (pmin_summer < (P_ann / 3.0))  # Summer dry
    c_is_w = (pmin_winter < 10.0) & (pmin_winter < (P_ann / 10.0))  # Winter dry
    c_is_f = ~(c_is_s | c_is_w)  # No dry season

    # D precipitation subtypes (stricter criteria)
    d_is_w = (pmax_summer >= 10.0 * pmin_winter) & (pmin_winter < 30.0)
    d_is_s = (pmax_winter >= 3.0 * pmin_summer) & (pmin_summer < 30.0)
    d_is_f = ~(d_is_s | d_is_w)

    # Temperature subtypes for C and D
    months_above_10 = np.sum(Tm > 10.0, axis=1)
    temp_a = T_warm >= 22.0  # Hot summer
    temp_b = (~temp_a) & (months_above_10 >= 4)  # Warm summer
    temp_c = (~temp_a) & (months_above_10 >= 1) & (months_above_10 < 4)  # Cold summer
    temp_d = T_cold < -38.0  # Extreme cold (for D only)

    # --- Assign class codes ---
    # A classes
    kg[Af & mask_valid] = LABEL_TO_CODE["Af"]
    kg[Am & mask_valid] = LABEL_TO_CODE["Am"]
    kg[Aw & mask_valid] = LABEL_TO_CODE["Aw"]

    # B classes
    kg[(is_BW & (T_ann >= 18.0)) & mask_valid] = LABEL_TO_CODE["BWh"]
    kg[(is_BW & (T_ann < 18.0)) & mask_valid] = LABEL_TO_CODE["BWk"]
    kg[(is_BS & (T_ann >= 18.0)) & mask_valid] = LABEL_TO_CODE["BSh"]
    kg[(is_BS & (T_ann < 18.0)) & mask_valid] = LABEL_TO_CODE["BSk"]

    # E classes
    kg[is_ET & mask_valid] = LABEL_TO_CODE["ET"]
    kg[is_EF & mask_valid] = LABEL_TO_CODE["EF"]

    # C classes (9 combinations: s/f/w × a/b/c)
    c_mask = is_C & mask_valid
    kg[c_mask & c_is_s & temp_a] = LABEL_TO_CODE.get("Csa", 0)
    kg[c_mask & c_is_s & temp_b] = LABEL_TO_CODE.get("Csb", 0)
    kg[c_mask & c_is_s & temp_c] = LABEL_TO_CODE.get("Csc", 0)
    kg[c_mask & c_is_f & temp_a] = LABEL_TO_CODE.get("Cfa", 0)
    kg[c_mask & c_is_f & temp_b] = LABEL_TO_CODE.get("Cfb", 0)
    kg[c_mask & c_is_f & temp_c] = LABEL_TO_CODE.get("Cfc", 0)
    kg[c_mask & c_is_w & temp_a] = LABEL_TO_CODE.get("Cwa", 0)
    kg[c_mask & c_is_w & temp_b] = LABEL_TO_CODE.get("Cwb", 0)
    kg[c_mask & c_is_w & temp_c] = LABEL_TO_CODE.get("Cwc", 0)

    # D classes (12 combinations: s/f/w × a/b/c/d)
    d_mask = is_D & mask_valid
    kg[d_mask & d_is_f & temp_a] = LABEL_TO_CODE.get("Dfa", 0)
    kg[d_mask & d_is_f & temp_b] = LABEL_TO_CODE.get("Dfb", 0)
    kg[d_mask & d_is_f & temp_c] = LABEL_TO_CODE.get("Dfc", 0)
    kg[d_mask & d_is_f & temp_d] = LABEL_TO_CODE.get("Dfd", 0)
    kg[d_mask & d_is_w & temp_a] = LABEL_TO_CODE.get("Dwa", 0)
    kg[d_mask & d_is_w & temp_b] = LABEL_TO_CODE.get("Dwb", 0)
    kg[d_mask & d_is_w & temp_c] = LABEL_TO_CODE.get("Dwc", 0)
    kg[d_mask & d_is_w & temp_d] = LABEL_TO_CODE.get("Dwd", 0)
    kg[d_mask & d_is_s & temp_a] = LABEL_TO_CODE.get("Dsa", 0)
    kg[d_mask & d_is_s & temp_b] = LABEL_TO_CODE.get("Dsb", 0)
    kg[d_mask & d_is_s & temp_c] = LABEL_TO_CODE.get("Dsc", 0)
    kg[d_mask & d_is_s & temp_d] = LABEL_TO_CODE.get("Dsd", 0)

    return kg


def assign_cells_to_koppen_geiger(
    features_df: pd.DataFrame,
    cold_threshold: float = 0.0,
    rules: str = DEFAULT_KOPPEN_RULES,
) -> pd.DataFrame:
    """
    Assign each cell to a Köppen-Geiger climate zone.

    Uses the monthly climatology features from the features DataFrame to
    classify cells. The output format matches the ecoregion assignment format.

    Args:
        features_df: DataFrame with columns:
            - cell_id, latitude, longitude
            - tas_month_01..tas_month_12 (monthly mean temperature °C)
            - pr_month_01..pr_month_12 (monthly precipitation mm/month)
        cold_threshold: Temperature threshold for C/D boundary (default 0.0°C)
        rules: ``"peel2007"`` (default) or ``"climclusterpy-0.6"``; see
            :func:`classify_koppen_from_features`.

    Returns
    -------
        DataFrame with columns: cell_id, latitude, longitude, cluster_label
        where cluster_label is the KG class code (1-30).
        Cells with code 0 (unclassified) are excluded.
    """
    logger.debug(f"[KöppenGeiger] Classifying {len(features_df)} cells into KG climate zones...")
    logger.debug(f"[KöppenGeiger] Using cold-month threshold: {cold_threshold}°C")

    # Classify cells
    kg_codes = classify_koppen_from_features(features_df, cold_threshold, rules=rules)

    # Build output DataFrame
    result = pd.DataFrame(
        {
            "cell_id": features_df["cell_id"].values,
            "latitude": features_df["latitude"].values,
            "longitude": features_df["longitude"].values,
            "cluster_label": kg_codes,
        }
    )

    # Filter out unclassified cells (code 0)
    n_unclassified = (kg_codes == 0).sum()
    if n_unclassified > 0:
        why = "missing monthly values"
        if rules == "climclusterpy-0.6":
            why += ", or a warmest month of exactly 10 °C under the climclusterpy-0.6 rules"
        logger.warning(
            f"[KöppenGeiger] {n_unclassified} cells could not be classified ({why}) and are "
            "left out of the labels."
        )

    result = result[result["cluster_label"] > 0].reset_index(drop=True)

    # Report statistics
    n_zones = result["cluster_label"].nunique()
    zone_counts = result["cluster_label"].value_counts().sort_index()

    logger.debug(f"[KöppenGeiger] Assigned {len(result)} cells to {n_zones} KG zones")
    logger.debug("[KöppenGeiger] Zone distribution:")
    for code, count in zone_counts.items():
        label = KG_LABELS.get(code, "?")
        logger.debug(f"  {label} ({code}): {count} cells")

    return result


def perform_koppen_geiger_assignment(
    features_df: pd.DataFrame,
    output_dir: str,
    aggregation: str = "koppen_geiger",
    cold_threshold: float = 0.0,
    rules: str = DEFAULT_KOPPEN_RULES,
) -> dict:
    """
    Assign cells to Köppen–Geiger zones and save the result.

    This function mirrors the interface of perform_ecoregion_assignment()
    to allow seamless substitution in the LMNN pipeline.

    Args:
        features_df: DataFrame with cell features including monthly climatologies
        output_dir: Directory to save output files
        aggregation: Part of the file name: the labels are written to
            ``koppen_geiger_labels_<aggregation>.csv`` (default ``"koppen_geiger"``).
        cold_threshold: Temperature threshold for C/D boundary
        rules: ``"peel2007"`` (default) or ``"climclusterpy-0.6"``; see
            :func:`classify_koppen_from_features`.

    Returns
    -------
        Dict with keys:
        - labels_csv: Path to saved labels CSV file
        - n_clusters: Number of KG zones found
        - zone_counts: Dict mapping KG codes to cell counts
    """
    os.makedirs(output_dir, exist_ok=True)

    # Assign cells
    labels_df = assign_cells_to_koppen_geiger(features_df, cold_threshold, rules=rules)

    # Save labels CSV
    labels_file = os.path.join(output_dir, f"koppen_geiger_labels_{aggregation}.csv")
    labels_df.to_csv(labels_file, index=False)
    logger.debug(f"[KöppenGeiger] Saved labels to: {labels_file}")

    # Compute statistics
    n_zones = labels_df["cluster_label"].nunique()
    zone_counts = labels_df["cluster_label"].value_counts().to_dict()

    return {
        "labels_csv": labels_file,
        "n_clusters": n_zones,
        "zone_counts": zone_counts,
        "zone_labels": KG_LABELS,
        "rules": rules,
    }


def get_koppen_geiger_label(code: int) -> str:
    """
    Get the string label for a KG class code.

    Args:
        code: Integer class code (1-30)

    Returns
    -------
        String label (e.g., "Cfa", "BWh") or "Unknown" if invalid
    """
    return KG_LABELS.get(code, "Unknown")
