"""Hand-checkable values of the Köppen and ecology diagnostic features.

Every expected number below is derived in the test from the documented formula, on
inputs small enough (one to three cells) to verify on paper.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from climclusterpy.features import (
    compute_all_ecology_diagnostic_features,
    compute_kg_diagnostic_features,
)
from climclusterpy.features.climate import DAYS_PER_MONTH
from climclusterpy.features.diagnostics import (
    ECOLOGY_DIAGNOSTIC_FEATURES,
    _compute_wettest_quarter_fraction,
    compute_dry_spell_features,
    compute_growing_season_features,
    compute_vpd_features,
    compute_water_balance_features,
)


def _e_s(t_celsius: float) -> float:
    """Saturation vapour pressure [kPa] (Tetens), as documented in the module."""
    return 0.611 * math.exp(17.27 * t_celsius / (t_celsius + 237.3))


def _const(value: float, n_cells: int = 1) -> np.ndarray:
    return np.full((n_cells, 12), value, dtype=np.float64)


# ---------------------------------------------------------------------------
# Köppen diagnostics (the basics are covered in test_feature_pipeline.py)
# ---------------------------------------------------------------------------


def test_kg_temperature_extremes_are_the_coldest_and_warmest_month():
    T = np.arange(12, dtype=float)[None, :] - 3.0  # -3 .. 8
    out = compute_kg_diagnostic_features(T, _const(50.0), np.array([45.0]))
    assert out["kg_diag_T_cold"][0] == pytest.approx(-3.0)
    assert out["kg_diag_T_warm"][0] == pytest.approx(8.0)
    assert all(v.dtype == np.float32 for v in out.values())


def test_kg_seasonality_ratio_uses_a_floor_for_a_rainless_month():
    """A driest month of 0 mm is read as 0.1 mm, so the ratio stays finite."""
    P = np.zeros((2, 12))
    P[0, 5] = 5.0  # 5 / 0.1 = 50
    P[1, 5] = 50.0  # 50 / 0.1 = 500 -> clipped to 100
    out = compute_kg_diagnostic_features(_const(10.0, 2), P, np.array([10.0, 10.0]))
    np.testing.assert_allclose(out["kg_diag_P_seasonality_ratio"], [50.0, 100.0])


def test_kg_seasonality_ratio_is_one_for_uniform_rain():
    out = compute_kg_diagnostic_features(_const(10.0), _const(30.0), np.array([10.0]))
    assert out["kg_diag_P_seasonality_ratio"][0] == pytest.approx(1.0)


def test_kg_hemisphere_is_decided_per_cell_and_the_equator_counts_as_north():
    P = np.full((3, 12), 80.0)
    P[:, 6] = 4.0  # July (NH summer, SH winter)
    P[:, 0] = 9.0  # January (NH winter, SH summer)
    out = compute_kg_diagnostic_features(_const(10.0, 3), P, np.array([30.0, -30.0, 0.0]))
    np.testing.assert_allclose(out["kg_diag_P_dry_summer"], [4.0, 9.0, 4.0])
    np.testing.assert_allclose(out["kg_diag_P_dry_winter"], [9.0, 4.0, 9.0])


# ---------------------------------------------------------------------------
# Vapour-pressure deficit
# ---------------------------------------------------------------------------


def test_vpd_equals_saturation_pressure_in_perfectly_dry_air():
    T = np.zeros((1, 12))
    T[0, 6:] = 30.0  # six months at 0 °C, six at 30 °C
    out = compute_vpd_features(T, np.array([0.0]))
    e0, e30 = _e_s(0.0), _e_s(30.0)
    assert out["eco_diag_vpd_mean"][0] == pytest.approx((e0 + e30) / 2, rel=1e-5)
    assert out["eco_diag_vpd_max_monthly"][0] == pytest.approx(e30, rel=1e-5)
    # only the 30 °C months exceed the 1 kPa stress threshold (e_s(0) = 0.611)
    assert out["eco_diag_vpd_stress_months"][0] == 6


def test_vpd_is_zero_in_saturated_air():
    """Relative humidity is capped at 100 %, so very moist air gives no deficit."""
    out = compute_vpd_features(_const(20.0), np.array([0.5]))
    assert out["eco_diag_vpd_mean"][0] == 0.0
    assert out["eco_diag_vpd_max_monthly"][0] == 0.0
    assert out["eco_diag_vpd_stress_months"][0] == 0


def test_vpd_with_partial_humidity_matches_the_formula():
    T, q = 20.0, 0.005
    e_s = _e_s(T)
    rh = 100.0 * q * 101.325 / (0.622 * e_s)
    expected = e_s * (1 - rh / 100.0)
    out = compute_vpd_features(_const(T), np.array([q]))
    assert 0 < rh < 100
    assert out["eco_diag_vpd_mean"][0] == pytest.approx(expected, rel=1e-5)


# ---------------------------------------------------------------------------
# Growing season
# ---------------------------------------------------------------------------


def test_days_per_month_is_a_365_day_year():
    assert sum(DAYS_PER_MONTH) == 365


def test_growing_degree_days_for_a_constant_warm_year():
    out = compute_growing_season_features(_const(15.0))
    assert out["eco_diag_gdd_5"][0] == pytest.approx(10.0 * 365)
    assert out["eco_diag_gdd_10"][0] == pytest.approx(5.0 * 365)
    assert out["eco_diag_frost_free_days"][0] == pytest.approx(365.0)


def test_growing_degree_days_count_only_the_warm_month():
    T = _const(-20.0)
    T[0, 0] = 7.0  # January (31 days), 2 degrees above the 5 °C base
    out = compute_growing_season_features(T)
    assert out["eco_diag_gdd_5"][0] == pytest.approx(2.0 * 31)
    assert out["eco_diag_gdd_10"][0] == 0.0
    assert out["eco_diag_frost_free_days"][0] == pytest.approx(31.0)


def test_frost_free_days_ramp_linearly_around_zero_degrees():
    """0 °C is half frost-free; the ramp runs from -2.5 °C (none) to +2.5 °C (all)."""
    T = np.vstack([_const(0.0), _const(-2.5), _const(1.25)])
    out = compute_growing_season_features(T)
    np.testing.assert_allclose(out["eco_diag_frost_free_days"], [182.5, 0.0, 0.75 * 365])
    np.testing.assert_allclose(out["eco_diag_gdd_5"], [0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# Water balance
# ---------------------------------------------------------------------------


def _priestley_taylor_annual_pet(t_celsius: float, rsds: float) -> float:
    rn = 0.77 * rsds * 0.0864
    delta = 4098.0 * _e_s(t_celsius) / (t_celsius + 237.3) ** 2
    return 1.26 * delta / (delta + 0.066) * rn / 2.45 * 365


def test_pet_and_p_pet_ratio_follow_priestley_taylor():
    T, rsds, p_month = 20.0, 200.0, 50.0
    pet_annual = _priestley_taylor_annual_pet(T, rsds)
    out = compute_water_balance_features(_const(p_month), _const(T), np.array([rsds]))
    assert out["eco_diag_pet_mean"][0] == pytest.approx(pet_annual / 12, rel=1e-5)
    assert out["eco_diag_p_pet_ratio"][0] == pytest.approx(12 * p_month / pet_annual, rel=1e-5)
    # daily PET here is ~5 mm, i.e. > 50 mm in every month -> every month is in deficit
    assert out["eco_diag_water_deficit_months"][0] == 12


def test_water_deficit_months_count_only_months_drier_than_pet():
    T, rsds = 20.0, 200.0
    pet_daily = _priestley_taylor_annual_pet(T, rsds) / 365
    P = np.zeros((1, 12))
    P[0, :4] = 40 * pet_daily  # four months far wetter than their PET
    out = compute_water_balance_features(P, _const(T), np.array([rsds]))
    assert out["eco_diag_water_deficit_months"][0] == 8


def test_p_pet_ratio_is_clipped_when_there_is_no_radiation():
    """Without radiation PET is 0; the annual PET is floored at 1 mm and the ratio clipped."""
    P = np.vstack([_const(100.0), _const(0.0), _const(0.5)])
    out = compute_water_balance_features(P, _const(10.0, 3), np.zeros(3))
    np.testing.assert_allclose(out["eco_diag_pet_mean"], 0.0)
    np.testing.assert_allclose(out["eco_diag_p_pet_ratio"], [10.0, 0.01, 6.0], rtol=1e-6)
    np.testing.assert_allclose(out["eco_diag_water_deficit_months"], 0.0)


# ---------------------------------------------------------------------------
# Dry spells and rainfall structure
# ---------------------------------------------------------------------------


def test_dry_spell_features_for_half_the_days_wet():
    out = compute_dry_spell_features(_const(60.0), np.array([0.5]), np.array([2.0]))
    assert out["eco_diag_precip_intensity_wet_days"][0] == pytest.approx(4.0)
    assert out["eco_diag_dry_spell_mean"][0] == pytest.approx(2.0)
    assert out["eco_diag_dry_spell_max"][0] == pytest.approx(
        -math.log(365) / math.log(0.5), rel=1e-6
    )
    assert out["eco_diag_precip_wettest_quarter_frac"][0] == pytest.approx(0.25)


def test_dry_spell_features_stay_bounded_at_the_extremes():
    wet_freq = np.array([0.0, 1.0])
    out = compute_dry_spell_features(_const(10.0, 2), wet_freq, np.array([1.0, -3.0]))
    # never wet: wet fraction floored at 1 %, spells capped at a year
    assert out["eco_diag_dry_spell_mean"][0] == pytest.approx(100.0)
    assert out["eco_diag_dry_spell_max"][0] == pytest.approx(365.0)
    assert out["eco_diag_precip_intensity_wet_days"][0] == pytest.approx(100.0)
    # always wet: dry fraction floored at 1 %; a negative mean rainfall counts as 0
    assert out["eco_diag_dry_spell_mean"][1] == pytest.approx(1.0)
    assert out["eco_diag_dry_spell_max"][1] == pytest.approx(
        -math.log(365) / math.log(0.01), rel=1e-6
    )
    assert out["eco_diag_precip_intensity_wet_days"][1] == 0.0


def test_wettest_quarter_wraps_around_the_turn_of_the_year():
    P = np.zeros((3, 12))
    P[0, [11, 0, 1]] = 100.0  # December-February: all the rain in one wrapped quarter
    P[1, :] = 10.0  # uniform: a quarter is a quarter
    # row 2 stays dry: the annual total is floored at 1 mm, giving 0 instead of 0/0
    np.testing.assert_allclose(_compute_wettest_quarter_fraction(P), [1.0, 0.25, 0.0])


# ---------------------------------------------------------------------------
# All ecology diagnostics together
# ---------------------------------------------------------------------------


def test_all_ecology_diagnostics_combines_the_four_groups():
    rng = np.random.default_rng(3)
    n = 4
    T = rng.uniform(-10, 30, (n, 12))
    P = rng.uniform(0, 200, (n, 12))
    q = rng.uniform(0.001, 0.02, n)
    rsds = rng.uniform(50, 300, n)
    wet = rng.uniform(0.05, 0.9, n)
    pr = rng.uniform(0.1, 8, n)

    out = compute_all_ecology_diagnostic_features(T, P, q, rsds, wet, pr)

    assert set(out) == set(ECOLOGY_DIAGNOSTIC_FEATURES)
    expected = {
        **compute_vpd_features(T, q),
        **compute_growing_season_features(T),
        **compute_water_balance_features(P, T, rsds),
        **compute_dry_spell_features(P, wet, pr),
    }
    for name, values in out.items():
        assert values.shape == (n,), name
        assert values.dtype == np.float32, name
        np.testing.assert_array_equal(values, expected[name], err_msg=name)
