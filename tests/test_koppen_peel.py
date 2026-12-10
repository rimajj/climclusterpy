"""Köppen–Geiger rules of Peel et al. (2007), as used by Beck et al. (2018, 2023).

One test per rule boundary, a few cells computed by hand, and the old rule set
(``rules="climclusterpy-0.6"``) still reachable with its documented differences.
Months are January..December; April-September is index 3..8.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climclusterpy.supervision import (
    KG_LABELS,
    classify_koppen_from_features,
)


def _frame(cells) -> pd.DataFrame:
    """``cells`` is a list of (temperature[12], precipitation[12], latitude)."""
    rows = []
    for i, (t, p, lat) in enumerate(cells):
        assert len(t) == 12 and len(p) == 12
        row = {"cell_id": i, "latitude": lat, "longitude": 0.0}
        row.update({f"tas_month_{m + 1:02d}": float(t[m]) for m in range(12)})
        row.update({f"pr_month_{m + 1:02d}": float(p[m]) for m in range(12)})
        rows.append(row)
    return pd.DataFrame(rows)


def _kg(t, p, lat=45.0, **kw) -> str:
    code = int(classify_koppen_from_features(_frame([(t, p, lat)]), **kw)[0])
    return KG_LABELS.get(code, "none")


def _half(summer, winter):
    """12 months with ``summer`` in April-September and ``winter`` in October-March."""
    out = [0.0] * 12
    s = list(summer) if np.ndim(summer) else [summer] * 6
    w = list(winter) if np.ndim(winter) else [winter] * 6
    for k, m in enumerate(range(3, 9)):
        out[m] = s[k]
    for k, m in enumerate([9, 10, 11, 0, 1, 2]):
        out[m] = w[k]
    return out


# A temperate profile: MAT 9.75, Thot 18, Tcold 2, five months above 10 -> C?b
T_TEMPERATE = [2, 3, 6, 9, 13, 16, 18, 17, 14, 10, 6, 3]
# Uniform 15 degC: C, no month above 22, twelve above 10 -> C?b; MAT 15 -> 10*Pth = 300 + offset
T_15 = [15.0] * 12


class TestHandComputedCells:
    def test_35_mm_every_month_is_cfb(self):
        # MAT 9.75, MAP 420 > 10*Pth = 20*9.75 + 140 = 335 -> not B. Psdry 35 < 40 but not
        # < Pwwet/3 = 11.7 -> not s; Pwdry 35 not < Pswet/10 -> not w. Thot 18, 5 months > 10.
        assert _kg(T_TEMPERATE, [35.0] * 12) == "Cfb"
        # The 0.6 rules compared the driest summer month with MAP/3 = 140: Csb.
        assert _kg(T_TEMPERATE, [35.0] * 12, rules="climclusterpy-0.6") == "Csb"

    def test_cold_arid_cell_is_arid_not_tundra(self):
        # Thot 9 (polar by temperature), MAT 5, MAP 120 < 10*Pth = 100 + 140 = 240 -> B,
        # MAP < 5*Pth = 120? no (equal) -> BS; MAT < 18 -> k. B takes precedence over E.
        t = [1, 2, 3, 5, 7, 8, 9, 8, 7, 5, 3, 2]
        assert _kg(t, [10.0] * 12) == "BSk"
        assert _kg(t, [9.0] * 12) == "BWk"
        assert _kg(t, [10.0] * 12, rules="climclusterpy-0.6") == "ET"

    def test_d_does_not_override_b_summer(self):
        # Five months above 10, Tcold -40 < -38, Thot 18 -> b takes precedence over d.
        t = [-40, -35, -20, 0, 11, 15, 18, 15, 11, -5, -25, -38]
        assert _kg(t, [30.0] * 12) == "Dfb"
        assert _kg(t, [30.0] * 12, rules="climclusterpy-0.6") == "Dfd"

    def test_d_class_where_neither_a_nor_b(self):
        # Two months above 10, Tcold -45 -> Dfd.
        t = [-45, -40, -30, -10, 5, 11, 15, 9, 0, -15, -30, -40]
        assert _kg(t, [30.0] * 12) == "Dfd"

    def test_warmest_month_exactly_10_is_tundra(self):
        t = [-10, -8, -4, 0, 4, 8, 10, 8, 4, 0, -4, -8]
        assert _kg(t, [50.0] * 12) == "ET"
        # 0.6 rules: no class (code 0) for exactly 10.0 degC
        assert _kg(t, [50.0] * 12, rules="climclusterpy-0.6") == "none"

    def test_tropical_classes(self):
        hot = [26.0] * 12
        assert _kg(hot, [100.0] * 12, lat=0.0) == "Af"
        # MAP 2000: Am threshold 100 - 80 = 20; driest month 30 -> Am
        p = [300.0] * 6 + [30.0] + [100.0 / 3] * 0 + [200.0] * 5
        p = [30.0, 200, 200, 200, 200, 200, 200, 200, 200, 120, 120, 130]
        assert sum(p) == 2000
        assert _kg(hot, p, lat=0.0) == "Am"
        p_dry = [10.0, 200, 200, 200, 200, 200, 200, 200, 200, 120, 120, 150]
        assert _kg(hot, p_dry, lat=0.0) == "Aw"


class TestBoundaries:
    # ----- B: MAP against 10*Pth and 5*Pth, strict "<" -----
    def test_b_threshold_is_strict(self):
        # Uniform 15 degC, summer share 50 % -> Pth = 2*15 + 14 = 44, 10*Pth = 440.
        p440 = _half([40, 40, 40, 40, 40, 20], [40, 40, 40, 40, 40, 20])
        assert sum(p440) == 440
        assert _kg(T_15, p440)[0] == "C"
        p439 = _half([40, 40, 40, 40, 40, 20], [40, 40, 40, 40, 40, 19])
        assert _kg(T_15, p439) == "BSk"

    def test_bw_threshold_is_strict(self):
        # 5*Pth = 220
        p220 = _half([20, 20, 20, 20, 20, 10], [20, 20, 20, 20, 20, 10])
        assert sum(p220) == 220
        assert _kg(T_15, p220) == "BSk"
        p219 = _half([20, 20, 20, 20, 20, 10], [20, 20, 20, 20, 20, 9])
        assert _kg(T_15, p219) == "BWk"

    def test_hot_arid_at_mat_18(self):
        t18 = [18.0] * 12  # also A by temperature: B takes precedence
        assert _kg(t18, [1.0] * 12) == "BWh"
        t = [17.5] * 12
        assert _kg(t, [1.0] * 12) == "BWk"

    def test_seventy_percent_rule_is_strict(self):
        # MAT 15. Summer share exactly 70 % -> Pth = 44 (10*Pth = 440); above 70 % -> 58 (580).
        p = _half(70.0, 30.0)  # MAP 600, summer share 0.7 exactly
        assert _kg(T_15, p)[0] == "C"
        p = _half(71.0, 29.0)  # MAP 600, 71 % in summer: 600 >= 580 -> not B
        assert _kg(T_15, p)[0] == "C"
        p = _half(71.0, 25.0)  # MAP 576 < 580 -> B
        assert _kg(T_15, p)[0] == "B"
        # Winter-heavy: Pth = 2*MAT = 30 -> 10*Pth = 300
        p = _half(7.0, 43.0)  # MAP 300, 86 % in winter -> not B (equal)
        assert _kg(T_15, p)[0] == "C"
        p = _half(7.0, 42.0)  # MAP 294 -> B
        assert _kg(T_15, p)[0] == "B"

    # ----- A, C, D, E by temperature -----
    def test_tcold_18_is_tropical(self):
        assert _kg([18.0] * 6 + [25.0] * 6, [100.0] * 12, lat=0.0) == "Af"
        assert _kg([17.9] * 6 + [25.0] * 6, [100.0] * 12, lat=0.0)[0] == "C"

    def test_tcold_0_is_continental(self):
        t = [0.0, 2, 6, 9, 13, 16, 18, 17, 14, 10, 6, 3]
        assert _kg(t, [60.0] * 12)[0] == "D"
        t[0] = 0.1
        assert _kg(t, [60.0] * 12)[0] == "C"

    def test_cold_threshold_minus_3(self):
        t = [-2.0, 2, 6, 9, 13, 16, 18, 17, 14, 10, 6, 3]
        assert _kg(t, [60.0] * 12)[0] == "D"
        assert _kg(t, [60.0] * 12, cold_threshold=-3.0)[0] == "C"

    def test_thot_10_and_0(self):
        t = [-20, -18, -14, -10, -4, 4, 10.0, 4, -4, -10, -14, -18]
        assert _kg(t, [30.0] * 12) == "ET"
        t2 = [-20, -18, -14, -10, -4, -2, 0.0, -2, -4, -10, -14, -18]
        assert _kg(t2, [30.0] * 12) == "EF"
        t3 = list(t)
        t3[6] = 10.01
        assert _kg(t3, [30.0] * 12)[0] == "D"

    # ----- third letter -----
    def test_thot_22_is_a(self):
        t = [5, 6, 9, 12, 16, 20, 22.0, 21, 18, 13, 9, 6]
        assert _kg(t, [80.0] * 12) == "Cfa"
        t[6] = 21.9
        assert _kg(t, [80.0] * 12) == "Cfb"

    def test_four_months_above_10_is_b(self):
        t = [2, 3, 5, 8, 10.5, 14, 16, 15, 9, 8, 5, 3]  # four months > 10
        assert _kg(t, [80.0] * 12) == "Cfb"
        t[4] = 10.0  # exactly 10 does not count
        assert _kg(t, [80.0] * 12) == "Cfc"

    def test_tcold_minus_38_is_d(self):
        t = [-38.0, -35, -25, -10, 5, 11, 15, 9, 0, -15, -30, -36]
        assert _kg(t, [30.0] * 12) == "Dfc"
        t[0] = -38.1
        assert _kg(t, [30.0] * 12) == "Dfd"

    # ----- A second letter -----
    def test_af_at_60_mm(self):
        hot = [26.0] * 12
        assert _kg(hot, [60.0] + [150.0] * 11, lat=0.0) == "Af"
        assert _kg(hot, [59.9] + [150.0] * 11, lat=0.0) == "Am"

    def test_am_boundary(self):
        hot = [26.0] * 12
        # MAP 1500 -> 100 - 60 = 40; driest month exactly 40 -> Am, 39 -> Aw
        p = [40.0] + [130.0] * 10 + [160.0]
        assert sum(p) == 1500
        assert _kg(hot, p, lat=0.0) == "Am"
        p = [39.0] + [130.0] * 10 + [161.0]
        assert _kg(hot, p, lat=0.0) == "Aw"

    # ----- s / w / f in C and D -----
    def test_s_needs_both_conditions(self):
        # Psdry 39 < 40 and < Pwwet/3 = 40 -> s
        p = _half([39, 60, 60, 60, 60, 60], [120] * 6)
        assert _kg(T_TEMPERATE, p) == "Csb"
        # Psdry 40 -> not s
        p = _half([40, 60, 60, 60, 60, 60], [120] * 6)
        assert _kg(T_TEMPERATE, p) == "Cfb"
        # Psdry 39 but Pwwet/3 = 39 -> not s
        p = _half([39, 60, 60, 60, 60, 60], [117] * 6)
        assert _kg(T_TEMPERATE, p) == "Cfb"

    def test_w_is_strict(self):
        # Pwdry < Pswet/10 = 20
        p = _half([200] * 6, [19.9, 60, 60, 60, 60, 60])
        assert _kg(T_TEMPERATE, p) == "Cwb"
        p = _half([200] * 6, [20.0, 60, 60, 60, 60, 60])
        assert _kg(T_TEMPERATE, p) == "Cfb"

    def test_s_and_w_tie_rule(self):
        # Both hold: Psdry 10 < 40 and < Pwwet/3; Pwdry 5 < Pswet/10.
        # More precipitation in winter -> s.
        p = _half([10, 100, 100, 100, 100, 100], [5, 200, 200, 200, 200, 200])
        assert _kg(T_TEMPERATE, p) == "Csb"
        # More in summer -> w.
        p = _half([10, 300, 300, 300, 300, 300], [5, 200, 200, 200, 200, 200])
        assert _kg(T_TEMPERATE, p) == "Cwb"

    def test_same_dry_season_rules_for_d(self):
        t = [-10, -6, 0, 6, 12, 16, 18, 17, 12, 6, -2, -8]
        assert _kg(t, [35.0] * 12) == "Dfb"  # the 0.6 rules gave a 30 mm limit
        p = _half([35, 60, 60, 60, 60, 60], [120] * 6)
        assert _kg(t, p) == "Dsb"
        assert _kg(t, p, rules="climclusterpy-0.6") == "Dfb"

    # ----- summer by temperature -----
    def test_summer_is_the_warmer_half_year(self):
        # Southern hemisphere: October-March is warmer. Dry October-March = dry summer.
        t_south = [18, 17, 14, 10, 6, 3, 2, 3, 6, 9, 13, 16]
        p = _half([120] * 6, [39, 60, 60, 60, 60, 60])
        assert _kg(t_south, p, lat=-40.0) == "Csb"
        # The latitude does not matter, only which half-year is warmer.
        assert _kg(t_south, p, lat=40.0) == "Csb"
        # The 0.6 rules decided summer by hemisphere.
        assert _kg(t_south, p, lat=40.0, rules="climclusterpy-0.6") != "Csb"


class TestRuleSelection:
    def test_unknown_rules_are_refused(self):
        with pytest.raises(ValueError, match="peel2007"):
            classify_koppen_from_features(_frame([(T_15, [50.0] * 12, 0.0)]), rules="peel")

    def test_default_is_peel(self):
        df = _frame([(T_TEMPERATE, [35.0] * 12, 45.0)])
        assert (
            classify_koppen_from_features(df)[0]
            == classify_koppen_from_features(df, rules="peel2007")[0]
        )

    def test_one_hand_built_cell_per_class(self):
        hot = [26.0] * 12
        t_ca = [5, 6, 9, 12, 16, 20, 24, 23, 18, 13, 9, 6]
        t_cc = [2, 3, 5, 7, 9, 11, 13, 12, 9, 6, 4, 3]
        t_da = [-10, -6, 2, 10, 17, 21, 24, 22, 16, 8, 0, -7]
        t_db = [-10, -6, 0, 6, 12, 16, 18, 17, 12, 6, -2, -8]
        t_dc = [-20, -18, -10, -2, 6, 12, 14, 11, 4, -5, -14, -19]
        t_dd = [-45, -40, -30, -10, 5, 11, 15, 9, 0, -15, -30, -40]
        p_f = [60.0] * 12
        p_s = _half([30, 60, 60, 60, 60, 60], [120] * 6)
        p_w = _half([200] * 6, [15, 60, 60, 60, 60, 60])
        cases = {
            "Af": (hot, [100.0] * 12),
            "Am": (hot, [30.0, 200, 200, 200, 200, 200, 200, 200, 200, 120, 120, 130]),
            "Aw": (hot, [10.0, 200, 200, 200, 200, 200, 200, 200, 200, 120, 120, 150]),
            "BWh": ([25.0] * 12, [1.0] * 12),
            "BWk": (T_15, [1.0] * 12),
            "BSh": ([25.0] * 12, [40.0] * 12),
            "BSk": (T_15, [20.0] * 12),
            "ET": ([-20, -18, -14, -10, -4, 4, 10, 4, -4, -10, -14, -18], [30.0] * 12),
            "EF": ([-20, -18, -14, -10, -4, -2, 0, -2, -4, -10, -14, -18], [30.0] * 12),
        }
        for letter, t in (("a", t_ca), ("b", T_TEMPERATE), ("c", t_cc)):
            for second, p in (("f", p_f), ("s", p_s), ("w", p_w)):
                cases[f"C{second}{letter}"] = (t, p)
        for letter, t in (("a", t_da), ("b", t_db), ("c", t_dc), ("d", t_dd)):
            for second, p in (("f", p_f), ("s", p_s), ("w", p_w)):
                cases[f"D{second}{letter}"] = (t, p)
        assert set(cases) == set(KG_LABELS.values())
        names = list(cases)
        frame = _frame([(cases[k][0], cases[k][1], 45.0) for k in names])
        got = [KG_LABELS.get(int(c), "none") for c in classify_koppen_from_features(frame)]
        assert dict(zip(names, got)) == {k: k for k in names}

    def test_create_regions_and_compute_supervision_accept_koppen_rules(self, tmp_path):
        from climclusterpy import compute_supervision

        df = _frame([(T_TEMPERATE, [35.0] * 12, 45.0)])
        new = compute_supervision("koppen_geiger", features=df, output_dir=str(tmp_path / "a"))
        old = compute_supervision(
            "koppen_geiger",
            features=df,
            koppen_rules="climclusterpy-0.6",
            output_dir=str(tmp_path / "b"),
        )
        assert KG_LABELS[int(new.labels["cluster_label"][0])] == "Cfb"
        assert KG_LABELS[int(old.labels["cluster_label"][0])] == "Csb"
