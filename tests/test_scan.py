from dataclasses import replace

import numpy as np

from longarc import Config, OrbitModel, classify, scan, scan_with_clipping
from longarc.inject import dark_companion_a0, inject_orbit
from synthetic import make_star

FAST = replace(Config(), n_period=40, n_tau=20, n_cloud=150)


def test_injected_black_hole_is_recovered():
    gaia, ground = make_star(seed=11)
    gaia, ground, truth = inject_orbit(gaia, ground, m2=10.0, period_yr=12.0, parallax_mas=2.0, seed=7)
    assert truth["a0"] == dark_companion_a0(2.0, 1.0, 10.0, 12.0)
    s, dropped, _ = scan_with_clipping(gaia, ground, FAST)
    assert abs(s.best["P_d"] / truth["P_d"] - 1) < 0.1
    assert s.fm_lo <= truth["fm"] <= s.fm_hi
    assert s.fm_lo <= s.best["fm"] <= s.fm_hi
    assert s.P_lo <= s.best["P_d"] <= s.P_hi and not s.open
    assert classify(s, FAST) == "candidate"
    assert len(dropped) < 0.05 * 240
    assert {"P_d", "chi2", "fm", "fm_allowed_min", "n_allowed"} <= set(s.curve.columns)


def test_single_star_shows_no_orbit():
    gaia, ground = make_star(seed=12)
    s = scan(OrbitModel(gaia, ground), FAST)
    assert s.dchi2_orbit < FAST.min_dchi2_orbit
    assert classify(s, FAST) == "no orbit"


def test_low_mass_companion_is_ordinary():
    gaia, ground = make_star(seed=13, parallax=20.0)
    gaia, ground, truth = inject_orbit(gaia, ground, m2=0.1, period_yr=8.0, parallax_mas=20.0, m1=0.3, seed=2)
    s, _, _ = scan_with_clipping(gaia, ground, FAST)
    assert abs(s.best["P_d"] / truth["P_d"] - 1) < 0.1
    assert s.fm_hi < 1.0 and classify(s, FAST) == "ordinary"


def test_outlier_epochs_are_clipped():
    gaia, ground = make_star(seed=14)
    gaia, ground, _ = inject_orbit(gaia, ground, m2=10.0, period_yr=12.0, parallax_mas=2.0, seed=3)
    ground.loc[[5, 60, 120], "x"] += 400.0
    s, dropped, kept = scan_with_clipping(gaia, ground, FAST)
    assert {"ps1:5", "ztf:60", "ztf:120"} <= set(dropped)
    assert len(kept) == len(ground) - len(dropped)


def test_allowed_periods_stay_inside_the_scan_limits():
    gaia, _ = make_star(seed=3)
    gaia, _, _ = inject_orbit(gaia, None, m2=0.3, period_yr=60.0, parallax_mas=10.0, seed=5)      # far longer than the data
    s = scan(OrbitModel(gaia, None), FAST)
    assert FAST.p_min_d <= s.P_lo <= s.P_hi <= FAST.p_max_d * (1 + 1e-9)
    assert s.curve.P_d.max() <= FAST.p_max_d * (1 + 1e-9) and s.open
