from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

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
    assert s.searched[0] <= s.P_lo <= s.P_hi <= s.searched[1] * (1 + 1e-9)
    assert s.curve.P_d.max() <= FAST.p_max_d * (1 + 1e-9) and s.open


def test_errors_of_a_set_the_orbit_cannot_explain_are_raised():
    """Gaia errors quoted 1.6 times too small are found and raised; correct ones are left alone."""
    from longarc.periodscan import apply_inflation, scan_with_clipping, set_inflation
    cfg = Config(n_period=20, e_grid=(0.0, 0.4), n_tau=6)
    gaia, ground = make_star(seed=3, n_ps1=20, n_ztf=60)
    assert set_inflation(gaia, ground, cfg) == {}
    low = gaia.assign(sig=gaia.sig / 1.6)
    f = set_inflation(low, ground, cfg); assert set(f) == {"gaia"} and 1.3 < f["gaia"] < 1.95
    g2, gr2 = apply_inflation(low, ground, f)
    assert np.allclose(g2.sig, low.sig * f["gaia"]) and gr2.sig.equals(ground.sig) and np.allclose(low.sig, gaia.sig / 1.6)
    bad = ground.assign(sig=np.where(ground.survey == "ps1", ground.sig / 2.0, ground.sig))
    f = set_inflation(gaia, bad, cfg); assert set(f) == {"ps1"} and 1.5 < f["ps1"] < 2.5
    s, _, _ = scan_with_clipping(low, ground, cfg)
    assert set(s.inflation) == {"gaia"} and s.summary()["inflation"] == s.inflation
    assert 0.6 < s.chi["gaia"][0] / s.chi["gaia"][1] < 1.4                # the scan ran on the raised errors
    assert set_inflation(low, ground, Config(n_period=20, e_grid=(0.0, 0.4), n_tau=6, set_inflate_p=None)) == {}


def test_mass_function_range_includes_the_linear_term_uncertainty():
    """The error of the linear terms at fixed period, eccentricity and phase is part of the range."""
    from longarc.orbit import thiele_innes
    from longarc.search import ellipsoids, mass_ends

    def ends(a0, s_parallax, s):                                          # of a0 / parallax two sigma away, for these errors of the parallax and of A to G
        p = np.array([[2.0, *thiele_innes(a0, 0.7, 1.9, 0.3)]]); k2 = np.array([4.0]); var = np.square([s_parallax, s, s, s, s])
        return np.exp(mass_ends(p, k2, ellipsoids(p, np.diag(var)[None], np.diag(1.0 / var)[None], k2))[0])

    assert np.allclose(ends(20.0, 0.02, 1e-5), [20.0 / 2.04, 20.0 / 1.96], rtol=1e-4)
    lo, hi = ends(20.0, 1.1, 1e-4); assert np.isinf(hi) and np.isclose(lo, 20.0 / 4.2, rtol=1e-4)      # the parallax may be zero: no upper limit
    # a size known to 2.5 sigma: the terms are a matrix with singular values 1 and 0.3, the size is the larger, and both may shrink to 0.2056
    assert np.allclose(ends(1.0, 1e-5, 0.4), [0.2056 / 2, 1.8 / 2], rtol=0.005)

    # correlated errors: the smallest is often an orbit seen face-on, where the size has a kink.  Against an optimiser that rounds it off
    rng = np.random.default_rng(4); p = np.array([[rng.uniform(4, 12), *thiele_innes(1.0, *rng.uniform(0, 6.28, 2), rng.uniform(-1, 1))] for _ in range(20)])
    M = rng.standard_normal((20, 5, 7)) * np.array([1.0, 0.4, 0.4, 0.4, 0.4])[:, None]; cov = M @ M.transpose(0, 2, 1); nine = np.full(20, 9.0)
    cov *= (np.einsum("jk,jkl,jl->j", p[:, 1:], np.linalg.inv(cov[:, 1:, 1:]), p[:, 1:]) / rng.uniform(41, 150, 20))[:, None, None]      # what the orbit gains
    got = mass_ends(p, nine, ellipsoids(p, cov, np.linalg.inv(cov), nine))[:, 0]

    def ln_size(x, w):
        a, b = np.hypot(x[1] + x[4], x[2] - x[3]), np.hypot(x[1] - x[4], x[2] + x[3]); return np.log((np.hypot(a, w) + np.hypot(b, w)) / (2.0 * x[0]))

    for k in range(20):
        L = np.linalg.cholesky(cov[k]); y = np.zeros(5); inside = dict(type="ineq", fun=lambda y: 9.0 - y @ y, jac=lambda y: -2.0 * y)
        for w in (0.3, 0.1, 0.03, 0.01, 0.003):
            y = minimize(lambda y: ln_size(p[k] + L @ y, w), y + 1e-3, method="SLSQP", constraints=inside).x
        got[k] -= ln_size(p[k] + L @ y, 0.0)
    assert np.median(np.abs(got)) < 0.002 and np.sort(np.abs(got))[17] < 0.05
    gaia, ground = make_star(seed=5, n_ps1=20, n_ztf=40)
    gaia, ground, truth = inject_orbit(gaia, ground, 8.0, 9.0, 2.0, seed=2)
    s = scan(OrbitModel(gaia, ground), FAST)
    al = s.allowed                                       # the allowed grid points alone span less than the reported range
    assert s.fm_lo < al.fm.min() and s.fm_hi > al.fm.max()


def test_a_short_eccentric_orbit_needs_a_larger_gain():
    """The search tries far more of these than of long ones, so one of them fits the noise better."""
    from longarc.periodscan import needed_gain
    fit = lambda P, e, gain: classify(dict(best=dict(P_d=P, e=e, fm=5000.0), dchi2_orbit=gain, fm_lo=100.0, open=False, n_values=400, n_par=12), FAST)
    assert fit(16.2, 0.99, 62.0) == "no orbit" and fit(16.2, 0.99, 75.0) == "candidate"
    assert fit(4000.0, 0.99, 51.0) == fit(700.0, 0.1, 51.5) == "candidate" and fit(4000.0, 0.1, 49.0) == "no orbit"
    assert needed_gain(dict(P_d=1000.0, e=0.9), FAST) == 50.0 and np.isclose(needed_gain(dict(P_d=10.0, e=0.0), FAST), 50 + 2 * np.log(100))


def test_a_fit_with_too_few_positions_is_not_classed():
    """14 Gaia transits and no survey positions: 12 free parameters fit any signal, so the class is "no orbit"."""
    from longarc import too_few_data
    gaia, _ = make_star(seed=14, n_gaia=14, n_ps1=0, n_ztf=0)
    gaia, _, _ = inject_orbit(gaia, None, m2=10.0, period_yr=12.0, parallax_mas=2.0, seed=3)
    s = scan(OrbitModel(gaia, None), FAST)
    assert s.n_par == 12 and s.n_values == 14
    assert s.dchi2_orbit > FAST.min_dchi2_orbit                           # the orbit "explains" the data ...
    assert classify(s, replace(FAST, min_dof=-99)) != "no orbit"          # ... and would be classed without the check
    assert too_few_data(s, FAST) == "too few data: 14 astrometric values for 12 free parameters"
    assert classify(s, FAST) == "no orbit"
    # enough transits: the check stays silent and the class is as before
    gaia, ground = make_star(seed=11)
    gaia, ground, _ = inject_orbit(gaia, ground, m2=10.0, period_yr=12.0, parallax_mas=2.0, seed=7)
    s = scan(OrbitModel(gaia, ground), FAST)
    assert too_few_data(s, FAST) is None and classify(s, FAST) == "candidate"
    # velocities do not make up for missing positions, and a result saved without the count is not judged
    d = dict(s.summary(), n_values=14 + 44, n_par=12, chi=dict(gaia=[5.0, 14], rv=[40.0, 44]))
    assert too_few_data(d, FAST) == "too few data: 14 astrometric values for 12 free parameters" and classify(d, FAST) == "no orbit"
    d.pop("n_par")
    assert too_few_data(d, FAST) is None and classify(d, FAST) == "candidate"
