"""Joint astrometry and radial-velocity fits on synthetic stars."""
import numpy as np
import pytest
from scipy.optimize import least_squares, minimize

from longarc.config import Config
from longarc.joint import IP, KAPPA, JointModel, line_of_sight, prepare_rv, rv_basis, rv_curve, rv_slopes, semi_amplitude
from longarc.orbit import OrbitModel, kepler_E, orbit_offsets, thiele_innes
from longarc.periodscan import classify, find_minima, needed_gain, positions_first, scan
from longarc.search import coordinates, elements, search, surface

from synthetic import make_rv, make_star, true_rv

ELEMENTS = dict(period_yr=14.0, e=0.3, tau=0.37, a0=20.0, omega=1.1, Omega=2.3, cosi=0.45)


def star_with_orbit(seed=1, parallax=2.0, el=ELEMENTS, **kw):
    gaia, ground = make_star(seed=seed, parallax=parallax, **kw)
    A, B, F, G = thiele_innes(el["a0"], el["omega"], el["Omega"], el["cosi"])
    da, dd = orbit_offsets(gaia.t.to_numpy(), el["period_yr"], el["e"], el["tau"], A, B, F, G)
    th = np.radians(gaia.theta.to_numpy()); gaia["eta"] += np.sin(th) * da + np.cos(th) * dd
    if len(ground):
        da, dd = orbit_offsets(ground.t.to_numpy(), el["period_yr"], el["e"], el["tau"], A, B, F, G)
        ground["x"] += da; ground["y"] += dd
    return gaia, ground


def short_orbit(seed, period_d, e, a0, parallax, n_rv, sig, n_gaia=60, scale=1.0):
    """Gaia transits and velocities of a star on a short orbit; ``scale`` 0 leaves the orbit out of the velocities."""
    el = dict(ELEMENTS, period_yr=period_d / 365.25, e=e, a0=a0); gaia, _ = star_with_orbit(seed, parallax, el, n_gaia=n_gaia, gaia_sig=0.2, n_ps1=0, n_ztf=0)
    t = np.sort(np.random.default_rng(seed).uniform(2014, 2026, n_rv))
    return gaia, make_rv(t, *(el[k] for k in ("period_yr", "e", "tau", "a0", "omega", "Omega", "cosi")), parallax, sig=sig, seed=seed, scale=scale)


def test_line_of_sight_matches_campbell_elements():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, om, Om, ci = rng.uniform(1, 50), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(-1, 1)
        C, H = line_of_sight(*thiele_innes(a, om, Om, ci))
        si = np.sqrt(1 - ci ** 2); want = np.array([a * si * np.sin(om), a * si * np.cos(om)])
        got = np.array([C, H])
        assert min(np.abs(got - want).max(), np.abs(got + want).max()) < 1e-9 * a


def test_rv_basis_is_the_time_derivative():
    P, e, tau = 9.0, 0.6, 0.2; dt = np.linspace(-8, 9, 40); h = 1e-5

    def XY(d):
        E = kepler_E(2 * np.pi * (d / P - tau), e)
        return np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)

    Xd, Yd = rv_basis(dt, P, e, [tau])
    assert np.allclose(Xd[0], (XY(dt + h)[0] - XY(dt - h)[0]) / (2 * h), atol=1e-6)
    assert np.allclose(Yd[0], (XY(dt + h)[1] - XY(dt - h)[1]) / (2 * h), atol=1e-6)


def test_slopes_of_the_velocities_agree_with_differences():
    r = np.random.default_rng(1); dt = np.linspace(-4, 9, 25); th = coordinates(np.exp(r.uniform(3, 10, 200)), r.uniform(0.01, 0.95, 200), r.uniform(0, 1, 200))
    slopes = rv_slopes(dt, *elements(th))
    for k, d in enumerate(1e-7 * np.eye(3)):
        for got, up, down in zip(slopes, rv_basis(dt, *elements(th + d)), rv_basis(dt, *elements(th - d))):
            want = (up - down) / 2e-7; assert (np.abs(got[:, :, k] - want).max(1) < 1e-4 * np.abs(want).max(1)).all()


def test_rv_curve_agrees_with_independent_formula():
    el = ELEMENTS; A, B, F, G = thiele_innes(el["a0"], el["omega"], el["Omega"], el["cosi"])
    x = dict(A=A, B=B, F=F, G=G, parallax=2.0); t = np.linspace(2010, 2027, 60)
    want = true_rv(t, el["period_yr"], el["e"], el["tau"], el["a0"], el["omega"], el["Omega"], el["cosi"], 2.0)
    got = rv_curve(t, el["period_yr"], el["e"], el["tau"], x)
    assert min(np.abs(got - want).max(), np.abs(got + want).max()) < 1e-4
    K = semi_amplitude(el["period_yr"], el["e"], x)
    assert abs(K - 0.5 * (want.max() - want.min())) < 0.05 * K          # the grid samples the extremes well enough


@pytest.mark.parametrize("flip", [1.0, -1.0])
def test_joint_minimum_equals_brute_force(flip):
    """The reduced five-parameter iteration must find the minimum of the full problem, on either node."""
    el = ELEMENTS; gaia, ground = star_with_orbit()
    rv = make_rv(np.linspace(2012.0, 2026.5, 12), el["period_yr"], el["e"], el["tau"], el["a0"], el["omega"], el["Omega"], el["cosi"],
                 2.0, sig=0.8, seed=3, scale=flip)
    mod = JointModel(gaia, ground, rv)
    for P, e, tau in [(el["period_yr"], el["e"], el["tau"]), (11.0, 0.1, 0.5), (22.0, 0.55, 0.9)]:
        chi2, x = mod.fit(P, e, tau)
        nf = len(mod.fixed_names)
        C0 = mod._cols(P, e, np.array([tau]))[0]
        Xd, Yd = rv_basis(mod.rv_dt, P, e, [tau])

        def resid(v, sign):
            f, o, gam = v[:nf], v[nf:nf + 4], v[-1]
            Cc, Hh = line_of_sight(*o)
            m = gam + sign * KAPPA * (Cc * Xd[0] + Hh * Yd[0]) / f[IP]
            return np.concatenate([mod.yw - mod.Fw @ f - C0 @ o, (rv.v.to_numpy() - m) / rv.sig.to_numpy()])

        start = np.concatenate([[x[k] for k in mod.fixed_names], [x[k] for k in "ABFG"], [x["gamma"]]])
        best = min(least_squares(resid, start * (1 + 1e-3), args=(s,), xtol=1e-14, ftol=1e-14, gtol=1e-14).cost * 2 for s in (1.0, -1.0))
        assert chi2 == pytest.approx(best, abs=2e-3)


def test_chi_squared_with_velocities_is_that_of_the_residuals():
    """Two precise velocities and a short orbit: written out as a quadratic form, chi-squared came out thousands too low, or negative."""
    for seed in (5, 13, 22):
        gaia, rv = short_orbit(seed, 300.0, 0.3, 5.0, 1.5, 2, 0.05, n_gaia=13); m = JointModel(gaia, None, rv); r = np.random.default_rng(seed)
        P, e, tau = np.exp(r.uniform(0, np.log(400), 4000)) / 365.25, r.uniform(0, 0.95, 4000), r.uniform(0, 1, 4000); a = m._joint(P, e, tau)
        assert (a["chi2"] > a["chi2_ast_min"] - 1e-3).all()                 # never better than the positions alone
        for j in range(0, 4000, 500):
            res = m.yw - m.Fw @ a["xf"][j] - m._cols(P[j], e[j], tau[j:j + 1])[0] @ a["xo"][j]; v = m.rv_R @ (rv.v - a["D"][j] @ a["g"][j])
            assert a["chi2"][j] == pytest.approx(res @ res + v @ v, rel=1e-6, abs=1e-3)


@pytest.mark.parametrize("period_d, a0", [(40.0, 3.0), (3000.0, 5.0), (6000.0, 10.0)])
def test_velocities_without_a_signal_leave_an_orbit_seen_face_on(period_d, a0):
    """Such an orbit has no velocities, so the joint fit can be no worse than the best of them.  A single start on either sign ended up
    to 50 above it for orbits of years, and far more for shorter ones."""
    for seed in (0, 3, 5, 9, 10, 11):
        gaia, rv = short_orbit(seed, period_d, 0.3, a0, 2.0, 6, 0.03, n_gaia=22, scale=0.0); m = JointModel(gaia, None, rv)
        r = m._joint(period_d / 365.25, 0.3, [ELEMENTS["tau"]]); L = r["Lam"][0]; p = np.append(r["xf_ast"][0, IP], r["xo_ast"][0]); worse = []
        for s in (1, -1):                                                   # from (parallax, A, B): F = -B and G = A, or F = B and G = -A
            Q = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -s], [0, s, 0]]); d = Q @ np.linalg.solve(Q.T @ L @ Q, Q.T @ L @ p) - p; worse.append(d @ L @ d)
        assert r["chi2"][0] < r["chi2_ast_min"][0] + min(worse) + m.rv_c0 + 0.01


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_an_orbit_that_only_the_velocities_show_is_found(seed):
    """The positions alone, which used to choose the periods worth a try, say nothing about an orbit of a quarter of their errors."""
    gaia, rv = short_orbit(seed, 300.0, 0.1, 0.05, 1.0, 20, 0.1); b = search(JointModel(gaia, None, rv), 10.0, 20000.0).iloc[0]
    assert b.P_d == pytest.approx(300.0, abs=1.0) and b.chi2 < 100


@pytest.mark.parametrize("seed, period_d, a0", [(2, 6.0, 2.0), (12, 3.0, 1.0)])
def test_scan_gets_through_a_minimum_as_narrow_as_velocities_can_make_it(seed, period_d, a0):
    """Velocities 10,000 times more precise than their amplitude: rounding left no orbit inside the limits, and the scan stopped."""
    gaia, rv = short_orbit(seed, period_d, 0.3, a0, 5.0, 20, 0.02, n_gaia=13)
    s = scan(JointModel(gaia, None, rv), Config(p_min_d=1.0, p_max_d=2000.0, n_period=5, n_cloud=200, e_grid=(0.0, 0.5)))
    assert s.best["P_d"] == pytest.approx(period_d, rel=1e-4) and s.P_lo <= s.best["P_d"] <= s.P_hi and s.fm_lo <= s.best["fm"] <= s.fm_hi


def test_drawn_orbits_keep_to_precise_velocities():
    """Precise velocities confine the linear terms to a curved surface.  Drawn from a Gaussian in A, B, F and G, half the velocity curves
    were worse than the best by 18 and more."""
    P, e, tau = 3.0, ELEMENTS["e"], ELEMENTS["tau"]; el = dict(ELEMENTS, period_yr=P, a0=4.0, cosi=0.8); gaia, _ = star_with_orbit(3, 2.0, el, n_gaia=22, gaia_sig=0.3, n_ps1=0, n_ztf=0)
    rv = make_rv(np.linspace(2015, 2026, 15), *(el[k] for k in ("period_yr", "e", "tau", "a0", "omega", "Omega", "cosi")), 2.0, sig=0.01, seed=3); m = JointModel(gaia, None, rv)
    rng = np.random.default_rng(1); x = [m.draw_linear(P, e, tau, rng) for _ in range(400)]; K = np.array([semi_amplitude(P, e, v) for v in x])
    worse = [np.sum((m.rv_R @ (rv.v - rv_curve(rv.t, P, e, tau, v, v["rv_sign"]))) ** 2) - m._joint(P, e, [tau])["chi2_rv"][0] for v in x]
    assert 1.0 < np.median(worse) < 2.0 and 4.0 < np.percentile(worse, 95) < 9.0         # two terms are free: 1.4 and 6.0
    n = np.ones(4000); p = surface(m).draw(P * n, e * n, tau * n, rng); k = semi_amplitude(P, e, dict(zip(("parallax", "A", "B", "F", "G"), p.T)))
    assert np.median(k) == pytest.approx(np.median(K), abs=0.005) and np.std(k) == pytest.approx(np.std(K), rel=0.15)


@pytest.mark.parametrize("seed, period_d, a0, parallax, n_rv, sig, within", [(1, 300.0, 0.02, 2.0, 15, 0.02, 0.03), (2, 300.0, 1.0, 2.0, 15, 0.02, 0.03),
                                                                             (4, 3000.0, 2.0, 1.0, 15, 0.5, 0.03), (2, 2000.0, 1.5, 0.4, 5, 10.0, 0.1)])
def test_ends_of_the_mass_function_agree_with_a_general_optimiser(seed, period_d, a0, parallax, n_rv, sig, within):
    """The lowest and the highest that one orbit gives within a chi-squared of 9: seen in the velocities alone, in both, mostly in the positions,
    and in the positions alone."""
    gaia, rv = short_orbit(seed, period_d, 0.3, a0, parallax, n_rv, sig); m = JointModel(gaia, None, rv); P, e, tau = period_d / 365.25, 0.3, ELEMENTS["tau"]
    names = ("parallax", "A", "B", "F", "G"); best, x = m.fit(P, e, tau); x = np.array([x[n] for n in names]); c0, x0, cov = OrbitModel(gaia).fit(P, e, tau, cov=True)
    x0 = np.array([x0[n] for n in names]); L = np.linalg.inv(np.linalg.cholesky(cov)); s = np.sqrt(np.diag(cov))

    def chi2(y):                                                            # written without the code of the joint fit; either node may be the ascending one
        curve = rv_curve(rv.t, P, e, tau, dict(zip(names, x + s * y))); r = [rv.v - k * curve for k in (1, -1)]
        return c0 + np.sum((L @ (x + s * y - x0)) ** 2) + min(np.sum((v - np.mean(v)) ** 2) / sig ** 2 for v in r)

    def ln_fm(y):
        p = x + s * y; u, v = np.sum(p[1:] ** 2) / 2, p[1] * p[4] - p[2] * p[3]
        return 1.5 * np.log(u + np.sqrt(max(u * u - v * v, 0.0))) - 3 * np.log(max(p[0], 1e-6)) - 2 * np.log(P)

    assert chi2(np.zeros(5)) == pytest.approx(best, abs=1e-6); rng = np.random.default_rng(0); got = np.log(surface(m).masses(P, e, tau, best + 9.0)[1][0])
    for sign, end in zip((1, -1), got):
        found = []
        for _ in range(6):
            p = m.draw_linear(P, e, tau, rng); y = (np.array([p[n] for n in names]) - x) / s
            y = minimize(lambda y: sign * ln_fm(y), y, method="SLSQP", constraints=dict(type="ineq", fun=lambda y: best + 9.0 - chi2(y)), options=dict(ftol=1e-8)).x
            found += [ln_fm(y)] if chi2(y) < best + 9.01 else []
        assert end == pytest.approx(sign * min(sign * v for v in found), abs=within)


def test_an_orbit_seen_only_in_the_velocities_may_be_seen_edge_on():
    """The scan's lowest mass function used to be far above that, though it fits as well: the positions cannot tell the inclination."""
    el = dict(ELEMENTS, a0=0.05); gaia, rv = short_orbit(0, 300.0, 0.1, el["a0"], 1.0, 20, 0.05); P = 300.0 / 365.25
    s = scan(JointModel(gaia, None, rv), Config(p_min_d=200.0, p_max_d=500.0, n_period=5, n_cloud=200, e_grid=(0.0, 0.5)))
    edge_on = (el["a0"] * np.sqrt(1.0 - el["cosi"] ** 2)) ** 3 / P ** 2
    assert 0.85 * edge_on < s.fm_lo < 1.05 * edge_on and s.fm_hi > 10 * edge_on


def test_joint_recovers_orbit_and_node_sign():
    el = ELEMENTS; gaia, ground = star_with_orbit()
    for flip in (1.0, -1.0):
        rv = make_rv(np.linspace(2012.0, 2026.5, 15), el["period_yr"], el["e"], el["tau"], el["a0"], el["omega"], el["Omega"], el["cosi"],
                     2.0, sig=0.5, seed=5, scale=flip)
        mod = JointModel(gaia, ground, rv)
        chi2, x = mod.fit(el["period_yr"], el["e"], el["tau"])
        assert chi2 < mod.n + mod.n_rv + 4 * np.sqrt(2 * (mod.n + mod.n_rv))
        got = rv_curve(rv.t.to_numpy(), el["period_yr"], el["e"], el["tau"], x, sign=x["rv_sign"])
        want = flip * true_rv(rv.t.to_numpy(), el["period_yr"], el["e"], el["tau"], el["a0"], el["omega"], el["Omega"], el["cosi"], 2.0)
        assert np.abs(got - want).max() < 1.5
        assert abs(x["gamma"] - 10.0) < 1.0
        s = mod.rv_scale(el["period_yr"], el["e"], el["tau"])
        assert abs(abs(s["q"]) - 1.0) < 4 * s["q_err"] + 0.05 and s["chi2_dark"] < s["chi2_const"] - 50


def test_without_velocities_the_model_is_unchanged():
    gaia, ground = star_with_orbit()
    a, b = OrbitModel(gaia, ground), JointModel(gaia, ground, None)
    assert a.fit(13.0, 0.2, 0.4)[0] == pytest.approx(b.fit(13.0, 0.2, 0.4)[0])
    assert a.lnL(13.0, 0.2, 0.4) == pytest.approx(b.lnL(13.0, 0.2, 0.4))


def test_useless_velocities_change_nothing():
    """Velocities with enormous errors must leave the astrometric solution and likelihood where they were."""
    el = ELEMENTS; gaia, ground = star_with_orbit()
    rv = make_rv(np.linspace(2012.0, 2026.5, 10), el["period_yr"], el["e"], el["tau"], el["a0"], el["omega"], el["Omega"], el["cosi"], 2.0,
                 sig=1e5, seed=2)
    a, b = OrbitModel(gaia, ground), JointModel(gaia, ground, rv)
    ca, xa = a.fit(12.0, 0.25, 0.3); cb, xb = b.fit(12.0, 0.25, 0.3)
    assert cb - b.rv_c0 == pytest.approx(ca, abs=1e-2)
    assert all(abs(xa[k] - xb[k]) < 1e-4 * max(1.0, abs(xa[k])) for k in xa)
    assert b.lnL(12.0, 0.25, 0.3) + 0.5 * b.rv_c0 == pytest.approx(a.lnL(12.0, 0.25, 0.3), abs=1e-2)


def test_luminous_companion_shows_as_scale_above_one():
    """Light from the companion shrinks the photocentre orbit but not the star's velocity."""
    el = ELEMENTS; gaia, ground = star_with_orbit()
    rv = make_rv(np.linspace(2012.0, 2026.5, 20), el["period_yr"], el["e"], el["tau"], el["a0"], el["omega"], el["Omega"], el["cosi"], 2.0,
                 sig=0.5, seed=7, scale=2.5)
    s = JointModel(gaia, ground, rv).rv_scale(el["period_yr"], el["e"], el["tau"])
    assert abs(abs(s["q"]) - 2.5) < 5 * s["q_err"] + 0.1
    assert (abs(s["q"]) - 1.0) / s["q_err"] > 5 and s["chi2_dark"] - s["chi2_free"] > 25


def test_zero_point_prior_lets_a_second_instrument_count():
    """One epoch from another instrument is useless with a free offset and useful with a known one."""
    el = ELEMENTS; gaia, ground = star_with_orbit()
    args = (el["period_yr"], el["e"], el["tau"], el["a0"], el["omega"], el["Omega"], el["cosi"], 2.0)
    main = make_rv(np.linspace(2015.0, 2019.5, 10), *args, sig=1.0, seed=1, inst="a")
    other = make_rv([2025.5], *args, sig=1.0, seed=2, inst="b")
    import pandas as pd
    free = JointModel(gaia, ground, pd.concat([main, other.assign(zp_sig=1e4)], ignore_index=True))
    tied = JointModel(gaia, ground, pd.concat([main, other.assign(zp_sig=0.5)], ignore_index=True))
    only = JointModel(gaia, ground, main)
    th = (el["period_yr"], el["e"], el["tau"])
    assert free.rv_scale(*th)["q_err"] == pytest.approx(only.rv_scale(*th)["q_err"], rel=1e-3)
    assert tied.rv_scale(*th)["q_err"] < 0.9 * only.rv_scale(*th)["q_err"]


def test_prepare_rv_filters_and_scales():
    import pandas as pd
    d = pd.DataFrame(dict(t=[2015.0, 2016.0, 2017.0, np.nan, 2018.0], rv=[1.0, 2.0, 3.0, 4.0, 5.0], sig=[1.0, 1.0, 400.0, 1.0, 2.0],
                          inst=["a", "a", "a", "a", "b"], zp=[0.0, 0.0, 0.0, 0.0, 4.0], zp_sig=[0.5, 0.5, 0.5, 0.5, np.nan],
                          flag=["", "bad", "", "", ""]))
    r = prepare_rv(d, error_scale={"a": 2.0}, error_floor={"b": 3.0}, zp_sigma_default=2.0)
    assert list(r.t) == [2015.0, 2018.0] and list(r.v) == [1.0, 9.0]
    assert r.sig.tolist() == pytest.approx([2.0, np.hypot(2.0, 3.0)]) and r.zp_sig.tolist() == [0.5, 2.0]
    assert prepare_rv(d.iloc[:1]) is None and prepare_rv(None) is None


def test_velocities_close_an_open_period():
    """Astrometry over a short arc leaves the period open; a velocity curve picks the orbit."""
    el = dict(period_yr=24.0, e=0.2, tau=0.6, a0=60.0, omega=0.7, Omega=1.9, cosi=0.3)
    gaia, ground = star_with_orbit(seed=4, el=el, n_ps1=0, n_ztf=0)
    cfg = Config(n_period=30, n_tau=20, n_cloud=120, n_profile_iter=40, e_grid=(0.0, 0.2, 0.4, 0.6, 0.8))
    alone = scan(OrbitModel(gaia, None), cfg)
    args = (el["period_yr"], el["e"], el["tau"], el["a0"], el["omega"], el["Omega"], el["cosi"], 2.0)
    rv = make_rv(np.linspace(2006.0, 2026.5, 25), *args, sig=0.3, seed=9)
    both = scan(JointModel(gaia, None, rv), cfg)
    assert alone.open and not both.open
    assert both.P_lo < el["period_yr"] * 365.25 < both.P_hi
    fm_true = (el["a0"] / 2.0) ** 3 / el["period_yr"] ** 2
    assert both.fm_lo < fm_true < both.fm_hi and (both.fm_hi - both.fm_lo) < 0.5 * (alone.fm_hi - alone.fm_lo)
    assert both.n_values == len(gaia) + len(rv) and "rv" in both.chi


def test_injected_velocities_follow_the_injected_orbit():
    from longarc.inject import inject_orbit, inject_rv, rv_plan
    gaia, ground = make_star(seed=11)
    gaia, ground, truth = inject_orbit(gaia, ground, 8.0, 12.0, 2.0, seed=3)
    plan = rv_plan("followup", sig_gaia=2.0, seed=3)
    assert set(plan.inst) == {"gaia_rvs", "new"} and len(plan) == 33
    rv = inject_rv(plan, truth, seed=3)
    mod = JointModel(gaia, ground, rv)
    s = mod.rv_scale(truth["P_d"] / 365.25, truth["e"], truth["tau"])
    assert abs(abs(s["q"]) - 1.0) < 4 * s["q_err"] + 0.05
    with pytest.raises(ValueError):
        rv_plan("other")


def test_curve_check_reads_the_orbit_from_noisy_transit_curves():
    """Chi-squared curves with two minima each (one true, one spurious) still recover the factor on the orbit."""
    import pandas as pd
    from longarc.joint import curve_check
    el = ELEMENTS; A, B, F, G = thiele_innes(el["a0"], el["omega"], el["Omega"], el["cosi"])
    x = dict(A=A, B=B, F=F, G=G, parallax=2.0); rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(2014.6, 2020.0, 40)); v = np.arange(-200.0, 201.0, 1.0)
    true = 12.0 + rv_curve(t, el["period_yr"], el["e"], el["tau"], x)
    rows = []
    for k, (tk, vk) in enumerate(zip(t, true)):
        sig = 6.0; meas = vk + rng.normal(0, sig); fake = rng.uniform(-150, 150)
        c = -2.0 * np.log(np.exp(-0.5 * ((v - meas) / sig) ** 2) + 0.4 * np.exp(-0.5 * ((v - fake) / sig) ** 2) + 1e-6)
        rows.append(pd.DataFrame(dict(transit_id=k, bjd=2451545.0 + (tk - 2000.0) * 365.25, velocity=v, chi2=c)))
    r = curve_check(pd.concat(rows), el["period_yr"], el["e"], el["tau"], x)
    assert r["n"] == 40 and r["dchi2_plus"] > 25 and r["dchi2_minus"] < r["dchi2_plus"] - 25
    half = 0.5 * (r["q_hi"] - r["q_lo"])                       # the range is one sigma: allow three
    assert 0.02 < half < 0.3 and abs(r["q_best"] - 1.0) < 3 * half + 0.05
    assert r["p_perm"] < 0.01 and r["dchi2_dark"] > r["null_median"] + 20
    # a star at constant velocity: the predicted orbit gains nothing that chance does not
    flat = pd.concat(rows).assign(chi2=lambda d: np.concatenate([
        -2.0 * np.log(np.exp(-0.5 * ((v - 12.0 - rng.normal(0, 6.0)) / 6.0) ** 2) + 0.4 * np.exp(-0.5 * ((v - rng.uniform(-150, 150)) / 6.0) ** 2) + 1e-6)
        for _ in range(40)]))
    assert curve_check(flat, el["period_yr"], el["e"], el["tau"], x, n_perm=200)["p_perm"] > 0.02


def test_forecast_separates_heavy_and_light_orbits(tmp_path):
    """A heavy companion on the same orbit predicts a larger velocity change; the forecast reports the gap."""
    import pandas as pd
    from longarc.forecast import forecast_target
    from longarc.joint import semi_amplitude
    from longarc.workdir import Workdir
    wd = Workdir(tmp_path); el = ELEMENTS; rows = []
    for a0, fm in ((2.0, 0.05), (2.2, 0.06), (9.0, 4.0), (10.0, 5.5)):
        A, B, F, G = thiele_innes(a0, el["omega"], el["Omega"], el["cosi"]); x = dict(A=A, B=B, F=F, G=G, parallax=2.0)
        rows.append(dict(P_d=el["period_yr"] * 365.25, e=el["e"], tau=el["tau"], fm=fm, K=semi_amplitude(el["period_yr"], el["e"], x), **x))
    pd.DataFrame(rows).to_csv(wd.path("star", "allowed.csv"), index=False)
    r = forecast_target("star", wd, now=2027.0)
    assert r["status"] == "ok" and r["n_heavy"] == 2 and r["n_light"] == 2 and not r["used_velocities"]
    assert r["K_heavy"][0] > 4 * r["K_light"][1]
    for k in ("dv_gaia", "dv1", "dv2"):
        assert r[k + "_heavy"][0] > r[k + "_light"][1] and abs(r["gap_" + k] - (r[k + "_heavy"][0] - r[k + "_light"][1])) < 1e-9
    r = forecast_target("star", wd, now=2027.0, sig_new=0.2)   # the heavy orbits move by 1.3 and 3.0 km/s in one and two years, the light by 0.3 and 0.7
    assert r["detect"] == 0.5 and r["decide"] == 1.0
    assert forecast_target("star", wd, now=2027.0, sig_new=30.0)["decide"] == 0.0
    assert forecast_target("absent", wd)["status"] == "no scan"


def test_velocity_errors_grow_when_the_orbit_cannot_explain_the_scatter():
    """Quoted errors three times too small are found and raised; honest errors are left alone."""
    from longarc.pipeline import rv_inflation
    el = ELEMENTS; gaia, ground = star_with_orbit(seed=5); t = np.linspace(2014.7, 2020.0, 30); cfg = Config()
    out = {}
    for label, real in (("honest", 1.0), ("optimistic", 3.0)):
        rv = make_rv(t, parallax=2.0, sig=2.0 * real, seed=11, **el)
        rv["sig"] = 2.0                                           # what the table claims
        mod = JointModel(gaia, ground, rv)
        out[label] = rv_inflation(mod, dict(P_d=el["period_yr"] * 365.25, e=el["e"], tau=el["tau"]), cfg)
    assert out["honest"] == 1.0 and 2.2 < out["optimistic"] < 3.8


def eight_year_orbit(n_rv, sig, **kw):
    """Positions and velocities (at irregular dates) of a star on an orbit that the positions show, and its mass function."""
    el = dict(ELEMENTS, period_yr=8.0, a0=6.0); gaia, ground = star_with_orbit(seed=6, el=el, n_ztf=80); t = np.sort(np.random.default_rng(n_rv).uniform(2014.9, 2025.6, n_rv))
    return gaia, ground, make_rv(t, parallax=2.0, sig=sig, seed=3, **dict(el, **kw)), (el["a0"] / 2.0) ** 3 / el["period_yr"] ** 2


def jitter(gaia, ground, rv, cfg=Config()):
    from longarc.pipeline import rv_jitter
    mod, known = JointModel(gaia, ground, rv), {}
    return rv_jitter(mod, dict(chi2=float(find_minima(mod, positions_first(mod, cfg, known)[0], known).chi2.min())), cfg, known)


@pytest.mark.parametrize("n_rv, sig", [(3, 0.3), (6, 1.0), (25, 1.0)])
def test_an_extra_scatter_takes_up_the_motion_of_a_close_third_star(n_rv, sig):
    """It is found at any number of velocities, and there is none where the velocities follow the orbit."""
    gaia, ground, rv, _ = eight_year_orbit(n_rv, sig); third = 20.0 * (-1.0) ** np.arange(n_rv)
    assert jitter(gaia, ground, rv) == 0.0 and 5.0 < jitter(gaia, ground, rv.assign(v=rv.v + third)) < 30.0


def test_velocities_of_a_close_third_star_do_not_bend_the_orbit():
    from longarc.pipeline import scan_rv
    gaia, ground, rv, fm = eight_year_orbit(3, 0.3); rv["v"] += 20.0 * (-1.0) ** np.arange(3)
    cfg = Config(n_period=8, n_cloud=200, e_grid=(0.0, 0.3, 0.6)); s, _, used, info = scan_rv(gaia, ground, rv, cfg)
    assert np.allclose(used.sig, np.hypot(0.3, info["jitter"])) and s.fm_lo < fm < s.fm_hi and s.P_lo < 8.0 * 365.25 < s.P_hi
    bent = scan_rv(gaia, ground, rv, Config(**dict(cfg.as_dict(), rv_jitter_p=None)))[0]                    # as version 0.2.0 fitted them
    assert not bent.fm_lo < fm < bent.fm_hi


def test_constant_velocities_contradict_an_orbit_that_moves_the_star():
    """Where no orbit fits both, the positions keep theirs, and the verdict goes by the gain with the errors as given."""
    from longarc.pipeline import rv_verdict, scan_rv
    gaia, ground, rv, fm = eight_year_orbit(5, 0.3, scale=0.0); cfg = Config(n_period=8, n_cloud=200, e_grid=(0.0, 0.3, 0.6))
    s, _, _, info = scan_rv(gaia, ground, rv, cfg)
    assert info["jitter"] > 1.0 and info["gain"] < -9.0 and s.fm_lo < fm < s.fm_hi
    kept = dict(joint=dict(fm_lo=0.3, fm_hi=0.5), rv=dict(fm_lo=0.3, fm_hi=0.5), class_scan="ordinary", class_rv="ordinary")
    assert rv_verdict(dict(kept, rv_checks=dict(gain=-3.0, gain_as_given=info["gain"]))) == "contradicts"
    assert rv_verdict(dict(kept, rv_checks=dict(gain=-3.0))) == "no decision"


def test_velocities_do_not_make_an_orbit_that_the_positions_lack():
    """A few velocities fit many short periods.  The positions must show an orbit of less than 1000 days by themselves."""
    cfg = Config(n_period=8, n_cloud=200, e_grid=(0.0, 0.3, 0.6))
    for a0, shown in ((0.1, False), (1.5, True)):
        gaia, rv = short_orbit(3, 420.0, 0.2, a0, 2.0, 5, 0.05); mod = JointModel(gaia, None, rv); s = scan(mod, cfg)
        assert (s.without_rv["gain"] >= needed_gain(s.without_rv, cfg)) == shown and s.dchi2_orbit > needed_gain(s.best, cfg)
        assert (classify(s, cfg) != "no orbit") == shown
    assert s.P_lo < 420.0 < s.P_hi and s.without_rv == positions_first(mod, cfg)[1]


@pytest.mark.parametrize("period_d, a0, least, most", [(4000.0, 20.0, 1000.0, 1000.0), (420.0, 1.5, 200.0, 420.0), (420.0, 0.0, 1.0, 1.0)])
def test_the_search_with_velocities_starts_where_the_positions_put_the_orbit(period_d, a0, least, most):
    gaia, rv = short_orbit(5, period_d, 0.2, a0, 2.0, 6, 0.1); cfg, own = positions_first(JointModel(gaia, None, rv), Config(p_min_d=1.0))
    assert least <= cfg.p_min_d <= most and (a0 == 0.0 or abs(np.log(own["P_d"] / period_d)) < 0.7)
