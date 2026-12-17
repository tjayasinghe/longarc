"""Joint astrometry and radial-velocity fits on synthetic stars."""
import numpy as np
import pytest
from scipy.optimize import least_squares

from longarc.config import Config
from longarc.joint import IP, KAPPA, JointModel, line_of_sight, prepare_rv, rv_basis, rv_curve, semi_amplitude
from longarc.orbit import OrbitModel, kepler_E, orbit_offsets, thiele_innes
from longarc.periodscan import classify, scan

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
