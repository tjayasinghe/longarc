"""The search for the best orbits, the samples about them, and what is done to the data before a scan."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from longarc import Config, OrbitModel, Workdir, classify, scan, scan_with_clipping
from longarc.gaia_epoch import reduce_transits
from longarc.joint import JointModel
from longarc.orbit import campbell, kepler_E, mass_function, orbit_offsets, thiele_innes
from longarc.periodscan import clip_gaia, clip_ground, epoch_keys, leave_out, other_signal, scan_angle_test
from longarc.pipeline import gaia_error_factor, load_data, load_fitted, parallax_zero_point, prepare, run_target, summarize, vet_target
from longarc.search import COLUMNS, WIDEST, coordinates, explore, kernels, search, surface, with_limits
from synthetic import make_rv, make_star, write_field

ORBIT = dict(a0=4.0, omega=0.8, Omega=2.1, cosi=0.4)


def binary(period_d, e, tau=0.35, seed=0, velocities=False, **kw):
    """A star of ``make_star`` on an orbit of 4 mas: Gaia transits, survey epochs and, if asked for, twelve velocities."""
    gaia, ground = make_star(seed=seed, **kw); P = period_d / 365.25; th = np.radians(gaia.theta); c = thiele_innes(*(ORBIT[k] for k in ("a0", "omega", "Omega", "cosi")))
    x, y = orbit_offsets(gaia.t, P, e, tau, *c); gaia = gaia.assign(eta=gaia.eta + x * np.sin(th) + y * np.cos(th), transit_id=100 + np.arange(len(gaia)))
    x, y = orbit_offsets(ground.t, P, e, tau, *c); ground = ground.assign(x=ground.x + x, y=ground.y + y)
    rv = make_rv(np.linspace(2015.0, 2026.0, 12), P, e, tau, ORBIT["a0"], ORBIT["omega"], ORBIT["Omega"], ORBIT["cosi"], 2.0, sig=1.0) if velocities else None
    return gaia, ground, rv


def test_keplers_equation_for_many_eccentricities():
    M = np.random.default_rng(1).uniform(-20, 20, (400, 50)); e = np.concatenate([[0.0, 1e-9, 0.99, 0.999], np.random.default_rng(2).uniform(0, 0.99, 396)])[:, None]
    M[:, :3] = 0.0, np.pi, 1e-7; E = kepler_E(M, e); m = np.mod(M, 2 * np.pi)
    assert np.abs(E - e * np.sin(E) - m).max() < 1e-13 and (E >= 0).all() and (E <= 2 * np.pi).all()


@pytest.mark.parametrize("velocities", [False, True])
def test_many_orbits_at_once_agree_with_the_model(velocities):
    """Chi-squared, linear terms and their covariances at many orbits, against the model one orbit at a time; gradients against differences."""
    gaia, ground, rv = binary(1500.0, 0.4, velocities=velocities, n_ps1=15, n_ztf=30)
    mod = JointModel(gaia, ground.assign(off=3.0), rv) if velocities else OrbitModel(gaia, ground.assign(off=3.0)); sf = surface(mod)
    rng = np.random.default_rng(3); P, e, tau = 1500 / 365.25 * rng.uniform(0.9, 1.1, 12), rng.uniform(0.3, 0.5, 12), 0.35 + rng.uniform(-0.05, 0.05, 12)
    r, cov = sf.at(P, e, tau, spread=True)
    if not velocities:
        assert np.allclose(sf._information(sf._terms(P, e, tau)[2]) @ cov, np.eye(5), atol=1e-6)
    for k in range(12):
        chi2, x, c = mod.fit(P[k], e[k], tau[k], cov=True)
        assert r[k, 3] == pytest.approx(chi2, abs=2e-3)
        assert np.allclose(r[k, 4:], [x[j] for j in ("parallax", "A", "B", "F", "G")], atol=1e-3) and np.allclose(cov[k], c, rtol=1e-3, atol=1e-7)
    th = coordinates(P * 365.25, e, tau); chi2, g, _ = sf.normal(th); assert np.allclose(chi2, r[:, 3], atol=2e-3)
    for j in range(3):
        d = np.zeros(3); d[j] = 1e-4; num = (sf.normal(th + d)[0] - sf.normal(th - d)[0]) / 4e-4
        assert np.allclose(g[:, j], num, rtol=1e-2, atol=0.02 * np.abs(g).max())


@pytest.mark.parametrize("period_d, e", [(23.0, 0.1), (180.0, 0.7), (700.0, 0.93), (1800.0, 0.0), (2300.0, 0.6)])
def test_search_finds_orbits_of_any_period_and_shape(period_d, e):
    gaia, _, _ = binary(period_d, e, seed=4); mod = OrbitModel(gaia, None); m = search(mod); b = m.iloc[0]
    assert b.chi2 <= mod.chi2(period_d / 365.25, e, 0.35) < b.chi2 + 16.0                 # the true orbit is allowed, and does not fit better than the best
    assert abs(b.P_d - period_d) < 5 * b.P_err and (m.dchi2.diff().dropna() >= 0).all() and mod.null_chi2 > b.chi2 + 1000


def test_orbits_of_a_few_days_are_looked_for_in_near_stars_only():
    """From 1 d on where the parallax exceeds 2 mas and five times its error, from 10 d on otherwise, unless the settings say where to start."""
    def limits(gaia, **kw):
        return with_limits(Config(**kw), OrbitModel(gaia, None)).p_min_d

    near, _, _ = binary(1.31, 0.0, seed=4, parallax=3.0)
    assert limits(near) == 1.0 and limits(near, p_min_d=500.0) == 500.0
    assert limits(make_star(parallax=1.0)[0]) == limits(make_star(parallax=3.0, gaia_sig=6.0)[0]) == 10.0
    s, _, _ = scan_with_clipping(near, None, Config(n_period=20, n_cloud=400))
    assert s.searched == [1.0, 20000.0] and s.P_lo < 1.31 < s.P_hi and s.P_hi - s.P_lo < 0.01


def test_minima_too_narrow_for_rounding_can_be_sampled():
    """Velocities make the minima of a few days so narrow that rounding can spoil their curvature.  Such a fit once stopped with an error."""
    r = np.random.default_rng(0); A = r.normal(size=(50, 3, 3)); M = A @ A.transpose(0, 2, 1) * 10.0 ** r.uniform(0, 8, (50, 1, 1)); W = M + WIDEST
    L, Li, det = kernels(M); assert np.allclose(L @ L.transpose(0, 2, 1) @ W, 1.6 * np.eye(3), atol=1e-7) and np.allclose(L @ Li, np.eye(3))
    assert np.allclose(det, np.sqrt(np.linalg.det(W) / 1.6 ** 3))
    bad = np.array([[[1e16, 1e8, 0.0], [1e8, -3.0, 0.0], [0.0, 0.0, 5.0]], [[-1e13, 4e10, -9e10], [4e10, -8e7, 2e8], [-9e10, 2e8, -6e8]], np.full((3, 3), np.nan)])
    L, Li, det = kernels(bad); assert all(np.isfinite(k).all() for k in (L, Li, det))
    assert (np.einsum("cij,cij->ci", L, L) < 1.6 / np.diag(WIDEST) * 1.001).all()            # none is wider than the widest: draws stay near their centre
    gaia, _ = make_star(seed=21); rv = make_rv(np.linspace(2015.0, 2019.5, 12), 9.0, 0.3, 0.4, 0.0, 0.0, 0.0, 0.5, 2.0, sig=2.0)      # no companion
    s = scan(JointModel(gaia, None, rv), Config(p_min_d=1.0, n_period=20, n_cloud=400)); assert s.dchi2_orbit < 50.0 and s.posterior["n_eff"] > 0


def test_no_sample_of_a_nearly_circular_orbit_outweighs_the_others():
    """In the coordinates in which orbits are drawn the prior rises as 1 / e: one draw close to e = 0 used to hold a good part of the weight."""
    gaia, _, _ = binary(620.0, 0.0, seed=4); sf = surface(OrbitModel(gaia, None)); m = search(sf)[COLUMNS].to_numpy(float)
    s = [explore(sf, m, m, 10.0, 20000.0, seed=k) for k in range(8)]; assert min(x.n_eff for x in s) > 1200 and max(x.weight.max() for x in s) < 0.003


def test_a_scan_finds_an_orbit_shorter_than_its_row_of_periods():
    """Version 0.2.0 looked from 1000 days on and gave such a star a long orbit, with a mass function to match."""
    gaia, ground, _ = binary(320.0, 0.3, seed=5, n_ps1=10, n_ztf=20); cfg = Config(n_period=20, n_cloud=400)
    s = scan(OrbitModel(gaia, ground), cfg); true = (ORBIT["a0"] / 2.0) ** 3 / (320 / 365.25) ** 2
    assert s.P_lo < 320.0 < s.P_hi < 325.0 and s.fm_lo < true < s.fm_hi and not s.open
    assert s.curve.P_d.min() < 12 and s.curve.P_d.max() == pytest.approx(cfg.p_max_d) and s.curve.P_d.is_monotonic_increasing
    old = scan(OrbitModel(gaia, ground), replace(cfg, p_min_d=1000.0))
    assert old.P_lo >= 1000 and old.best["chi2"] > s.best["chi2"] + 1000


@pytest.mark.parametrize("true_e, dtau", [(0.35, 0.12), (0.0, 0.51)])
def test_percentiles_and_ranges_agree_with_a_grid(true_e, dtau):
    """The samples of a scan, against sums over a grid that is fine enough to need no search."""
    gaia, ground, _ = binary(2100.0, true_e, seed=6, n_ps1=15, n_ztf=40); mod = OrbitModel(gaia, ground); s = scan(mod, Config(n_period=20)); q = s.posterior; sf = surface(mod)
    lp = np.linspace(np.log(s.P_lo) - 0.06, np.log(s.P_hi) + 0.06, 46); t = np.linspace(-0.5, 0.5, 201)[:-1]
    lo, hi = max(q["e"][0] - 0.08, 0), q["e"][4] + 0.08; e = lo + (hi - lo) * (np.arange(41) + 0.5) / 41
    near = (np.abs((t - s.best["tau"] + 0.5) % 1.0 - 0.5) < dtau); L, E, T = (v.ravel() for v in np.meshgrid(lp, e, t[near], indexing="ij"))
    r = sf.at(np.exp(L) / 365.25, E, T); w = np.exp(-0.5 * (r[:, 3] - s.best["chi2"]) - L)      # uniform in frequency, eccentricity and phase
    assert r[:, 3].min() > s.best["chi2"] - 1e-4

    def levels(v):
        o = np.argsort(v); return np.interp(np.array(q["levels"]) / 100, (np.cumsum(w[o]) - w[o] / 2) / w.sum(), v[o])

    P, ecc = levels(r[:, 0]), levels(E); wide = (P[3] - P[1]) / 2, (ecc[3] - ecc[1]) / 2
    assert np.abs(np.array(q["P_d"]) - P).max() < 0.25 * wide[0] and np.abs(np.array(q["e"]) - ecc).max() < 0.25 * wide[1] and q["n_eff"] > 300
    ok = r[:, 3] < s.best["chi2"] + 9.0; assert s.P_lo < r[ok, 0].min() * 1.002 and s.P_hi > r[ok, 0].max() * 0.998
    fm = mass_function(campbell(*r[ok, 5:].T)[0], r[ok, 4], r[ok, 0] / 365.25); assert 0.7 * fm.min() < s.fm_lo < fm.min() and fm.max() < s.fm_hi < 1.4 * fm.max()


def test_the_chain_gives_the_percentiles_of_the_scan():
    pytest.importorskip("emcee")
    from longarc.mcmc import run_mcmc
    gaia, ground, _ = binary(2100.0, 0.35, seed=6, n_ps1=15, n_ztf=40); cfg = Config(n_period=20)
    q = scan(OrbitModel(gaia, ground), cfg).posterior; c = run_mcmc(gaia, ground, cfg, n_steps=900)
    for k in ("P_d", "e", "a0", "fm", "K"):
        assert np.abs(np.percentile(c[k], [16, 50, 84]) - q[k][1:4]).max() < 0.35 * (q[k][3] - q[k][1]) / 2, k
    assert len(c) == 3000 and {"pmra", "dra0", "incl", "tau"} <= set(c) and 0.2 < c.attrs["acceptance"] < 0.8


# -- Gaia's transits before the scan ---------------------------------------------------------------------

def test_gaia_transits_far_from_every_orbit_are_left_out():
    gaia, ground, _ = binary(1500.0, 0.4, seed=7, n_ps1=15, n_ztf=20); cfg = Config(n_period=15, n_cloud=200)
    assert clip_gaia(gaia, cfg) == []
    bad = gaia.copy(); bad.loc[[10, 40], "eta"] += [6.0, -5.0]
    assert sorted(clip_gaia(bad, cfg)) == ["gaia:110", "gaia:140"] and clip_gaia(bad, replace(cfg, gaia_clip_max=0)) == []
    s, dropped, kept = scan_with_clipping(bad, ground, cfg)
    assert {"gaia:110", "gaia:140"} <= set(dropped) and s.chi["gaia"][1] == len(gaia) - 2 and not s.inflation
    assert leave_out(bad, dropped).transit_id.tolist() == [k for k in gaia.transit_id if k not in (110, 140)] and len(epoch_keys(kept)) == len(kept)
    bad.loc[[20, 55], "eta"] += [6.0, -5.0]                                                # more than three: the orbit is what is wrong, or the errors
    assert clip_gaia(bad, cfg) == [] and clip_gaia(bad.head(20), cfg) == []


def test_a_night_the_orbit_bends_to_follow_is_left_out():
    """Two Pan-STARRS epochs of one night share an error of 45 mas: the best orbit follows them, and neither lies far from it."""
    gaia, ground, _ = binary(4400.0, 0.3, seed=0, n_ps1=24, n_ztf=40, gaia_sig=0.5); t = ground.t.to_numpy().copy(); k = np.arange(1, 24, 2)
    t[k] = t[k - 1] + 0.015 / 365.25; ground = ground.assign(t=t); cfg = Config(); old = replace(cfg, night_clip_max=0)     # exposures in pairs, as the survey took them
    assert clip_ground(gaia, ground, cfg) == []
    bad = ground.copy(); bad.loc[[0, 1], "x"] += 45.0
    assert clip_ground(gaia, bad, old) == [] and clip_ground(gaia, bad, cfg) == ["ps1:0", "ps1:1"]
    bad.loc[[10, 11], "y"] -= 60.0; bad.loc[30, "x"] += 80.0                               # and errors that show
    assert clip_ground(gaia, bad, old) == ["ps1:10", "ps1:11", "ztf:30"] and clip_ground(gaia, bad, cfg) == ["ps1:0", "ps1:1", "ps1:10", "ps1:11", "ztf:30"]
    bad = ground.copy(); bad.loc[[0, 1], "x"] += 45.0; bad.loc[[2, 3], "y"] += 45.0       # more nights than may go: only what shows is left out
    assert clip_ground(gaia, bad, replace(cfg, night_clip_max=1)) == clip_ground(gaia, bad, old) == ["ps1:2", "ps1:3"]
    assert clip_ground(gaia, bad, cfg) == ["ps1:0", "ps1:1", "ps1:2", "ps1:3"]


def test_a_busy_night_is_judged_by_what_its_exposures_share():
    """Sixty exposures of one night with 2.5 times the quoted scatter stay as long as their mean is right: they say where the star was."""
    gaia, true, _ = binary(4400.0, 0.3, seed=0, n_ps1=24, n_ztf=100, gaia_sig=0.5, ps1_sig=1e-9, ztf_sig=1e-9); n = len(true); cfg = Config(); old = replace(cfg, night_clip_max=0)
    ground = pd.concat([true, true.iloc[[60] * 60].assign(t=true.t[60] + 1e-5 * np.arange(1, 61))], ignore_index=True); busy = np.arange(n + 60) >= n
    sig = np.where(ground.survey == "ps1", 6.0, 12.0); x, y = np.random.default_rng(5).normal(0, sig * np.where(busy, 2.5, 1.0), (2, n + 60))
    ground = ground.assign(x=ground.x + x, y=ground.y + y, sig=sig, key=np.arange(n + 60).astype(str)); single = clip_ground(gaia, ground, old)
    assert len(single) < 15 and clip_ground(gaia, ground, cfg) == single                   # some of them lie far off and go one by one
    ground.loc[busy, "x"] += 25.0; left = set(clip_ground(gaia, ground, cfg))
    assert set(ground.survey[busy] + ":" + ground.key[busy]) <= left and len(left) < 80 and len(clip_ground(gaia, ground, old)) < 40


@pytest.fixture
def star(tmp_path):
    """A downloaded field with a zero point for its star, and a coarse scan: ``(work folder, target, settings)``."""
    wd = Workdir(tmp_path); target, cone = write_field(wd, "t")
    cone.assign(tentative_parallax_bias=np.where(cone.source_id == target["source_id"], -0.04, -0.03)).to_csv(wd.path("t", "gaia_cone.csv"), index=False)
    return wd, target, Config(n_period=12, n_tau=6, n_cloud=30, e_grid=(0.0, 0.4), n_profile_iter=16)


def test_the_zero_point_is_taken_off_the_parallax_and_nothing_else(star):
    wd, target, cfg = star; prepare("t", target, wd, cfg)
    raw, new = (load_data("t", target, wd, c) for c in (replace(cfg, parallax_bias=None), cfg)); a, b = OrbitModel(*raw), OrbitModel(*new)
    assert b.xf0[4] == pytest.approx(a.xf0[4] + 0.04) and np.allclose(np.delete(b.xf0, 4), np.delete(a.xf0, 4)) and b.null_chi2 == pytest.approx(a.null_chi2)
    gt = pd.read_csv(wd.path("t", "gaia_transits.csv"))
    assert parallax_zero_point(gt, cfg) == dict(mas=-0.04, source="archive") and set(new[0].parallax_bias) == {-0.04}
    assert parallax_zero_point(gt, replace(cfg, parallax_bias=None)) == dict(mas=0.0, source="none")
    # downloads of earlier versions have no zero point: the usual one is assumed
    assert parallax_zero_point(gt.drop(columns="parallax_bias"), cfg) == parallax_zero_point(gt.assign(parallax_bias=np.nan), cfg) == dict(mas=-0.058, source="assumed")
    pd.read_csv(wd.path("t", "gaia_cone.csv")).drop(columns="tentative_parallax_bias").to_csv(wd.path("t", "gaia_cone.csv"), index=False)
    prepare("t", target, wd, cfg, force=True); assert "parallax_bias" not in pd.read_csv(wd.path("t", "gaia_transits.csv"))


def test_gaias_errors_grow_more_for_bright_stars(star):
    wd, target, cfg = star; prepare("t", target, wd, cfg); f = wd.path("t", "gaia_transits.csv"); gt = pd.read_csv(f)
    for g, factor in ((8.5, 1.17), (13.0, 1.09), (16.0, 1.05)):
        gt.assign(g_mag=g).to_csv(f, index=False); assert gaia_error_factor(gt.assign(g_mag=g)) == factor
        assert np.allclose(load_data("t", target, wd, cfg)[0].sig, factor * gt.sig) and np.allclose(load_data("t", target, wd, replace(cfg, gaia_error_inflation=1.2))[0].sig, 1.2 * gt.sig)
    assert gaia_error_factor(gt.drop(columns="g_mag")) == 1.05


def test_a_result_tells_what_was_done_to_gaias_transits(star):
    wd, target, cfg = star; ep = pd.read_csv(wd.path("t", "epoch.csv")); gt = reduce_transits(ep); k = int(gt.transit_id.iloc[30])
    row = ep.transit_id == k; ep.loc[row, "centroid_pos_al"] = "(" + ", ".join(["0.0"] + [repr(float(gt.eta.iloc[30]) + 8.0)] * 4) + ")"; ep.to_csv(wd.path("t", "epoch.csv"), index=False)
    r = run_target("t", target, wd, cfg); j = r["joint"]; assert not r["errors"]
    assert j["dropped_gaia"] == 1 and "gaia:%d" % k in j["dropped_keys"] and j["dropped"] == len(j["dropped_keys"]) - 1 and r["parallax_bias"] == dict(mas=-0.04, source="archive")
    assert r["gaia"]["chi"]["gaia"][1] == j["chi"]["gaia"][1] == len(gt) - 1 and r["gaia_error_factor"] == gaia_error_factor(gt)
    gaia, ground = load_fitted("t", target, wd, json.loads(wd.path("t", "result.json").read_text())); b = j["best"]
    assert k not in set(gaia.transit_id) and OrbitModel(gaia, ground).chi2(b["P_d"] / 365.25, b["e"], b["tau"]) == pytest.approx(b["chi2"], abs=1e-6)
    t = summarize({"t": target}, wd).iloc[0]
    assert t.clipped_gaia == 1 and t.parallax_bias == -0.04 and t.parallax_bias_source == "archive" and t.P_16_d <= t.P_50_d <= t.P_84_d and np.isfinite(t.scan_angle_dbic)
    assert "1 Gaia transits left out as outliers" in vet_target("t", target, wd)["flags"]


def test_a_signal_tied_to_the_scan_angle_is_told_from_an_orbit():
    gaia, _ = make_star(seed=8); th = np.radians(gaia.theta)
    tied = gaia.assign(eta=gaia.eta + 0.8 * np.cos(3 * th) - 0.5 * np.sin(3 * th)); orbit, _, _ = binary(1500.0, 0.4, seed=8)
    for table, low, high in ((tied, -np.inf, 0.0), (orbit, 1000.0, np.inf)):
        b = search(OrbitModel(table, None)).iloc[0]; assert low < scan_angle_test(table, b.chi2, b.P_d) < high


def test_transits_that_follow_something_else_are_no_orbit():
    """A signal tied to the scan angle passes for a short orbit of a huge mass, and an orbit may leave more scatter than errors can explain."""
    gaia, _ = make_star(seed=8); th = np.radians(gaia.theta); cfg = Config(n_period=12, n_cloud=200); old = replace(cfg, orbit_scatter_max=None, scan_angle_min=None)
    s = scan_with_clipping(gaia.assign(eta=gaia.eta + 0.8 * np.cos(3 * th) - 0.5 * np.sin(3 * th) + 0.6 * np.cos(5 * th + 1.0)), None, cfg)[0]
    assert classify(s, old) == "candidate" and s.fm_lo > 100 and s.best["P_d"] < 1000 and s.scan_angle_dbic < 0 and classify(s, cfg) == "no orbit"
    assert "scatter about the best one by 4.1 times their errors" in other_signal(s, cfg) and "scan angle" in other_signal(s, replace(cfg, orbit_scatter_max=None))
    for period, kind in ((60.0, "candidate"), (1500.0, "ordinary")):                       # an orbit of 4 mas in 60 days takes a heavy companion
        orbit, _, _ = binary(period, 0.3, seed=8); s = scan_with_clipping(orbit, None, cfg)[0]
        assert classify(s, cfg) == classify(s, old) == kind and other_signal(s, cfg) is None and 0.7 < s.gaia_scatter < 1.4
    for f, kind in ((2.0, "ordinary"), (6.0, "no orbit")):                                 # errors are raised, but not without limit
        noisy = orbit.assign(eta=orbit.eta + np.random.default_rng(8).normal(0, f * orbit.sig)); s = scan_with_clipping(noisy, None, cfg)[0]
        assert classify(s, old) == "ordinary" and classify(s, cfg) == classify(s.summary(), cfg) == kind and s.inflation["gaia"] > 2 and abs(s.gaia_scatter / np.hypot(f, 1) - 1) < 0.25
    d = s.summary(); del d["gaia_scatter"], d["scan_angle_dbic"]; assert classify(d, cfg) == "ordinary"      # a result from before is not judged


def test_the_result_says_why_there_is_no_orbit(star):
    wd, target, cfg = star; r = run_target("t", target, wd, replace(cfg, orbit_scatter_max=0.5)); t = summarize({"t": target}, wd).iloc[0]
    assert r["class_scan"] == r["class_gaia"] == r["class_final"] == t.class_final == "no orbit" and t.status == "ok" and "no orbit explains Gaia's transits" in t.errors
    assert 0.5 < r["joint"]["gaia_scatter"] == r["gaia"]["gaia_scatter"] == t.gaia_scatter < 1.5 and run_target("t", target, wd, cfg)["errors"]      # finished: kept as it is
    r = run_target("t", target, wd, cfg, refit=True); assert r["class_scan"] == "no orbit" and not r["errors"]       # a single star: nothing to explain
