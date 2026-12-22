"""The picture of an orbit on the sky: the points it shows, the other orbits, and stars of every kind drawn without a fault."""
import numpy as np
import pandas as pd
import pytest

from longarc import OrbitModel, skyplot, thiele_innes
from longarc.frames import par_factors
from longarc.orbit import orbit_offsets
from longarc.search import COLUMNS, search
from longarc.skyplot import SkyOrbit, draw_sky, group_transits, other_orbits, sky_orbit
from synthetic import make_star

RA, DEC, TAU = 150.0, 20.0, 0.13


def binary(period_yr, e, a0=8.0, cosi=0.6, seed=3, **kw):
    """A synthetic star on an orbit: Gaia's transits, the survey positions, and the Thiele-Innes constants."""
    gaia, ground = make_star(seed=seed, ra=RA, dec=DEC, **kw); abfg = thiele_innes(a0, 1.0, 2.0, cosi); th = np.radians(gaia.theta)
    x, y = orbit_offsets(gaia.t, period_yr, e, TAU, *abfg); gaia["eta"] += x * np.sin(th) + y * np.cos(th)
    x, y = orbit_offsets(ground.t, period_yr, e, TAU, *abfg); ground["x"] += x; ground["y"] += y
    return gaia, ground, abfg


def picture(gaia, ground, period_yr, e, others=None):
    return sky_orbit(gaia, ground, period_yr, e, TAU, OrbitModel(gaia, ground).fit(period_yr, e, TAU)[1], RA, DEC, others)


def test_groups_of_transits_fix_both_coordinates():
    rng = np.random.default_rng(1); t = np.sort(rng.uniform(2014.6, 2019.9, 60)); theta = np.where(np.arange(60) % 3 == 0, 95.0, 5.0) + rng.normal(0, 3, 60); sig = np.full(60, 0.1)
    order = rng.permutation(60); label = np.empty(60, int); label[order] = group_transits(t[order], theta[order], sig[order], (t[order] - 2014.0) / 12, 0.15)
    assert label[0] == 0 and set(np.diff(label)) == {0, 1} and label[-1] >= 14             # in the order of time, none left out, and many of them
    s, c = np.sin(np.radians(theta)), np.cos(np.radians(theta))
    for k in range(label[-1] + 1):
        m = label == k; H = np.array([[s[m] @ s[m], s[m] @ c[m]], [s[m] @ c[m], c[m] @ c[m]]]) / 0.1 ** 2
        assert np.sqrt(np.linalg.eigvalsh(np.linalg.inv(H))[-1]) < 0.15 and np.ptp(t[m]) / 12 < 0.125
    same = group_transits(np.repeat(t[:20], 2), np.tile([0.0, 90.0], 20), np.full(40, 0.1), np.repeat(t[:20], 2) / 12, 0.11)
    assert (same[::2] == same[1::2]).all()                                               # transits at one time stay together


@pytest.mark.parametrize("period_yr, e", [(9.0, 0.4), (1.3, 0.3)])
def test_the_points_scatter_about_the_orbit_by_their_errors(period_yr, e):
    gaia, ground, _ = binary(period_yr, e); sky = picture(gaia, ground, period_yr, e); p = sky.points
    assert sky.repeated == (period_yr < 2) and p.n[p.survey == "gaia"].sum() == len(gaia) and p.n[p.survey != "gaia"].sum() == len(ground)
    chi2 = OrbitModel(gaia, ground).chi2(period_yr, e, TAU); q = sky.exposures; x, y = sky.at(q.t)      # what is drawn is what was fitted
    assert np.sum((sky.transits.res / sky.transits.sig) ** 2) + np.sum(((q.x - x) ** 2 + (q.y - y) ** 2) / ground.sig ** 2) == pytest.approx(chi2, abs=1e-6)
    x, y = sky.at(p.t); d = np.column_stack([p.x - x, p.y - y])
    pull = np.array([v @ np.linalg.solve([[r.cxx, r.cxy], [r.cxy, r.cyy]], v) for v, r in zip(d, p.itertuples())])
    assert 0.5 < pull.mean() / 2 < 1.5 and pull.max() < 16
    if period_yr > 3:                                                                    # a season's mean is labelled with its year
        assert set(p.label[p.survey == "gaia"]) == {""} and all(k.split(".")[0] == "%d" % t for k, t in zip(p.label[p.survey != "gaia"], p.t[p.survey != "gaia"]))
        assert not p[p.survey != "gaia"].duplicated(["survey", "label"]).any()
    else:                                                                                # by phase, without a year
        assert set(p.label) == {""} and p.survey.value_counts()["ztf"] == skyplot.PHASE_BINS


def test_the_path_is_that_of_the_star():
    gaia, ground, abfg = binary(9.0, 0.4, gaia_sig=1e-3, ps1_sig=1e-2, ztf_sig=1e-2); sky = picture(gaia, ground, 9.0, 0.4); t = np.linspace(2010, 2026, 50)
    pa, pd_ = par_factors(RA, DEC, t); x, y = orbit_offsets(t, 9.0, 0.4, TAU, *abfg); u, v = sky.at(t); a, b = sky.carried(t)
    assert u + a == pytest.approx(5.0 * (t - 2017.5) + 2.0 * pa + x, abs=0.02) and v + b == pytest.approx(-3.0 * (t - 2017.5) + 2.0 * pd_ + y, abs=0.02)
    assert abs(sky.periastron - gaia.t.mean()) < 4.5 and (sky.periastron - 2017.5) / 9.0 % 1.0 == pytest.approx(TAU)
    r = np.hypot(*sky.at(sky.periastron + np.array([0.0, 4.5]))); assert r[0] / r[1] == pytest.approx(0.6 / 1.4)      # the two ends of the long axis


def test_other_orbits_are_those_the_data_allow():
    gaia, ground, _ = binary(9.0, 0.4); m = OrbitModel(gaia, ground); limits = (400.0, 20000.0); table = search(m, *limits)
    o = other_orbits(m, n=300, start=table, limits=limits); assert o.equals(other_orbits(m, n=300, start=table, limits=limits))
    assert set(COLUMNS) - {"chi2"} <= set(o) and {"dra0", "ddec0", "pmra", "pmdec"} <= set(o) and len(o) == 300 and o.P_d.nunique() > 100
    lo, mid, hi = np.percentile(o.P_d / 365.25, [2, 50, 98]); assert lo < 9.0 < hi and hi - lo < 2.0 and abs(o.e.mean() - 0.4) < 0.1
    best = table.chi2.min(); rise = np.array([m.chi2(r.P_d / 365.25, r.e, r.tau) for r in o.itertuples()]) - best
    assert rise.min() > -1e-3 and np.median(rise) == pytest.approx(2.4, abs=1.0)          # as chi-squared of three free elements


KINDS = {"long": dict(period_yr=40.0, e=0.7, a0=40.0), "short": dict(period_yr=0.5, e=0.4, a0=1.0), "circular": dict(period_yr=4.0, e=0.0),
         "edge on": dict(period_yr=9.0, e=0.95, cosi=0.0), "fast": dict(period_yr=8.0, e=0.4, pm=(400.0, 30.0), parallax=25.0),
         "faint": dict(period_yr=7.0, e=0.5, a0=0.3, gaia_sig=0.4, parallax=-0.1)}


@pytest.mark.parametrize("kind", [*KINDS, "gaia alone", "surveys alone"])
def test_every_kind_of_star_is_drawn(tmp_path, kind):
    matplotlib = pytest.importorskip("matplotlib"); before = dict(matplotlib.rcParams)
    k = KINDS.get(kind, dict(period_yr=9.0, e=0.4)); gaia, ground, _ = binary(**k); gaia, ground = None if kind == "surveys alone" else gaia, None if kind == "gaia alone" else ground
    P, e = k["period_yr"], k["e"]; m = OrbitModel(gaia, ground); few = [dict(P_d=P * f * 365.25, e=e, tau=TAU, **m.fit(P * f, e, TAU)[1]) for f in (0.98, 1.02)]
    s = draw_sky(picture(gaia, ground, P, e, pd.DataFrame(few)), tmp_path / "sky.png", title=kind, dpi=60)
    assert (tmp_path / "sky.png").stat().st_size > 20000 and dict(matplotlib.rcParams) == before
    n = 0 if ground is None else len(picture(gaia, ground, P, e).points.query("survey != 'gaia'"))
    assert len(s["shown"]) + len(s["left_out"]) == n and (kind != "long" or len(s["shown"]) == n)
    assert "gaia" not in {*s["shown"].survey, *s["left_out"].survey}


def test_a_fit_made_elsewhere_is_drawn(tmp_path):
    pytest.importorskip("matplotlib"); terms = dict(zip("ABFG", thiele_innes(8.0, 1.0, 2.0, 0.6)), parallax=2.0, pmra=5.0, pmdec=-3.0, dra0=0.0, ddec0=0.0)
    p = pd.DataFrame([dict(survey="my survey", label="2012", t=2012.4, n=3, x=2.0, y=1.0, cxx=0.5, cyy=0.5, cxy=0.1), dict(survey="ztf", label="2020", t=2020.4, n=9, x=900.0, y=1.0, cxx=0.5, cyy=0.5, cxy=0.0),
                      dict(survey="gaia", label="", t=2017.0, n=12, x=3.0, y=2.0, cxx=0.01, cyy=0.02, cxy=0.0)])
    s = draw_sky(SkyOrbit(9.0, 0.4, TAU, terms, RA, DEC, p), tmp_path / "sky.png", dpi=60)
    assert list(s["shown"].survey) == ["my survey"] and list(s["left_out"].label) == ["2020"]      # a survey longarc does not know; a point far away
