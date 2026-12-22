import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from longarc import Config, Workdir, classify, scan_with_clipping
from longarc.inject import inject_orbit
from longarc.pipeline import _summary, load_data, summarize, vet_target
from synthetic import make_star, write_field

FAST = replace(Config(), n_period=40, n_tau=20, n_cloud=150)


def test_empty_urat1_cone():
    from longarc.frames import tie_urat1

    empty = pd.DataFrame(columns=["ra", "dec", "epoch"])
    epochs, controls = tie_urat1(empty, None, None, None, None)
    assert epochs.empty and controls.empty


def test_mean_catalogue_respects_configured_target_radius():
    from longarc.frames import tie_urat1

    # Even a well populated field can lack a counterpart within 1.2 arcsec.
    rng = np.random.default_rng(29)
    xy = rng.uniform(10., 100., (40, 2))
    refs = pd.DataFrame(dict(ra=150. + xy[:, 0] / 3600., dec=xy[:, 1] / 3600.,
                             pmra=0., pmdec=0., control=False, phot_g_mean_mag=14.,
                             dist=np.linalg.norm(xy, axis=1)))
    noisy = np.vstack([[2., 0.], xy + rng.normal(0, .01, xy.shape)])
    cat = pd.DataFrame(dict(ra=150. + noisy[:, 0] / 3600., dec=noisy[:, 1] / 3600., epoch=2014.))
    target = dict(ra=150., dec=0.)
    epochs, controls = tie_urat1(cat, target, refs, refs.iloc[0], np.zeros(5), FAST)
    assert epochs.empty and controls.empty
    relaxed = replace(FAST, match_target_mas=2500.)
    epochs, _ = tie_urat1(cat, target, refs, refs.iloc[0], np.zeros(5), relaxed)
    assert len(epochs) == 1


def test_a_bad_exposure_counts_less(tmp_path):
    """The errors of an exposure that shifts stars as bright as the target grow, also in a preparation made before its table said so."""
    from longarc.frames import load_refs
    from longarc.pipeline import prepare
    wd = Workdir(tmp_path); target, cone = write_field(wd, "f", seed=2); refs, _ = load_refs(cone, target)
    f = wd.path("f", "ps1_det.csv"); d = pd.read_csv(f); star = np.tile(cone.source_id, d.imageID.nunique())
    d.loc[(d.imageID == 4) & np.isin(star, refs.source_id[refs.control]), "dec"] += 40.0 / 3.6e6; d.to_csv(f, index=False)
    p = prepare("f", target, wd); sig = lambda **kw: load_data("f", target, wd, Config(**kw), scale=p["scale"], floor=p["floor"])[1].query("survey == 'ps1'").set_index("key").sig
    now, before = sig(season_floor=False), sig(season_floor=False, exposure_inflate_p=None)
    assert 2.0 < (now / before)["4"] < 6.0 and np.isclose(now / before, 1.0).sum() >= 10
    t = wd.path("f", "ground_ps1.csv"); pd.read_csv(t).drop(columns=["ctrl_rms", "ctrl_p"]).to_csv(t, index=False)
    assert np.allclose(sig(season_floor=False), now)
    wd.path("f", "ctrl_ps1.csv").unlink(); assert np.allclose(sig(season_floor=False), before)      # a table put together elsewhere


def test_refit_keeps_prepared_survey(tmp_path):
    from longarc.pipeline import PREP_VERSION, run_target

    wd = Workdir(tmp_path)
    gaia, ground = make_star(seed=22)
    gaia.assign(ra0=150., dec0=20.).to_csv(wd.path("t", "gaia_transits.csv"), index=False)
    ground.assign(survey="external").to_csv(wd.path("t", "ground_external.csv"), index=False)
    prep = dict(prep_version=PREP_VERSION, epochs={"external": len(ground)})
    wd.path("t", "prep.json").write_text(json.dumps(prep))
    wd.path("t", "result.json").write_text('{"cached": true}')
    target = dict(source_id=1, ra=150., dec=20.)
    cfg = replace(FAST, surveys=("external",))
    assert run_target("t", target, wd, cfg)["cached"]
    result = run_target("t", target, wd, cfg, refit=True)
    assert not result["errors"] and result["prep"] == prep
    assert result["joint"]["ground"]["external"] > 0


def test_vetting_repeats_the_scan_without_each_survey_and_flags_a_close_neighbour(tmp_path):
    wd = Workdir(tmp_path); target = dict(source_id=1, ra=150.0, dec=20.0, parallax=2.0)
    gaia, ground = make_star(seed=21)
    gaia, ground, truth = inject_orbit(gaia, ground, m2=10.0, period_yr=12.0, parallax_mas=2.0, seed=4)
    gaia.assign(ra0=150.0, dec0=20.0).to_csv(wd.path("t", "gaia_transits.csv"), index=False)
    for sv in ("ps1", "ztf"):
        ground[ground.survey == sv].to_csv(wd.path("t", "ground_%s.csv" % sv), index=False)
    pd.DataFrame(dict(source_id=[1, 2], ra=[150.0, 150.0 + 2.0 / 3600], dec=[20.0, 20.0], phot_g_mean_mag=[15.0, 16.0])).to_csv(
        wd.path("t", "gaia_cone.csv"), index=False)
    g, q = load_data("t", target, wd, FAST)
    assert len(g) == len(gaia) and len(q) == len(ground) and {"pa", "pd"} <= set(q.columns)
    s, dropped, kept = scan_with_clipping(g, q, FAST)
    result = dict(name="t", source_id=1, errors=[], prep=dict(scale={}, epochs=dict(ps1=40, ztf=200), gaia_transits=len(g), refs=100),
                  joint=_summary(s, kept, dropped), class_scan=classify(s, FAST))
    wd.path("t", "result.json").write_text(json.dumps(result))
    v = vet_target("t", target, wd, FAST)
    assert v["class_scan"] == "candidate" and v["no_ztf_class"] == "candidate" and v["no_ps1_class"] in ("candidate", "possible")
    assert v["no_ps1_fm_lo"] <= truth["fm"] <= v["no_ps1_fm_hi"]
    assert v["n_within_6arcsec"] == 1 and "neighbour within" in v["flags"]
    table = summarize({"t": target, "u": dict(source_id=2, ra=1.0, dec=1.0)}, wd)
    assert list(table.status) == ["ok", "missing"] and table.fm_lo[0] <= truth["fm"] <= table.fm_hi[0]
    # the neighbour of Gaia BH27: equally bright, 5.4 arcsec away (8 mas pull on Pan-STARRS1 catalogue positions)
    pd.DataFrame(dict(source_id=[1, 2], ra=[150.0, 150.0 + 5.4 / 3600 / np.cos(np.radians(20.0))], dec=[20.0, 20.0], phot_g_mean_mag=[15.0, 14.9])).to_csv(
        wd.path("t", "gaia_cone.csv"), index=False)
    v = vet_target("t", target, wd, FAST)
    assert "star of similar brightness within 6 arcsec" in v["flags"] and "neighbour within" not in v["flags"]


def test_velocity_verdict_and_hot_star_exclusion(tmp_path):
    """The one-word verdict follows the whole-fit gain; RVS velocities of hot stars and clipped templates are refused."""
    import json
    from longarc import Config
    from longarc.pipeline import rv_template_problem, rv_verdict
    from longarc.workdir import Workdir

    def result(gain, cls_a="possible", cls_v="possible", a=(0.5, 20.0), v=(0.5, 20.0)):
        return dict(rv_checks=dict(gain=gain), class_scan=cls_a, class_rv=cls_v, joint=dict(fm_lo=a[0], fm_hi=a[1]), rv=dict(fm_lo=v[0], fm_hi=v[1]))

    assert rv_verdict(result(12.0)) == "confirms" and rv_verdict(result(-15.0)) == "contradicts"
    assert rv_verdict(result(1.0)) == "no decision"
    assert rv_verdict(result(1.0, v=(0.5, 5.0))) == "narrows" and rv_verdict(result(1.0, v=(2.0, 20.0))) == "narrows"
    assert rv_verdict(result(1.0, cls_v="ordinary")) == "narrows"
    assert rv_verdict(dict(joint=dict(fm_lo=1, fm_hi=2))) == "no test" and rv_verdict(result(None)) == "no test"

    wd = Workdir(tmp_path)
    assert rv_template_problem("x", wd) == ""                                   # nothing fetched: nothing to refuse
    wd.path("x", "rv.json").write_text(json.dumps(dict(gaia_rvs=dict(template=dict(requested=dict(teff=5600.0))))))
    assert rv_template_problem("x", wd) == ""
    wd.path("x", "rv.json").write_text(json.dumps(dict(gaia_rvs=dict(template=dict(requested=dict(teff=8000.0))))))
    assert "too hot" in rv_template_problem("x", wd) and rv_template_problem("x", wd, Config(rv_teff_max=None)) == ""
    wd.path("x", "rv.json").write_text(json.dumps(dict(gaia_rvs=dict(template=dict(requested=dict(teff=6500.0), clipped=True)))))
    assert "clipped" in rv_template_problem("x", wd)
    wd.path("x", "rv.json").write_text("not json")
    assert rv_template_problem("x", wd) == ""


def test_a_stored_velocity_fit_is_reloaded_as_it_was_fitted():
    """Figures and posterior samples must use the velocities as the scan left them: outliers out, errors raised."""
    from longarc.pipeline import rv_as_fitted
    rv = pd.DataFrame(dict(t=[2015.0, 2016.0, 2017.0, 2018.0], v=[1.0, 250.0, 2.0, 3.0], sig=[2.0, 2.0, 4.0, 2.0],
                           inst="gaia_rvs", zp_sig=1.0, key=["gaia:10", "gaia:11", "gaia:12", "gaia:13"]))
    out = rv_as_fitted(rv, dict(rv=dict(best={}), rv_dropped=["gaia:11"], rv_inflation=1.5))
    assert list(out.key) == ["gaia:10", "gaia:12", "gaia:13"] and np.allclose(out.sig, [3.0, 6.0, 3.0])
    assert list(rv.sig) == [2.0, 2.0, 4.0, 2.0] and len(rv) == 4                       # the input is left alone
    assert rv_as_fitted(rv, dict(rv=dict(best={}), rv_dropped=[], rv_inflation=1.0)) is rv
    assert rv_as_fitted(rv, dict(rv_dropped=["gaia:11"], rv_inflation=1.5)) is rv      # no stored velocity fit: nothing to follow
    assert rv_as_fitted(None, dict(rv=dict(best={}))) is None
    assert np.allclose(rv_as_fitted(rv, dict(rv=dict(best={}), rv_dropped=[], rv_jitter=3.0, rv_inflation=1.0)).sig, np.hypot([2.0, 2.0, 4.0, 2.0], 3.0))


def test_vetting_scans_gaia_with_velocities_on_the_errors_of_the_stored_fit(tmp_path, monkeypatch):
    """The check of Gaia with the velocities alone uses Gaia's errors as the stored fit raised them."""
    from longarc import pipeline
    from longarc.pipeline import run_target, vet_target
    from synthetic import make_rv

    wd = Workdir(tmp_path); target = dict(source_id=1, ra=150.0, dec=20.0, parallax=2.0)
    gaia, ground = make_star(seed=21)
    gaia.assign(ra0=150.0, dec0=20.0).to_csv(wd.path("t", "gaia_transits.csv"), index=False)
    for sv in ("ps1", "ztf"):
        ground[ground.survey == sv].to_csv(wd.path("t", "ground_%s.csv" % sv), index=False)
    wd.path("t", "prep.json").write_text(json.dumps(dict(prep_version=pipeline.PREP_VERSION, epochs=dict(ps1=40, ztf=200))))
    pd.DataFrame(dict(source_id=[1], ra=[150.0], dec=[20.0], phot_g_mean_mag=[15.0])).to_csv(wd.path("t", "gaia_cone.csv"), index=False)
    v = make_rv(np.linspace(2015.0, 2019.5, 12), 9.0, 0.3, 0.4, 0.0, 0.0, 0.0, 0.5, 2.0, sig=2.0)
    v.rename(columns=dict(v="rv")).to_csv(wd.path("t", "rv.csv"), index=False)
    r = run_target("t", target, wd, FAST)
    assert not r["errors"] and r["rv"]
    r["joint"]["inflation"] = dict(gaia=1.7); wd.path("t", "result.json").write_text(json.dumps(r))
    seen = []
    real = pipeline.scan_rv

    def spy(gaia, ground, rv, cfg, **kw):
        if ground is None:
            seen.append(float(gaia.sig.median()))
        return real(gaia, ground, rv, cfg, **kw)

    monkeypatch.setattr(pipeline, "scan_rv", spy)
    out = vet_target("t", target, wd, FAST)
    assert "gaia_rv_error" not in out and len(seen) == 1
    assert seen[0] == pytest.approx(1.7 * r["gaia_error_factor"] * float(gaia.sig.median()))
