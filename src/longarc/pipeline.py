"""Per-target steps and the loops that run them: prepare, scan, inject, summarise.

Every step writes its output next to its input in the work folder and returns at once if that output is
already there, so a run that stops can be started again and several machines can share one target list.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import frames
from .archives import download_extras, download_target, get_epoch, set_irsa_connections
from .config import Config
from .gaia_epoch import reduce_transits, single_star
from .inject import inject_orbit
from .masses import m2_from_fm
from .orbit import OrbitModel, orbit_offsets, T_REF
from .periodscan import classify, scan, scan_with_clipping
from .workdir import Workdir, shard

SURVEYS = {"ps1": (frames.tie_ps1, "ps1_det.csv"), "sdss": (frames.tie_sdss, "sdss_cone.csv"), "ztf": (frames.tie_ztf, "ztf_psf.csv.gz"),
           "ptf": (frames.tie_ptf, "ptf_src.csv.gz"), "tmass": (frames.tie_tmass, "tmass.csv"), "urat1": (frames.tie_urat1, "urat1.csv"),
           "ucac4": (frames.tie_ucac4, "ucac4.csv"), "nsc": (frames.tie_nsc, "nsc_meas.csv.gz")}


def survey_names(cfg: Config):
    return tuple(cfg.surveys) + tuple(k for k in cfg.extra_surveys if k not in cfg.surveys)
FIELD_FILES = ("gaia_cone.csv", "sdss_cone.csv", "ps1_det.csv", "ztf_psf.csv.gz")


def prepare(name, target, wd: Workdir, cfg: Config = Config(), force=False) -> dict:
    """Reduce the Gaia transits and tie every survey exposure to the Gaia frame.

    Writes ``gaia_transits.csv``, ``ground_<survey>.csv``, ``ctrl_<survey>.csv`` and ``prep.json``.  The error
    scale of a survey is the robust scatter of its control-star residuals in units of their quoted errors.
    """
    pf = wd.path(name, "prep.json")
    if pf.exists() and not force:
        return json.loads(pf.read_text())
    res = dict(name=name, errors=[]); t0 = time.time()
    epoch = pd.read_csv(wd.path(name, "epoch.csv"))
    gt = reduce_transits(epoch); gt.to_csv(wd.path(name, "gaia_transits.csv"), index=False)
    res.update(gaia_transits_file=int(len(epoch)), gaia_transits=int(len(gt)),
               gaia_span_yr=float(gt.t.max() - gt.t.min()), gaia_sig_med=float(gt.sig.median()))
    refs, tgt = frames.load_refs(pd.read_csv(wd.path(name, "gaia_cone.csv")), target, cfg)
    x5 = single_star(gt)
    res.update(refs=int((~refs.control).sum()), controls=int(refs.control.sum()), g=float(tgt.phot_g_mean_mag),
               epochs={}, sigma={}, zscatter={})
    scale = {}
    for sv in survey_names(cfg):
        tie, need = SURVEYS[sv]
        try:
            if not wd.has(name, need):
                continue
            e, c = tie(pd.read_csv(wd.path(name, need)), target, refs, tgt, x5, cfg)
            e.to_csv(wd.path(name, "ground_%s.csv" % sv), index=False); c.to_csv(wd.path(name, "ctrl_%s.csv" % sv), index=False)
            res["epochs"][sv] = int(len(e))
            if len(e):
                res["sigma"][sv] = float(e.sig.median()); res["span_" + sv] = [float(e.t.min()), float(e.t.max())]
            cc = c[np.isfinite(c.sig)] if len(c) else c
            if len(cc) >= cfg.scale_min_controls:
                z = float(frames.rob(np.concatenate([cc.rx / cc.sig, cc.ry / cc.sig])))
                res["zscatter"][sv] = z; scale[sv] = float(np.clip(z, cfg.scale_min, cfg.scale_max))
        except Exception as ex:
            res["errors"].append("%s tie: %s %s" % (sv, type(ex).__name__, str(ex)[:80]))
    res["scale"] = scale; res["t_prep"] = round(time.time() - t0, 1)
    pf.write_text(json.dumps(res))
    return res


def load_data(name, target, wd: Workdir, cfg: Config = Config(), use=None, scale=None, drop=None):
    """The Gaia and ground tables of one prepared target, on a common origin, with weights applied.

    Returns ``(gaia, ground)``; either is None when not requested or empty.  ``drop`` lists epochs to leave out
    as ``survey:key``.
    """
    use = ("gaia",) + survey_names(cfg) if use is None else use
    gt = pd.read_csv(wd.path(name, "gaia_transits.csv")); ra0, dec0 = gt.ra0.iloc[0], gt.dec0.iloc[0]
    gaia = gt.assign(sig=gt.sig * cfg.gaia_error_inflation) if "gaia" in use else None
    ox, oy = frames.tan_proj(np.array([target["ra"]]), np.array([target["dec"]]), ra0, dec0)
    parts = []
    for sv in [u for u in use if u != "gaia"]:
        f = wd.path(name, "ground_%s.csv" % sv)
        if f.exists() and f.stat().st_size > 10:
            e = pd.read_csv(f)
            if not len(e):
                continue
            e = e[np.isfinite(e.sig) & (e.sig < cfg.ground_sig_max_mas)].copy()
            e["x"] += ox[0]; e["y"] += oy[0]; e["sig"] *= (scale or {}).get(sv, 1.0); e["key"] = e["key"].astype(str)
            parts.append(e)
    ground = None
    if parts:
        g = pd.concat(parts, ignore_index=True)
        if drop:
            g = g[~(g.survey + ":" + g.key).isin(set(drop))].reset_index(drop=True)
        if len(g):
            g["pa"], g["pd"] = frames.par_factors(ra0, dec0, g.t.to_numpy(float))
            if "no_parallax" in g:                        # mean positions over seasons carry no parallax signal
                g.loc[g.no_parallax == 1, ["pa", "pd"]] = 0.0
            ground = g
    return gaia, ground


def _summary(s, ground=None, dropped=()):
    d = s.summary()
    d.update(dropped=len(dropped), dropped_keys=list(dropped),
             ground={str(k): int(v) for k, v in ground.survey.value_counts().items()} if ground is not None else {})
    return d


def run_target(name, target, wd: Workdir, cfg: Config = Config(), force=False) -> dict:
    """Prepare and scan one downloaded target.  Writes ``result.json``, ``scan.csv`` and ``scan_gaia.csv``."""
    rf = wd.path(name, "result.json")
    if rf.exists() and not force:
        return json.loads(rf.read_text())
    res = dict(name=name, source_id=int(target["source_id"]), errors=[]); t0 = time.time()
    try:
        p = prepare(name, target, wd, cfg, force=force); res["prep"] = p; res["errors"] += p.get("errors", [])
        use = ("gaia",) + survey_names(cfg) if sum(p.get("epochs", {}).values()) >= 5 else ("gaia",)
        gaia, ground = load_data(name, target, wd, cfg, use=use, scale=p.get("scale"))
        s, dropped, ground = scan_with_clipping(gaia, ground, cfg)
        res["joint"] = _summary(s, ground, dropped); res["class_scan"] = classify(s, cfg)
        res["surveys"] = list(survey_names(cfg)); res["frame_model"] = cfg.frame_model
        s.curve.to_csv(wd.path(name, "scan.csv"), index=False)
        sg = scan(OrbitModel(gaia, None), cfg)
        res["gaia"] = _summary(sg); res["class_gaia"] = classify(sg, cfg)
        sg.curve.to_csv(wd.path(name, "scan_gaia.csv"), index=False)
    except Exception as ex:
        res["errors"].append("%s %s" % (type(ex).__name__, str(ex)[:150]))
    res["seconds"] = round(time.time() - t0, 1)
    rf.write_text(json.dumps(res))
    return res


def _one(args):
    name, target, root, cfg, do_download, force, slots = args
    wd = Workdir(root)
    if do_download:
        set_irsa_connections(slots)                       # each worker process gets its share of the cap
        info = download_target(name, target, wd, cfg)
        if not wd.has(name, "dl.json"):
            return dict(name=name, errors=["download: " + "; ".join("%s %s" % (k, v) for k, v in info.items() if k.endswith("error"))])
        if cfg.extra_surveys:
            download_extras(name, target, wd, cfg)
    return run_target(name, target, wd, cfg, force=force)


def run_many(targets: dict, wd: Workdir, cfg: Config = Config(), names=None, jobs=1, shard_spec=None, do_download=True,
             force=False, verbose=print):
    """Download (optionally) and run a list of targets, ``jobs`` at a time, skipping finished ones.

    ``shard_spec`` = "i/n" restricts this call to one of n disjoint shares of the list.
    """
    names = shard(list(names or targets), shard_spec)
    todo = [n for n in names if force or not wd.has(n, "result.json")]
    verbose("%d targets, %d to do" % (len(names), len(todo)))
    args = [(n, targets[n], str(wd.root), cfg, do_download, force, max(1, cfg.irsa_connections // max(jobs, 1))) for n in todo]
    t0, k = time.time(), 0
    if jobs <= 1:
        results = map(_one, args)
    else:
        ex = ProcessPoolExecutor(max_workers=jobs)
        results = (f.result() for f in as_completed([ex.submit(_one, a) for a in args]))
    for r in results:
        k += 1
        j = r.get("joint", {})
        verbose("%d/%d %s %s P %s-%s d fm %s-%s %s [%.0f s]" % (
            k, len(todo), r["name"], r.get("class_scan", "failed"), _f(j.get("P_lo")), _f(j.get("P_hi")), _f(j.get("fm_lo"), 3),
            _f(j.get("fm_hi"), 3), "; ".join(r.get("errors", [])), time.time() - t0))


def _f(v, d=0):
    return "-" if v is None else "%.*f" % (d, v)


def summarize(targets: dict, wd: Workdir, names=None) -> pd.DataFrame:
    """One row per target from the saved results; targets without a result are listed with status 'missing'."""
    rows = []
    for n in (names or targets):
        t = targets[n]; row = dict(name=n, source_id=str(t["source_id"]))
        for k in ("cls", "g", "proxy_period_yr", "proxy_a0_mas", "proxy_fm", "proxy_fm_lower"):
            if k in t:
                row[k] = t[k]
        f = wd.path(n, "result.json")
        if not f.exists():
            row["status"] = "missing"; rows.append(row); continue
        r = json.loads(f.read_text()); p, j, g = r.get("prep", {}), r.get("joint"), r.get("gaia")
        row.update(status="ok" if j else "failed", errors="; ".join(r.get("errors", [])), gaia_transits=p.get("gaia_transits"),
                   refs=p.get("refs"), **{"n_" + k: v for k, v in (j or {}).get("ground", {}).items()})
        if j:
            b = j["best"]
            row.update(class_scan=r.get("class_scan"), P_best_d=b["P_d"], P_lo_d=j["P_lo"], P_hi_d=j["P_hi"], period_open=j["open"],
                       e_best=b["e"], a0_best_mas=b["a0"], incl_best=b["incl"], parallax=b["parallax"], fm_best=b["fm"],
                       fm_lo=j["fm_lo"], fm_hi=j["fm_hi"], chi2=b["chi2"], n_values=j["n_values"], dchi2_orbit=j["dchi2_orbit"],
                       clipped=j["dropped"], chi2red_gaia=_red(j, "gaia"), chi2red_ps1=_red(j, "ps1"), chi2red_ztf=_red(j, "ztf"))
        if g:
            row.update(class_gaia=r.get("class_gaia"), gaia_P_lo_d=g["P_lo"], gaia_P_hi_d=g["P_hi"], gaia_fm_best=g["best"]["fm"],
                       gaia_fm_lo=g["fm_lo"], gaia_fm_hi=g["fm_hi"], gaia_chi2red=_red(g, "gaia"))
        rows.append(row)
    return pd.DataFrame(rows)


def _red(s, key):
    c = s.get("chi", {}).get(key)
    return round(c[0] / c[1], 3) if c and c[1] else None


# -- vetting -----------------------------------------------------------------------------------------

def vet_target(name, target, wd: Workdir, cfg: Config = Config(), chi2red_gaia_max=1.5, clipped_frac_max=0.15,
               gaia_tension_max=25.0) -> dict:
    """Checks on one scanned target: the scan repeated without each survey, close neighbours, warning flags.

    A companion mass that rests on one survey, on a fit that removed many epochs, or on a star with a close
    neighbour is not to be trusted.  Returns a flat dict; ``flags`` lists the warnings in words.
    """
    r = json.loads(wd.path(name, "result.json").read_text()); p, j = r["prep"], r["joint"]
    out = dict(name=name, class_scan=r.get("class_scan")); flags = []
    present = [k for k in survey_names(cfg) if j.get("ground", {}).get(k)]
    for leave in present:
        use = ("gaia",) + tuple(k for k in present if k != leave)
        gaia, ground = load_data(name, target, wd, cfg, use=use, scale=p.get("scale"))
        if ground is None or len(ground) < 5:
            s, dropped = scan(OrbitModel(gaia, None), cfg), []
        else:
            s, dropped, _ = scan_with_clipping(gaia, ground, cfg)
        c = classify(s, cfg)
        out.update({"no_%s_class" % leave: c, "no_%s_P_best_d" % leave: s.best["P_d"], "no_%s_fm_best" % leave: s.best["fm"],
                    "no_%s_fm_lo" % leave: s.fm_lo, "no_%s_fm_hi" % leave: s.fm_hi, "no_%s_open" % leave: s.open})
        if c != r.get("class_scan") and j["ground"][leave] >= 5:
            flags.append("class is %s without %s" % (c, leave))
    cone = pd.read_csv(wd.path(name, "gaia_cone.csv")); tg = cone[cone.source_id == target["source_id"]].iloc[0]
    x, y = frames.tan_proj(cone.ra.to_numpy(float), cone.dec.to_numpy(float), target["ra"], target["dec"])
    d = np.hypot(x, y) / 1000.0; nb = cone[(d > 0.01) & (d < 6.0)].assign(d=d[(d > 0.01) & (d < 6.0)])
    out.update(n_within_6arcsec=int(len(nb)), nearest_arcsec=float(nb.d.min()) if len(nb) else None,
               brightest_neighbour_dmag=float((nb.phot_g_mean_mag - tg.phot_g_mean_mag).min()) if len(nb) else None)
    if len(nb) and ((nb.d < cfg.crowd_radius_mas / 1000.0) & (nb.phot_g_mean_mag < tg.phot_g_mean_mag + cfg.crowd_dmag)).any():
        flags.append("neighbour within %.0f arcsec less than %.0f mag fainter" % (cfg.crowd_radius_mas / 1000.0, cfg.crowd_dmag))
    # A blend pulls the photocentre towards the neighbour by an amount that differs from survey to survey.  Fitted as
    # an orbit, that is a straight line on the sky pointing at the neighbour.  Compare the two directions.
    try:
        gaia, ground = load_data(name, target, wd, cfg, scale=p.get("scale"), drop=j.get("dropped_keys"))
        b = j["best"]; _, xf = OrbitModel(gaia, ground).fit(b["P_d"] / 365.25, b["e"], b["tau"])
        tt = T_REF + np.linspace(0.0, b["P_d"] / 365.25, 400)
        oe, on = orbit_offsets(tt, b["P_d"] / 365.25, b["e"], b["tau"], xf["A"], xf["B"], xf["F"], xf["G"])
        w, v = np.linalg.eigh(np.cov(np.vstack([oe - oe.mean(), on - on.mean()])))
        pa = float(np.degrees(np.arctan2(v[0, 1], v[1, 1])) % 180.0); ratio = float(np.sqrt(max(w[0], 0.0) / w[1]))
        out.update(orbit_axis_pa=round(pa, 1), orbit_axis_ratio=round(ratio, 3))
        k = (d > 0.01) & (d < cfg.crowd_radius_mas / 1000.0) & (cone.phot_g_mean_mag.to_numpy(float) < tg.phot_g_mean_mag + cfg.crowd_dmag)
        if k.any():
            i = np.where(k)[0][np.argmin(d[k])]; npa = float(np.degrees(np.arctan2(x[i], y[i])) % 360.0)
            off = abs((pa - npa) % 180.0); off = min(off, 180.0 - off)
            out.update(neighbour_pa=round(npa, 1), neighbour_arcsec=round(float(d[i]), 2), axis_to_neighbour_deg=round(off, 1))
            if ratio < 0.25 and off < 15.0:
                flags.append("orbit is a line on the sky pointing at the neighbour (%.0f deg off): blend" % off)
    except Exception as ex:
        out["orbit_axis_error"] = "%s %s" % (type(ex).__name__, str(ex)[:80])
    n_gr = sum(j.get("ground", {}).values()); frac = j["dropped"] / max(j["dropped"] + n_gr, 1)
    red = _red(j, "gaia"); out.update(chi2red_gaia=red, clipped_frac=round(frac, 3), n_ground=n_gr, e_best=j["best"]["e"])
    if red is not None and red > chi2red_gaia_max:
        flags.append("Gaia chi2 per point %.1f" % red)
    if r.get("gaia") and "gaia" in j.get("chi", {}):      # do the surveys pull the fit away from what Gaia alone prefers?
        out["gaia_tension"] = round(j["chi"]["gaia"][0] - r["gaia"]["best"]["chi2"], 1)
        if out["gaia_tension"] > gaia_tension_max:
            flags.append("joint fit costs %.0f in Gaia chi2 against Gaia alone" % out["gaia_tension"])
    if frac > clipped_frac_max:
        flags.append("%d%% of ground epochs removed as outliers" % round(100 * frac))
    if n_gr < 50:
        flags.append("only %d ground epochs" % n_gr)
    if j["open"]:
        flags.append("period open")
    if j["best"]["e"] >= 0.9:
        flags.append("eccentricity at the edge of the grid")
    out["flags"] = "; ".join(flags); out["n_flags"] = len(flags)
    return out


# -- injection tests -----------------------------------------------------------------------------------

def pick_singles(field, target, wd: Workdir, cfg: Config = Config(), ruwe_max=1.2, k=5) -> pd.DataFrame:
    """Up to ``k`` single stars near a target, best match in brightness and parallax first.

    They share the target's field, so the survey files already downloaded for the target serve them too.
    Rows of the Gaia cone with a ``dist_arcsec`` column; empty when nothing matches.
    """
    c = pd.read_csv(wd.path(field, "gaia_cone.csv")); tg = c[c.source_id == target["source_id"]].iloc[0]
    x, y = frames.tan_proj(c.ra.to_numpy(float), c.dec.to_numpy(float), target["ra"], target["dec"]); d = np.hypot(x, y) / 1000.0
    dl = wd.path(field, "dl.json")
    r_ps1 = json.loads(dl.read_text()).get("ps1_radius", cfg.ps1_radius_deg) if dl.exists() else cfg.ps1_radius_deg
    g = c.phot_g_mean_mag.to_numpy(float); tree = cKDTree(np.column_stack([x, y]))
    ok = (c.ruwe < ruwe_max) & c.pmra.notna() & (c.parallax / c.parallax_error > 5) & (d > 20) & (d < min(150.0, 1800.0 * r_ps1)) \
        & c.phot_g_mean_mag.between(cfg.ref_g_min, cfg.ref_g_max)
    # Gaia's main table gives no single-star parallax for most binaries: take the one in the target list
    plx = next((float(target[key]) for key in ("parallax", "cat_parallax")
                if target.get(key) is not None and np.isfinite(float(target[key]))), float(tg.parallax))
    out = []
    for dg, fpar in ((0.5, 1.5), (1.0, 2.0), (1.5, 3.0)):          # widen the match until there are enough
        m = ok & ((c.phot_g_mean_mag - tg.phot_g_mean_mag).abs() < dg)
        if np.isfinite(plx):
            m &= (c.parallax / plx).between(1 / fpar, fpar)
        idx = [i for i in np.where(m)[0]
               if not any(j != i and g[j] < g[i] + cfg.crowd_dmag for j in tree.query_ball_point([x[i], y[i]], cfg.crowd_radius_mas))]
        if idx:
            cand = c.iloc[idx].assign(dist_arcsec=d[idx])
            score = (cand.phot_g_mean_mag - tg.phot_g_mean_mag).abs()
            if np.isfinite(plx):
                score = score + np.abs(np.log(cand.parallax / plx))
            out.append(cand.assign(score=score).sort_values("score"))
    if not out:
        return c.iloc[:0].assign(dist_arcsec=[], score=[])
    return pd.concat(out).drop_duplicates("source_id").head(k)


def pick_single(field, target, wd: Workdir, cfg: Config = Config(), ruwe_max=1.2):
    """The best-matched single star near a target, or None."""
    s = pick_singles(field, target, wd, cfg, ruwe_max, k=1)
    return s.iloc[0] if len(s) else None


def setup_single(field, target, wd: Workdir, cfg: Config = Config(), k=5):
    """Make a single star of a target's field ready to process; returns ``(name, target dict)`` or None.

    The archive has no epoch astrometry for some stars, so candidates are tried in order of match.
    """
    for _, s in pick_singles(field, target, wd, cfg, k=k).iterrows():
        name = "c%d" % int(s.source_id)
        try:
            get_epoch(int(s.source_id), wd.path(name, "epoch.csv"), tries=2)
        except IOError:
            continue
        for suf in FIELD_FILES:
            src, dst = wd.path(field, suf), wd.path(name, suf)
            if src.exists() and not os.path.lexists(dst):
                try:
                    os.symlink(src, dst)
                except OSError:                           # no symlink rights (usual on Windows): copy
                    shutil.copyfile(src, dst)
        return name, dict(source_id=int(s.source_id), ra=float(s.ra), dec=float(s.dec), g=float(s.phot_g_mean_mag),
                          parallax=float(s.parallax), ruwe=float(s.ruwe), field=field, dist_arcsec=float(s.dist_arcsec), cls="single")
    return None


def injection_row(name, target, wd: Workdir, cfg: Config, m2=None, period_yr=None, seed=0, m1=1.0) -> dict:
    """Scan one single star, with an injected dark companion when ``m2`` is given; one summary row."""
    p = prepare(name, target, wd, cfg)
    use = ("gaia",) + survey_names(cfg) if sum(p.get("epochs", {}).values()) >= 5 else ("gaia",)
    gaia, ground = load_data(name, target, wd, cfg, use=use, scale=p.get("scale"))
    truth = {}
    if m2 is not None:
        gaia, ground, truth = inject_orbit(gaia, ground, m2, period_yr, float(target["parallax"]), m1=m1, seed=seed)
    s, dropped, ground = scan_with_clipping(gaia, ground, cfg, seed=seed)
    b = s.best
    row = dict(name=name, g=target.get("g"), parallax=target.get("parallax"), n_ground=0 if ground is None else len(ground),
               inj_m2=m2, inj_period_yr=period_yr, inj_fm=truth.get("fm"), inj_a0_mas=truth.get("a0"), inj_e=truth.get("e"),
               inj_incl=truth.get("incl"), class_scan=classify(s, cfg), dchi2_orbit=s.dchi2_orbit, P_best_d=b["P_d"], P_lo_d=s.P_lo,
               P_hi_d=s.P_hi, period_open=s.open, a0_best_mas=b["a0"], fm_best=b["fm"], fm_lo=s.fm_lo, fm_hi=s.fm_hi, clipped=len(dropped))
    if m2 is not None:
        row["truth_in_range"] = bool(s.fm_lo <= truth["fm"] <= s.fm_hi)
        row["period_in_range"] = bool(s.P_lo <= truth["P_d"] <= s.P_hi) or bool(s.open and truth["P_d"] >= s.P_lo)
        row["m2_best"] = float(m2_from_fm(b["fm"], m1))
    return row
