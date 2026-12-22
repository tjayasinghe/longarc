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
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import __version__, frames
from .archives import download_extras, download_target, get_epoch, missing_extras, set_irsa_connections
from .config import Config
from .gaia_epoch import reduce_transits, single_star
from .inject import inject_orbit, inject_rv, rv_plan
from .joint import JointModel, curve_check, prepare_rv
from .masses import m2_from_fm
from .orbit import OrbitModel, orbit_offsets, T_REF
from .periodscan import (ScanResult, apply_inflation, classify, find_minima, judge, leave_out, other_signal, positions_first, scan,
                         scan_with_clipping, too_few_data)
from .workdir import Workdir, shard

PREP_VERSION = 3            # 2: survey offsets, Pan-STARRS1 seasonal floor; 3: offset width kept at the default unless overruled
SURVEYS = {"ps1": (frames.tie_ps1, "ps1_det.csv"), "sdss": (frames.tie_sdss, "sdss_cone.csv"), "ztf": (frames.tie_ztf, "ztf_psf.csv.gz"),
           "ptf": (frames.tie_ptf, "ptf_src.csv.gz"), "tmass": (frames.tie_tmass, "tmass.csv"), "urat1": (frames.tie_urat1, "urat1.csv"),
           "ucac4": (frames.tie_ucac4, "ucac4.csv"), "nsc": (frames.tie_nsc, "nsc_meas.csv.gz")}
# settings of ``Config`` that shape a preparation, by the start of their names (besides the surveys and where their positions come from)
FRAME_SETTINGS = ("ref_", "crowd_", "control_", "local_", "match_", "frame_model", "gp_", "scale_", "survey_offset", "offset_", "season_",
                  "colour_terms")
# what version 0.2.0 did where this one does something else; its results do not state their settings
SETTINGS_0_2_0 = dict(gaia_error_inflation=1.14, parallax_bias=None, exposure_inflate_p=None, gaia_clip_max=0, night_clip_max=0, p_min_d=1000.0,
                      e_max=0.949, rv_jitter_p=None, orbit_scatter_max=None, scan_angle_min=None)


def survey_names(cfg: Config):
    return tuple(cfg.surveys) + tuple(k for k in cfg.extra_surveys if k not in cfg.surveys)


def frame_settings(cfg: Config) -> dict:
    """The settings that a preparation depends on, as ``prep.json`` stores them."""
    return dict({k: v for k, v in cfg.as_dict().items() if k.startswith(FRAME_SETTINGS)},
                surveys=sorted(survey_names(cfg)), image_surveys=sorted(cfg.image_surveys))


def prep_serves(prep: dict, cfg: Config) -> bool:
    """Whether a stored preparation is the one that ``cfg`` asks for.

    One that does not state its settings (made before they were stored, or put together elsewhere) passes for the
    default linear tie; it must show the optional surveys and the image positions asked for.
    """
    if "settings" in prep:
        return frame_settings(Config.from_dict(prep["settings"])) == frame_settings(cfg)
    return (cfg.frame_model == "linear" and cfg.season_floor and set(cfg.extra_surveys) <= set(prep.get("epochs", {}))
            and set(cfg.image_surveys) <= set(prep.get("image_surveys", [])))


def prepare(name, target, wd: Workdir, cfg: Config = Config(), force=False, reuse=False) -> dict:
    """Reduce the Gaia transits and tie every survey exposure to the Gaia frame.

    Writes ``gaia_transits.csv``, ``ground_<survey>.csv``, ``ctrl_<survey>.csv`` and ``prep.json``.  The error
    scale of a survey is the robust scatter of its control-star residuals in units of their quoted errors.
    A stored preparation is returned as it is when it was made with the same settings, or with ``reuse``
    whatever its settings.
    """
    pf = wd.path(name, "prep.json")
    if pf.exists() and not force:
        old = json.loads(pf.read_text())                  # a file from before the error model changed is made again
        since = set(old.get("absent", [])) - set(missing_extras(name, wd, cfg))      # surveys downloaded since
        if old.get("prep_version") == PREP_VERSION and (reuse or prep_serves(old, cfg) and not since):
            return old
    res = dict(name=name, errors=[], prep_version=PREP_VERSION, settings=frame_settings(cfg)); t0 = time.time()
    epoch, cone = pd.read_csv(wd.path(name, "epoch.csv")), pd.read_csv(wd.path(name, "gaia_cone.csv")); gt = reduce_transits(epoch)
    if "tentative_parallax_bias" in cone:                 # the archive's estimate of the zero point of this star's parallax; not in older downloads
        gt["parallax_bias"] = float(cone.set_index("source_id").tentative_parallax_bias.get(int(target["source_id"]), np.nan))
    gt.to_csv(wd.path(name, "gaia_transits.csv"), index=False)
    res.update(gaia_transits_file=int(len(epoch)), gaia_transits=int(len(gt)),
               gaia_span_yr=float(gt.t.max() - gt.t.min()), gaia_sig_med=float(gt.sig.median()))
    refs, tgt = frames.load_refs(cone, target, cfg)
    x5 = single_star(gt)
    res.update(refs=int((~refs.control).sum()), controls=int(refs.control.sum()), g=float(tgt.phot_g_mean_mag),
               epochs={}, sigma={}, zscatter={})
    scale, floor, offset = {}, {}, {}; res["absent"] = missing_extras(name, wd, cfg)
    if res["absent"]:
        res["errors"].append("not in the fit, because not downloaded: " + ", ".join(res["absent"]))

    def one(sv, tie, table, tag):
        """Tie one survey; ``tag`` is "" for catalogue positions and "_img" for positions measured on the images."""
        e, c = tie(table, target, refs, tgt, x5, cfg)
        k = sv + tag; res["epochs"][k] = int(len(e))
        if len(e):
            res["sigma"][k] = float(e.sig.median()); res["span_" + k] = [float(e.t.min()), float(e.t.max())]
        cc = c[np.isfinite(c.sig)] if len(c) else c
        if len(cc) >= cfg.scale_min_controls:
            z = float(frames.rob(np.concatenate([cc.rx / cc.sig, cc.ry / cc.sig])))
            res["zscatter"][k] = z; scale[k] = float(np.clip(z, cfg.scale_min, cfg.scale_max))
        e = frames.exposure_spread(e, cc, scale.get(k, 1.0))
        e.to_csv(wd.path(name, "ground_%s%s.csv" % (sv, tag)), index=False); c.to_csv(wd.path(name, "ctrl_%s%s.csv" % (sv, tag)), index=False)
        if cfg.season_floor and len(e):
            f, n = frames.season_floor(cc, e, target["ra"], scale.get(k, 1.0), cfg, default=dict(cfg.season_floor_default).get(sv))
            if f is not None:
                floor[k] = f; res.setdefault("floor_cells", {})[k] = n
        if cfg.survey_offset and len(e):
            o, n = frames.offset_floor(cc, e, target["ra"], scale.get(k, 1.0), floor.get(k), cfg, default=dict(cfg.offset_default).get(sv),
                                       pool_bands=sv in cfg.season_pool_bands)
            if o:
                offset[k] = o; res.setdefault("offset_stars", {})[k] = n

    for sv in survey_names(cfg):
        tie, need = SURVEYS[sv]
        try:
            if wd.has(name, need):
                one(sv, tie, pd.read_csv(wd.path(name, need)), "")
        except Exception as ex:
            res["errors"].append("%s tie: %s %s" % (sv, type(ex).__name__, str(ex)[:80]))
        if sv in cfg.image_surveys and wd.has(name, "meas_%s.csv.gz" % sv):
            try:
                from . import imaging
                one(sv, getattr(imaging, "tie_%s_images" % sv), pd.read_csv(wd.path(name, "meas_%s.csv.gz" % sv)), "_img")
            except Exception as ex:
                res["errors"].append("%s image tie: %s %s" % (sv, type(ex).__name__, str(ex)[:80]))
    res["scale"], res["floor"], res["offset"] = scale, floor, offset; res["t_prep"] = round(time.time() - t0, 1)
    res["image_surveys"] = [sv for sv in cfg.image_surveys if res["epochs"].get(sv + "_img")]
    res["image_chi2_rel"] = {}                           # how the target fits the PSF against stars of its flux, per survey
    for sv in res["image_surveys"]:
        e = pd.read_csv(wd.path(name, "ground_%s_img.csv" % sv))
        if "chi2_rel" in e and len(e):
            res["image_chi2_rel"][sv] = float(e.chi2_rel.median())
    pf.write_text(json.dumps(res))
    return res


def parallax_zero_point(transits, cfg: Config = Config()) -> dict:
    """The zero point taken off the parallax of a star: its value in ``mas`` and its ``source``.

    That is the archive's own estimate for the star (``archive``) where ``prepare`` found it in the Gaia cone, else
    ``cfg.parallax_bias`` (``assumed``), and 0 where that is None (``none``).
    """
    if cfg.parallax_bias is None:
        return dict(mas=0.0, source="none")
    own = float(transits.parallax_bias.iloc[0]) if "parallax_bias" in transits and len(transits) else np.nan
    return dict(mas=own, source="archive") if np.isfinite(own) else dict(mas=float(cfg.parallax_bias), source="assumed")


def gaia_error_factor(transits, cfg: Config = Config()) -> float:
    """The factor on the errors of a star's Gaia transits: ``cfg.gaia_error_inflation``, or one that goes with its magnitude where that is None.

    The formal errors are a little too small.  1.05 is the median factor of arXiv:2612.30798 (section 2.3).  For brighter stars it is what
    brings the scatter of single stars to what chance gives: 252 stars of G = 8 to 15, picked at random.
    """
    if cfg.gaia_error_inflation is not None:
        return float(cfg.gaia_error_inflation)
    g = float(transits.g_mag.median()) if "g_mag" in transits and len(transits) else np.nan
    return 1.17 if g < 12.0 else 1.09 if g < 15.0 else 1.05


def load_data(name, target, wd: Workdir, cfg: Config = Config(), use=None, scale=None, drop=None, floor=None, images=None,
              inflate=None, offset=None):
    """The Gaia and ground tables of one prepared target, on a common origin, with weights applied.

    Returns ``(gaia, ground)``; either is None when not requested or empty.  The zero point of Gaia's parallaxes
    (``parallax_zero_point``) is taken off both: survey positions are tied to stars placed with Gaia's parallaxes, so
    they share it.  ``drop`` lists epochs to leave out as ``survey:key`` or ``gaia:transit``.  ``scale`` and ``floor``
    are the error scales and seasonal floors of ``prepare``.  For a survey in ``images`` (default:
    ``cfg.image_surveys``) the positions measured on the images replace the catalogue ones where they exist.
    ``inflate`` is the ``inflation`` of a stored fit: with ``drop`` it gives the tables exactly as that fit used them.
    ``offset`` is the width of the free offset of each survey (``frames.offset_floor``, from ``prepare``).
    """
    images = cfg.image_surveys if images is None else images
    use = ("gaia",) + survey_names(cfg) if use is None else use
    gt = pd.read_csv(wd.path(name, "gaia_transits.csv")); ra0, dec0 = gt.ra0.iloc[0], gt.dec0.iloc[0]
    zero = parallax_zero_point(gt, cfg)["mas"]; factor = gaia_error_factor(gt, cfg)
    gaia = leave_out(gt.assign(eta=gt.eta - zero * gt.pf_al, sig=gt.sig * factor, parallax_bias=zero), drop) if "gaia" in use else None
    ox, oy = frames.tan_proj(np.array([target["ra"]]), np.array([target["dec"]]), ra0, dec0)
    parts = []
    for sv in [u for u in use if u != "gaia"]:
        f, k = wd.path(name, "ground_%s.csv" % sv), sv
        fi = wd.path(name, "ground_%s_img.csv" % sv)
        if sv in images and fi.exists() and fi.stat().st_size > 10 and len(pd.read_csv(fi)):
            f, k = fi, sv + "_img"
        if f.exists() and f.stat().st_size > 10:
            e = pd.read_csv(f)
            if not len(e):
                continue
            e = e[np.isfinite(e.sig) & (e.sig < cfg.ground_sig_max_mas)].copy()
            e["x"] += ox[0]; e["y"] += oy[0]; e["sig"] *= (scale or {}).get(k, 1.0); e["key"] = e["key"].astype(str)
            if cfg.exposure_inflate_p is not None:
                if "ctrl_p" not in e:                     # prepared before the table carried it
                    c = wd.path(name, "ctrl_%s.csv" % k); c = pd.read_csv(c) if c.exists() and c.stat().st_size > 10 else None
                    e = frames.exposure_spread(e, c, (scale or {}).get(k, 1.0))
                e["sig"] *= np.where(e.ctrl_p < cfg.exposure_inflate_p, np.maximum(e.ctrl_rms, 1.0), 1.0)
            if k.endswith("_img") and cfg.image_chi2_inflate and "chi2_rel" in e:
                # The error of an image position is that of control stars as bright as the target.  A target that fits
                # the point-spread function worse than stars of its flux (a blend the scene fit did not take out, a
                # second star in the profile) has a worse position than they do: by the usual square-root rule.
                e["sig"] *= np.sqrt(np.clip(e.chi2_rel.fillna(1.0).to_numpy(float), 1.0, cfg.image_chi2_inflate_max))
            if cfg.season_floor:
                e = frames.apply_season_floor(e, (floor or {}).get(k), target["ra"], pool_bands=sv in cfg.season_pool_bands)
            e["off"] = float((offset or {}).get(k) or 0.0) if cfg.survey_offset else 0.0
            e["positions"] = "images" if k.endswith("_img") else "catalogue"
            parts.append(e)
    ground = None
    if parts:
        g = leave_out(pd.concat(parts, ignore_index=True), drop)
        if len(g):
            g["pa"], g["pd"] = frames.par_factors(ra0, dec0, g.t.to_numpy(float))
            if "no_parallax" in g:                        # mean positions over seasons carry no parallax signal
                g.loc[g.no_parallax == 1, ["pa", "pd"]] = 0.0
            g["x"] -= zero * g.pa; g["y"] -= zero * g.pd
            ground = g
    return apply_inflation(gaia, ground, inflate)


def _summary(s, ground=None, dropped=()):
    d = s.summary(); n_gaia = sum(k.startswith("gaia:") for k in dropped)
    d.update(dropped=len(dropped) - n_gaia, dropped_gaia=n_gaia, dropped_keys=list(dropped),        # ground epochs, Gaia transits, and both by name
             ground={str(k): int(v) for k, v in ground.survey.value_counts().items()} if ground is not None else {})
    if ground is not None and "positions" in ground:
        d["positions"] = {str(k): str(v) for k, v in ground.groupby("survey").positions.first().items()}
    return d


# -- reading a stored fit ------------------------------------------------------------------------------

def fit_failed(result: dict) -> bool:
    """Whether a stored result records a fit that stopped on an error."""
    return bool(result.get("failed")) or bool(result.get("errors") and not result.get("joint"))


def finished_result(wd: Workdir, name):
    """The stored result of a target, or None where the fit is still to be done.

    A fit that stopped on an error writes a ``result.json`` too, so that ``summarize`` can say why.  It counts as
    still to be done: what was missing, such as a file or a free disk, may be there the next time.
    """
    try:
        r = json.loads(wd.path(name, "result.json").read_text())
    except (FileNotFoundError, ValueError):               # absent, or cut short when the run was stopped
        return None
    return None if fit_failed(r) else r


def image_positions(result: dict) -> tuple:
    """The surveys whose positions in a stored fit were measured on the images."""
    j = result.get("joint") or {}
    if j.get("ground") and "positions" not in j:          # from before the fit recorded this: what was prepared was used
        return tuple(result["prep"].get("image_surveys") or ())
    return tuple(k for k, v in j.get("positions", {}).items() if v == "images")


def stored_config(result: dict, cfg: Config = Config()) -> Config:
    """The settings that a stored fit was made with.

    A result from before settings were stored still tells its surveys, its frame model, which positions came from
    the images and whether velocities were fitted.  Where version 0.2.0 fitted differently from this one it is
    taken at its word (``SETTINGS_0_2_0``); ``cfg`` supplies the rest.
    """
    if result.get("config"):
        return Config.from_dict(result["config"])
    new = dict(image_surveys=image_positions(result), use_rv=bool(result.get("rv")), frame_model=result.get("frame_model", cfg.frame_model))
    if result.get("surveys"):
        new.update(surveys=tuple(result["surveys"]), extra_surveys=())
    return replace(cfg, **SETTINGS_0_2_0, **new)


def changed_settings(result: dict, cfg: Config) -> list:
    """The names of the settings in which a stored fit differs from ``cfg``.  How downloads are made does not count."""
    old, new = stored_config(result).as_dict(), cfg.as_dict()
    for d in (old, new):                                  # which surveys, in whatever order and by whichever of the two settings
        d["surveys"] = {*d["surveys"], *d.pop("extra_surveys")}; d["image_surveys"] = set(d["image_surveys"])
    return [k for k in new if new[k] != old[k] and k not in ("irsa_connections", "ztf_threads", "ztf_tries")]


def load_fitted(name, target, wd: Workdir, result: dict, cfg: Config | None = None):
    """The Gaia and ground tables as the stored fit ``result`` used them.

    They hold its surveys and its weights, without the epochs it left out and with the errors it raised.  ``cfg``
    replaces the stored settings.
    """
    p, j = result["prep"], result["joint"]; cfg = stored_config(result) if cfg is None else cfg
    use = ("gaia",) + (survey_names(cfg) if j.get("ground") else ())       # too few survey epochs: fitted on Gaia alone
    return load_data(name, target, wd, cfg, use=use, scale=p.get("scale"), floor=p.get("floor"), offset=p.get("offset"),
                     drop=j.get("dropped_keys"), inflate=j.get("inflation"))


def load_rv_table(name, wd: Workdir, cfg: Config = Config()):
    """The velocities of one target as the fit uses them (``joint.prepare_rv``), or None.

    Reads ``<name>_rv.csv`` (written by ``rvdata.fetch_rv``).  Error scales and floors come from ``rvdata``
    unless the configuration overrides them.
    """
    f = wd.path(name, "rv.csv")
    if not (cfg.use_rv and f.exists() and f.stat().st_size > 10):
        return None
    scale, floor = {}, {}
    try:
        from . import rvdata
        scale["gaia_rvs"] = float(getattr(rvdata, "GAIA_RVS_ERROR_SCALE", 1.0)); floor.update(getattr(rvdata, "ERROR_FLOORS", {}))
    except Exception:
        pass
    scale.update(dict(cfg.rv_error_scale)); floor.update(dict(cfg.rv_error_floor))
    drop = tuple(cfg.rv_drop) + (("gaia_rvs",) if rv_template_problem(name, wd, cfg) else ())
    rv = prepare_rv(pd.read_csv(f), error_scale=scale, error_floor=floor, zp_sigma_default=cfg.rv_zp_sigma, sig_max=cfg.rv_sig_max,
                    drop_inst=drop)
    return rv if rv is not None and len(rv) >= cfg.rv_min_points else None


def rv_template_problem(name, wd: Workdir, cfg: Config = Config()) -> str:
    """Why the Gaia RVS transit velocities of a target are not used, or "" when they are.

    The transit velocities come from a template fit.  For stars hotter than ``cfg.rv_teff_max`` the RVS window
    holds little but broad hydrogen lines, and the velocities of the two such stars checked disagreed with
    Gaia's own mean by 43 and 128 km/s; a template clipped to the edge of its library is worse still.
    """
    f = wd.path(name, "rv.json")
    if not f.exists() or cfg.rv_teff_max is None:
        return ""
    try:
        t = (json.loads(f.read_text()).get("gaia_rvs") or {}).get("template") or {}
    except Exception:
        return ""
    teff = (t.get("requested") or t.get("labels") or {}).get("teff")
    if t.get("clipped"):
        return "template clipped to the library edge (star at %.0f K)" % teff if teff else "template clipped to the library edge"
    if teff is not None and teff > cfg.rv_teff_max:
        return "star at %.0f K: too hot for RVS velocities from a template" % teff
    return ""


def rv_checks(mod: JointModel, ast_best: dict, joint_best: dict) -> dict:
    """What the velocities say, in numbers: are they variable, do they follow the astrometric orbit, at what scale."""
    from scipy.stats import chi2 as chi2_dist
    rv = mod.rv; n = len(rv)
    out = dict(n=n, span=[float(rv.t.min()), float(rv.t.max())], instruments={str(k): int(v) for k, v in rv.inst.value_counts().items()},
               sig_median=float(rv.sig.median()), chi2_const=float(mod.rv_c0), p_const=float(chi2_dist.sf(mod.rv_c0, max(n - 1, 1))))
    for tag, b, joint in (("ast", ast_best, False), ("joint", joint_best, True)):
        t = mod.rv_scale(b["P_d"] / 365.25, b["e"], b["tau"], joint=joint)
        out[tag] = {k: (None if v is None or not np.isfinite(v) else float(v)) for k, v in t.items()}
    return out


def rv_verdict(r: dict, gain_min=9.0) -> str:
    """One word for what the velocities did to a target, from its ``result.json``.

    ``gain`` is the chi-squared of the best astrometric orbit plus that of a constant velocity, minus the chi-squared
    of the best orbit fitted to both: what a dark companion's orbit explains of the velocities, less what it
    costs the positions to agree with them.

    ``confirms``     gain of at least ``gain_min``: the velocities vary as an allowed orbit predicts
    ``contradicts``  gain below minus ``gain_min``, with the errors as given or as raised: no orbit fits the positions and
                     the velocities together
    ``narrows``      neither, but the class changed or an end of the allowed mass-function range moved by a factor of two
    ``no decision``  the velocities fit every allowed orbit about equally, or the class with them is ``no orbit``
    """
    c, a, v = r.get("rv_checks") or {}, r.get("joint"), r.get("rv")
    if not (c and a and v) or c.get("gain") is None:
        return "no test"
    if c["gain"] >= gain_min:
        return "confirms" if r.get("class_rv") != "no orbit" else "no decision"
    if min(c["gain"], c.get("gain_as_given", 0.0)) <= -gain_min:
        return "contradicts"
    moved = r.get("class_rv") != r.get("class_scan") or v["fm_hi"] < 0.5 * a["fm_hi"] or v["fm_lo"] > 2.0 * max(a["fm_lo"], 1e-3)
    return "narrows" if moved else "no decision"


def rv_outliers(mod: JointModel, best: dict, cfg: Config = Config()) -> list:
    """Keys of velocities further than ``cfg.rv_clip_sigma`` errors from the best joint orbit, worst first.

    About one faint Gaia RVS transit in a hundred has its deepest chi-squared minimum at a spurious velocity
    (``rvdata``); such a point must not steer the orbit.  At most a tenth of the velocities are named, and
    none when there are fewer than ``cfg.rv_inflate_min_points``.
    """
    if mod.n_rv < cfg.rv_inflate_min_points:
        return []
    r = mod.rv_residuals(best["P_d"] / 365.25, best["e"], best["tau"]); z = (r.resid / r.sig).abs()
    bad = z[z > cfg.rv_clip_sigma].sort_values(ascending=False).index[:max(1, mod.n_rv // 10)]
    return [str(k) for k in r.key[bad]]


def rv_inflation(mod: JointModel, best: dict, cfg: Config = Config()) -> float:
    """Factor by which the velocity errors must grow for the best joint orbit to fit them (1 when it already does).

    Scatter that neither the orbit nor the quoted errors explain (pulsation, a second set of lines, errors set
    too small) would otherwise pull the orbit towards itself.  With at least ``cfg.rv_inflate_min_points``
    velocities, a chi-squared that chance gives less often than ``cfg.rv_inflate_p`` is brought to its expectation.
    """
    from scipy.stats import chi2 as chi2_dist
    c, n = mod.chi2_by_set(best["P_d"] / 365.25, best["e"], best["tau"])["rv"]; dof = n - 2
    if n < cfg.rv_inflate_min_points or dof < 3 or chi2_dist.sf(c, dof) >= cfg.rv_inflate_p:
        return 1.0
    return float(min(np.sqrt(c / dof), cfg.rv_inflate_max))


def rv_jitter(mod: JointModel, best: dict, cfg: Config = Config(), known: dict | None = None) -> float:
    """Scatter of the velocities beyond their errors, in km/s, about an orbit that suits the positions; 0 where nothing asks for it.

    A close third star, pulsation or errors set too small move the velocities off the orbit.  A few velocities can still
    be fitted then, by an orbit that suits the positions badly.  The OpenOrbit catalogue therefore fits an extra scatter,
    common to all velocities, with the orbit, and so does this: of a series of values the one with the lowest chi-squared
    plus logarithm of the covariance's determinant is taken, unless chance makes it better than none by as much in more than
    ``cfg.rv_jitter_p`` of all cases.  ``best`` is the best joint orbit without it, and ``known`` as in ``scan``.
    """
    from scipy.stats import chi2 as chi2_dist
    near, own = positions_first(mod, cfg, known)
    if chi2_dist.sf(best["chi2"] - (mod.null_ast - own["gain"]), mod.n_rv - 1) >= cfg.rv_jitter_p:
        return 0.0                                        # positions and velocities are as close to the orbit as chance has them

    def cost(s):
        m = mod.with_jitter(s); return float(find_minima(m, near, known).chi2.min()) + m.rv_logdet

    K = mod.rv_scale(own["P_d"] / 365.25, own["e"], own["tau"])["K_pred"]
    top = min(float(np.hypot(np.std(mod.rv_v), np.nan_to_num(K))), 500.0); low = min(0.5 * float(np.median(mod.rv_sig)), 0.5 * top)
    tried = {s: cost(s) for s in np.geomspace(low, top, int(np.ceil(np.log2(top / low))) + 1)}
    s = min(tried, key=tried.get); tried.update({q: cost(q) for q in (s / 2 ** 0.5, s * 2 ** 0.5)}); s = min(tried, key=tried.get)
    return float(s) if best["chi2"] + mod.rv_logdet - tried[s] > chi2_dist.isf(2.0 * cfg.rv_jitter_p, 1) else 0.0


def scan_rv(gaia, ground, rv, cfg: Config = Config(), positions=None):
    """Period scan of positions and velocities with the two safeguards on the velocities.

    Velocities far from the best joint orbit are left out and the scan repeated (``rv_outliers``); if an orbit that suits
    the positions then still does not explain them, their errors grow and the scan is repeated again (``rv_jitter``, or
    ``rv_inflation`` where ``cfg.rv_jitter_p`` is None).  ``positions`` is the scan of the same positions alone (or its summary): the
    result takes over the factors on their errors and what ``other_signal`` asks for.
    Returns ``(scan result, model, velocities as used, info)``; ``info`` holds
    the keys left out (``dropped``), the added scatter in km/s (``jitter``), the factor on the errors (``inflation``) and what the
    orbit gained before the errors grew (``gain``, as in ``rv_verdict``).
    """
    known = {}; mod = JointModel(gaia, ground, rv); sr = scan(mod, cfg, known=known)
    out = rv_outliers(mod, sr.best, cfg)
    if out:
        rv = rv[~rv.key.astype(str).isin(out)].reset_index(drop=True); mod = JointModel(gaia, ground, rv); sr = scan(mod, cfg, known=known)
    gain = mod.null_ast - sr.without_rv["gain"] + mod.rv_c0 - sr.best["chi2"]
    s, f = (0.0, rv_inflation(mod, sr.best, cfg)) if cfg.rv_jitter_p is None else (rv_jitter(mod, sr.best, cfg, known), 1.0)
    if s > 0 or f > 1.0:
        rv = rv.assign(sig=np.hypot(rv.sig, s) * f); mod = JointModel(gaia, ground, rv); sr = scan(mod, cfg, known=known)
    own = positions.summary() if isinstance(positions, ScanResult) else positions or {}
    return judge(sr, gaia, own.get("inflation"), own.get("gaia_scatter")), mod, rv, dict(dropped=out, jitter=s, inflation=f, gain=float(gain))


def rv_as_fitted(rv, result: dict):
    """The velocities as the stored fit with velocities used them: its outliers left out, its errors raised.

    ``rv`` is the table of ``load_rv_table`` and ``result`` the target's ``result.json``, which records both steps
    of ``scan_rv`` (``rv_dropped``; ``rv_jitter``, ``rv_inflation``).  Whatever fits the velocities again at the stored orbit
    (figures, posterior samples) must use this table, or the velocities the scan set aside steer it after all.
    Without a stored velocity fit the table is returned as it is.
    """
    if rv is None or not result.get("rv"):
        return rv
    out = {str(k) for k in result.get("rv_dropped") or []}
    if out:
        rv = rv[~rv.key.astype(str).isin(out)].reset_index(drop=True)
    s, f = float(result.get("rv_jitter") or 0.0), float(result.get("rv_inflation") or 1.0)
    return rv.assign(sig=np.hypot(rv.sig, s) * f) if s > 0 or f > 1.0 else rv


def run_target(name, target, wd: Workdir, cfg: Config = Config(), force=False, *, refit=False) -> dict:
    """Prepare and scan one downloaded target.  Writes ``result.json``, ``scan.csv`` and ``scan_gaia.csv``.

    A finished result is returned as it is; one that records a failed fit is made again.  The result holds the
    settings (``config``) and the version of longarc that made it.
    """
    rf = wd.path(name, "result.json")
    if not (force or refit) and (done := finished_result(wd, name)) is not None:
        return done
    res = dict(name=name, source_id=int(target["source_id"]), version=__version__, config=cfg.as_dict(), errors=[]); t0 = time.time()
    try:
        # A refit reuses prepared frames, including externally calibrated epochs.
        p = prepare(name, target, wd, cfg, force=force, reuse=refit); res["prep"] = p; res["errors"] += p.get("errors", [])
        use = ("gaia",) + survey_names(cfg) if sum(p.get("epochs", {}).values()) >= 5 else ("gaia",)
        gaia, ground = load_data(name, target, wd, cfg, use=use, scale=p.get("scale"), floor=p.get("floor"), offset=p.get("offset"))
        gt = pd.read_csv(wd.path(name, "gaia_transits.csv")); res["parallax_bias"] = parallax_zero_point(gt, cfg)
        res["gaia_error_factor"] = gaia_error_factor(gt, cfg)
        s, dropped, ground = scan_with_clipping(gaia, ground, cfg)
        res["joint"] = _summary(s, ground, dropped); res["class_scan"] = classify(s, cfg)
        if (why := too_few_data(s, cfg) or other_signal(s, cfg)):      # say why the class is "no orbit": the numbers of such a fit mean nothing
            res["errors"].append(why)
        gaia, ground = apply_inflation(leave_out(gaia, dropped), ground, s.inflation)   # everything below uses the data and errors of this fit
        res["surveys"] = list(survey_names(cfg)); res["frame_model"] = cfg.frame_model
        s.curve.to_csv(wd.path(name, "scan.csv"), index=False); s.allowed.to_csv(wd.path(name, "allowed.csv"), index=False)
        sg = judge(scan(OrbitModel(gaia, None), cfg), gaia, {k: f for k, f in s.inflation.items() if k == "gaia"}, s.gaia_scatter)
        res["gaia"] = _summary(sg); res["class_gaia"] = classify(sg, cfg)
        sg.curve.to_csv(wd.path(name, "scan_gaia.csv"), index=False)
        res["class_final"] = res["class_scan"]
        rv = load_rv_table(name, wd, cfg)
        if cfg.use_rv and rv_template_problem(name, wd, cfg):
            res["rv_note"] = "Gaia RVS transits not used: " + rv_template_problem(name, wd, cfg)
        if rv is not None:                                # the same positions, now with the velocities
            # the factor on the predicted curve before any velocity is left out or weighed down
            raw = JointModel(gaia, ground, rv).rv_scale(s.best["P_d"] / 365.25, s.best["e"], s.best["tau"])
            sr, mod, rv, info = scan_rv(gaia, ground, rv, cfg, positions=s)
            res["rv_dropped"], res["rv_jitter"], res["rv_inflation"] = info["dropped"], info["jitter"], info["inflation"]
            res["rv"] = _summary(sr, ground, dropped); res["class_rv"] = res["class_final"] = classify(sr, cfg)
            res["rv_checks"] = rv_checks(mod, s.best, sr.best)
            res["rv_checks"]["raw"] = {k: (None if v is None or not np.isfinite(v) else float(v)) for k, v in raw.items()}
            res["rv_checks"]["gain"] = float(s.best["chi2"] + mod.rv_c0 - sr.best["chi2"]); res["rv_checks"]["gain_as_given"] = info["gain"]
            cf = wd.path(name, "rvcurves.csv.gz")
            if cf.exists():                               # the same test on the transit curves themselves
                try:
                    cv = pd.read_csv(cf); used = set(rv.key[rv.inst == "gaia_rvs"].astype(str).str.replace("gaia:", "", regex=False))
                    cv = cv[cv.transit_id.astype(str).isin(used)]
                    from . import rvdata
                    res["rv_checks"]["curves"] = curve_check(cv, s.best["P_d"] / 365.25, s.best["e"], s.best["tau"], s.best,
                                                             error_scale=float(getattr(rvdata, "GAIA_RVS_ERROR_SCALE", 1.0)))
                except Exception as ex:
                    res["rv_checks"]["curves"] = dict(error="%s %s" % (type(ex).__name__, str(ex)[:100]))
            sr.curve.to_csv(wd.path(name, "scan_rv.csv"), index=False); sr.allowed.to_csv(wd.path(name, "allowed_rv.csv"), index=False)
            mod.rv_residuals(sr.best["P_d"] / 365.25, sr.best["e"], sr.best["tau"]).to_csv(wd.path(name, "rv_fit.csv"), index=False)
    except Exception as ex:
        res["errors"].append("%s %s" % (type(ex).__name__, str(ex)[:150])); res["failed"] = True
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

    A target whose last fit failed is not finished and is tried again.  Finished fits that were made with other settings
    than ``cfg``, or without a survey whose download had failed, are counted and left alone.  ``shard_spec`` = "i/n"
    restricts this call to one of n disjoint shares of the list.
    """
    lacks = lambda r: [sv for sv in r.get("prep", {}).get("absent", []) if sv in cfg.extra_surveys]

    def tell(what, lists):
        """One line on the fits whose list is not empty, with what the lists hold."""
        k = list(dict.fromkeys(v for one in lists for v in one))
        if k:
            verbose("%d of %d %s (%s); --force fits them again" % (
                sum(map(bool, lists)), len(lists), what, ", ".join(k[:4]) + (" and %d more" % (len(k) - 4) if len(k) > 4 else "")))

    names = shard(list(names or targets), shard_spec); todo, other, without = [], [], []
    for n in names:
        r = None if force else finished_result(wd, n)
        if r is None:
            todo.append(n)
        else:
            other.append(changed_settings(r, cfg)); without.append(lacks(r))
    again = 0 if force else sum(wd.has(n, "result.json") for n in todo)
    verbose("%d targets, %d to do%s" % (len(names), len(todo), " (%d failed last time)" % again if again else ""))
    tell("finished with other settings", other); tell("finished without a survey that was not downloaded", without)
    args = [(n, targets[n], str(wd.root), cfg, do_download, force, max(1, cfg.irsa_connections // max(jobs, 1))) for n in todo]
    t0, k, bad, without = time.time(), 0, 0, []
    if jobs <= 1:
        results = map(_one, args)
    else:
        ex = ProcessPoolExecutor(max_workers=jobs)
        results = (f.result() for f in as_completed([ex.submit(_one, a) for a in args]))
    for r in results:
        k += 1; bad += fit_failed(r); without.append([] if fit_failed(r) else lacks(r))
        j = r.get("joint", {})
        verbose("%d/%d %s %s P %s-%s d fm %s-%s %s [%.0f s]" % (
            k, len(todo), r["name"], "failed" if fit_failed(r) else r.get("class_scan"), _f(j.get("P_lo")), _f(j.get("P_hi")),
            _f(j.get("fm_lo"), 3), _f(j.get("fm_hi"), 3), "; ".join(r.get("errors", [])), time.time() - t0))
    if bad:
        verbose("%d of %d failed; the same command tries them again" % (bad, len(todo)))
    tell("fitted without a survey that was not downloaded", without)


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
        row.update(status="ok" if j and not fit_failed(r) else "failed", errors="; ".join(r.get("errors", [])), gaia_transits=p.get("gaia_transits"),
                   refs=p.get("refs"), **{"n_" + k: v for k, v in (j or {}).get("ground", {}).items()})
        if j:
            b = j["best"]
            row.update(class_scan=r.get("class_scan"), P_best_d=b["P_d"], P_lo_d=j["P_lo"], P_hi_d=j["P_hi"], period_open=j["open"],
                       e_best=b["e"], a0_best_mas=b["a0"], incl_best=b["incl"], parallax=b["parallax"], fm_best=b["fm"],
                       fm_lo=j["fm_lo"], fm_hi=j["fm_hi"], chi2=b["chi2"], n_values=j["n_values"], dchi2_orbit=j["dchi2_orbit"],
                       clipped=j["dropped"], clipped_gaia=j.get("dropped_gaia"), gaia_scatter=j.get("gaia_scatter"), chi2red_gaia=_red(j, "gaia"), chi2red_ps1=_red(j, "ps1"),
                       chi2red_ztf=_red(j, "ztf"), inflation=" ".join("%s %.2f" % kv for kv in (j.get("inflation") or {}).items()),
                       parallax_bias=(r.get("parallax_bias") or {}).get("mas"), parallax_bias_source=(r.get("parallax_bias") or {}).get("source"))
        if g:
            row.update(class_gaia=r.get("class_gaia"), gaia_P_lo_d=g["P_lo"], gaia_P_hi_d=g["P_hi"], gaia_fm_best=g["best"]["fm"],
                       gaia_fm_lo=g["fm_lo"], gaia_fm_hi=g["fm_hi"], gaia_chi2red=_red(g, "gaia"), scan_angle_dbic=g.get("scan_angle_dbic"))
        row["class_final"] = r.get("class_final", r.get("class_scan")); row["rv_note"] = r.get("rv_note", "")
        fin = r.get("rv") or j                               # the fit behind the final class
        if fin:                                              # an open period leaves the class "unresolved" even where every
            row.update(fm_final_lo=fin["fm_lo"], fm_final_hi=fin["fm_hi"],   # allowed orbit is too light for a black hole; no orbit, no limit
                       dark_heavy_excluded=bool(fin["fm_hi"] < Config().fm_candidate and row["class_final"] != "no orbit"))
            q = fin.get("posterior") or {}                   # its percentiles: 16, 50 and 84 of each quantity
            for k, lab in (("P_d", "P_%d_d"), ("e", "e_%d"), ("a0", "a0_%d_mas"), ("incl", "incl_%d"), ("parallax", "parallax_%d"), ("fm", "fm_%d"), ("K", "K_%d")):
                if q.get(k):
                    row.update({lab % l: v for l, v in zip(q["levels"], q[k]) if l in (16, 50, 84)})
        images = " ".join(image_positions(r)); row["positions"] = images and "images: " + images; row["image_surveys"] = images
        row.update({"floor_" + k: v for k, v in p.get("floor", {}).items()})
        v, c = r.get("rv"), r.get("rv_checks")
        if v and c:                                       # the same fit with the velocities
            b = v["best"]; a = c.get("ast", {})
            row.update(class_rv=r.get("class_rv"), rv_verdict=rv_verdict(r), rv_gain=c.get("gain"), n_rv=c["n"], rv_span_yr=round(c["span"][1] - c["span"][0], 2),
                       rv_instruments=" ".join("%s:%d" % kv for kv in c["instruments"].items()), rv_p_const=c["p_const"],
                       rv_scale=a.get("q"), rv_scale_err=a.get("q_err"), rv_K_pred=a.get("K_pred"),
                       rv_dchi2_dark=None if a.get("chi2_dark") is None else a["chi2_const"] - a["chi2_dark"],
                       rv_P_best_d=b["P_d"], rv_P_lo_d=v["P_lo"], rv_P_hi_d=v["P_hi"], rv_period_open=v["open"], rv_fm_best=b["fm"],
                       rv_fm_lo=v["fm_lo"], rv_fm_hi=v["fm_hi"], rv_K_best=b.get("K"), rv_gamma=b.get("gamma"), chi2red_rv=_red(v, "rv"),
                       rv_inflation=r.get("rv_inflation"), rv_jitter=r.get("rv_jitter"), rv_sig_median=c.get("sig_median"),
                       rv_dropped=len(r.get("rv_dropped") or []))
            k = c.get("curves") or {}                     # the same test on the transit curves, without Gaussian summaries
            if "q_best" in k:
                row.update(curve_scale=k["q_best"], curve_scale_lo=k["q_lo"], curve_scale_hi=k["q_hi"],
                           curve_dchi2_dark=k.get("dchi2_dark"), curve_p=k.get("p_perm"), curve_dchi2_best=k["dchi2_best"])
        rows.append(row)
    return pd.DataFrame(rows)


def _red(s, key):
    c = s.get("chi", {}).get(key)
    return round(c[0] / c[1], 3) if c and c[1] else None


# -- vetting -----------------------------------------------------------------------------------------

def vet_target(name, target, wd: Workdir, cfg: Config | None = None, chi2red_gaia_max=1.5, clipped_frac_max=0.15,
               gaia_tension_max=25.0, rv_scale_nsigma=3.0, scan_angle_min=10.0) -> dict:
    """Checks on one scanned target: the scan repeated without each survey, close neighbours, warning flags.

    A companion mass that rests on one survey, on a fit that removed many epochs, or on a star with a close
    neighbour is not to be trusted.  The scans use the settings of the stored fit unless ``cfg`` is given.
    Returns a flat dict; ``flags`` lists the warnings in words.
    """
    r = json.loads(wd.path(name, "result.json").read_text()); p, j = r["prep"], r["joint"]
    cfg = stored_config(r) if cfg is None else cfg
    out = dict(name=name, class_scan=r.get("class_scan")); flags = []
    present = [k for k in survey_names(cfg) if j.get("ground", {}).get(k)]
    for leave in present:
        use = ("gaia",) + tuple(k for k in present if k != leave)
        gaia, ground = load_data(name, target, wd, cfg, use=use, scale=p.get("scale"), floor=p.get("floor"), offset=p.get("offset"))
        s, _, _ = scan_with_clipping(gaia, None if ground is None or len(ground) < 5 else ground, cfg)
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
    if len(nb) and ((nb.d < cfg.crowd_radius_mas / 1000.0) & (nb.phot_g_mean_mag < tg.phot_g_mean_mag + cfg.vet_crowd_dmag)).any():
        flags.append("neighbour within %.0f arcsec less than %.0f mag fainter" % (cfg.crowd_radius_mas / 1000.0, cfg.vet_crowd_dmag))
    elif len(nb) and ((nb.d < cfg.crowd_far_radius_mas / 1000.0) & (nb.phot_g_mean_mag < tg.phot_g_mean_mag + cfg.crowd_far_dmag)).any():
        flags.append("star of similar brightness within %.0f arcsec" % (cfg.crowd_far_radius_mas / 1000.0))
    # A blend pulls the photocentre towards the neighbour by an amount that differs from survey to survey.  Fitted as
    # an orbit, that is a straight line on the sky pointing at the neighbour.  Compare the two directions.
    try:
        gaia, ground = load_fitted(name, target, wd, r, cfg)
        b = j["best"]; _, xf = OrbitModel(gaia, ground).fit(b["P_d"] / 365.25, b["e"], b["tau"])
        tt = T_REF + np.linspace(0.0, b["P_d"] / 365.25, 400)
        oe, on = orbit_offsets(tt, b["P_d"] / 365.25, b["e"], b["tau"], xf["A"], xf["B"], xf["F"], xf["G"])
        w, v = np.linalg.eigh(np.cov(np.vstack([oe - oe.mean(), on - on.mean()])))
        pa = float(np.degrees(np.arctan2(v[0, 1], v[1, 1])) % 180.0); ratio = float(np.sqrt(max(w[0], 0.0) / w[1]))
        out.update(orbit_axis_pa=round(pa, 1), orbit_axis_ratio=round(ratio, 3))
        k = (d > 0.01) & (d < cfg.crowd_radius_mas / 1000.0) & (cone.phot_g_mean_mag.to_numpy(float) < tg.phot_g_mean_mag + cfg.vet_crowd_dmag)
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
    for k, f in (j.get("inflation") or {}).items():
        out["inflation_" + k] = f
        flags.append("%s errors raised %.1f times: the best orbit does not explain their scatter" % ("Gaia" if k == "gaia" else k, f))
    if r.get("gaia") and "gaia" in j.get("chi", {}):      # do the surveys pull the fit away from what Gaia alone prefers?
        out["gaia_tension"] = round(j["chi"]["gaia"][0] - r["gaia"]["best"]["chi2"], 1)
        if out["gaia_tension"] > gaia_tension_max:
            flags.append("joint fit costs %.0f in Gaia chi2 against Gaia alone" % out["gaia_tension"])
    if frac > clipped_frac_max:
        flags.append("%d%% of ground epochs removed as outliers" % round(100 * frac))
    if j.get("dropped_gaia"):
        out["clipped_gaia"] = j["dropped_gaia"]; flags.append("%d Gaia transits left out as outliers" % j["dropped_gaia"])
    tied = (r.get("gaia") or {}).get("scan_angle_dbic")
    if tied is not None:
        out["scan_angle_dbic"] = round(tied, 1)
        if tied < scan_angle_min:
            flags.append("a signal tied to Gaia's scan angle fits its transits about as well as an orbit does (BIC difference %.0f)" % tied)
    short = [m for m in j.get("minima", []) if m["dchi2"] < cfg.dchi2 and m["P_d"] < cfg.p_grid_d <= j["best"]["P_d"]]
    if short:
        flags.append("an orbit of %.0f d fits nearly as well (chi2 %.1f higher)" % (short[0]["P_d"], short[0]["dchi2"]))
    if n_gr < 50:
        flags.append("only %d ground epochs" % n_gr)
    if j["open"]:
        flags.append("period open")
    if j["best"]["e"] >= 0.9:
        flags.append("eccentricity %.2f: such an orbit rests on the few epochs near its periastron" % j["best"]["e"])
    # positions measured on the images against catalogue positions: a class that needs one of them is not settled
    if image_positions(r):
        try:
            gaia, ground = load_data(name, target, wd, cfg, scale=p.get("scale"), floor=p.get("floor"), offset=p.get("offset"), images=())
            s, _, _ = scan_with_clipping(gaia, ground, cfg); c = classify(s, cfg)
            out.update(catalogue_class=c, catalogue_P_best_d=s.best["P_d"], catalogue_fm_best=s.best["fm"], catalogue_fm_lo=s.fm_lo,
                       catalogue_fm_hi=s.fm_hi, image_surveys=" ".join(image_positions(r)))
            if c != r.get("class_scan"):
                flags.append("class is %s with catalogue positions" % c)
        except Exception as ex:
            out["catalogue_error"] = "%s %s" % (type(ex).__name__, str(ex)[:80])
    for sv, q in (p.get("image_chi2_rel") or {}).items():
        out["image_chi2_rel_" + sv] = q
        if q > 3.0:
            flags.append("on %s images the star fits a point source %.0f times worse than stars of its flux" % (sv, q))
    # velocities: do they follow the orbit the astrometry gives, and at the amplitude of a dark companion?
    c = r.get("rv_checks")
    if c:
        a = c.get("ast", {}); q, qe = a.get("q"), a.get("q_err")
        out.update(class_rv=r.get("class_rv"), rv_verdict=rv_verdict(r), rv_gain=c.get("gain"), n_rv=c["n"], rv_scale=q, rv_scale_err=qe,
                   rv_K_pred=a.get("K_pred"), rv_p_const=c["p_const"])
        if (g := min(c.get("gain") or 0.0, c.get("gain_as_given") or 0.0)) <= -9.0:
            flags.append("no orbit fits positions and velocities together (costs %.0f in chi2)" % -g)
        if r.get("class_rv") != r.get("class_scan"):
            flags.append("class is %s with velocities" % r.get("class_rv"))
        try:                                              # Gaia and the velocities alone: no survey position, so no blend and no frame tie
            # with Gaia's transits and errors as the stored fit had them, as in the scan with velocities
            gaia, _ = load_data(name, target, wd, cfg, use=("gaia",), drop=j.get("dropped_keys"), inflate=j.get("inflation")); rv = load_rv_table(name, wd, cfg)
            if rv is not None:
                s, _, _, _ = scan_rv(gaia, None, rv, cfg, positions=j); cg = classify(s, cfg)
                out.update(gaia_rv_class=cg, gaia_rv_P_best_d=s.best["P_d"], gaia_rv_P_lo_d=s.P_lo, gaia_rv_P_hi_d=s.P_hi, gaia_rv_fm_best=s.best["fm"],
                           gaia_rv_fm_lo=s.fm_lo, gaia_rv_fm_hi=s.fm_hi, gaia_rv_open=s.open)
                v = r.get("rv") or {}                         # weaker is expected; a range that misses the joint one is not
                if v and (s.fm_hi < v["fm_lo"] or s.fm_lo > v["fm_hi"]):
                    flags.append("Gaia and velocities alone exclude the joint orbit (mass function %.2f to %.2f)" % (s.fm_lo, s.fm_hi))
        except Exception as ex:
            out["gaia_rv_error"] = "%s %s" % (type(ex).__name__, str(ex)[:80])
        if r.get("rv_dropped"):
            flags.append("%d velocities left out as outliers" % len(r["rv_dropped"]))
        if (r.get("rv_inflation") or 1.0) > 1.0:
            flags.append("velocity errors raised %.1f times: the orbit does not explain their scatter" % r["rv_inflation"])
        if r.get("rv_jitter"):
            flags.append("velocities scatter by %.1f km/s beyond their errors: a close third star, pulsation or errors set too small" % r["rv_jitter"])
        if q is not None and qe:
            if abs(q) - 1.0 > rv_scale_nsigma * qe and a["chi2_dark"] - a["chi2_free"] > 9.0:
                flags.append("velocities are %.1f times those of a dark companion on the best astrometric orbit: companion light, or another orbit" % abs(q))
            elif 1.0 - abs(q) > rv_scale_nsigma * qe and a["chi2_dark"] - a["chi2_free"] > 9.0:
                flags.append("velocities exclude the best astrometric orbit (%.2f +/- %.2f of its predicted curve)" % (abs(q), qe))
            elif qe > 0.5:
                flags.append("velocities too imprecise to test the best orbit (scale %.1f +/- %.1f)" % (q, qe))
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

    The archive has no epoch astrometry for some stars, so candidates are tried in order of match.  The star gets the
    field's files of the surveys in ``cfg``, and of the image measurements it asks for: these cover every star around
    the target.
    """
    files = ["gaia_cone.csv"] + [SURVEYS[sv][1] for sv in survey_names(cfg)] + ["meas_%s.csv.gz" % sv for sv in cfg.image_surveys]
    # iterrows can coerce a 64-bit Gaia ID to a rounded float.
    for s in pick_singles(field, target, wd, cfg, k=k).itertuples(index=False):
        name = "c%d" % int(s.source_id)
        try:
            get_epoch(int(s.source_id), wd.path(name, "epoch.csv"), tries=2)
        except IOError:
            continue
        for suf in files:
            src, dst = wd.path(field, suf), wd.path(name, suf)
            if src.exists() and not dst.exists():
                dst.unlink(missing_ok=True)               # a link to nowhere
                try:
                    os.symlink(src.name, dst)             # both files are in the work folder, and a link is read from there
                except OSError:                           # no symlink rights (usual on Windows): copy
                    shutil.copyfile(src, dst)
        return name, dict(source_id=int(s.source_id), ra=float(s.ra), dec=float(s.dec), g=float(s.phot_g_mean_mag),
                          parallax=float(s.parallax), ruwe=float(s.ruwe), field=field, dist_arcsec=float(s.dist_arcsec), cls="single")
    return None


def injection_row(name, target, wd: Workdir, cfg: Config, m2=None, period_yr=None, seed=0, m1=1.0, rv=None,
                  trial=0, trials=1, cosi=None, **rv_kw) -> dict:
    """Scan one single star, with an injected dark companion when ``m2`` is given; one summary row.

    ``rv`` = "gaia" or "followup" adds velocities of that plan (``inject.rv_plan``; ``rv_kw`` passes its settings) to the
    fit: the injected curve when a companion is injected, a constant velocity otherwise.
    """
    p = prepare(name, target, wd, cfg)
    use = ("gaia",) + survey_names(cfg) if sum(p.get("epochs", {}).values()) >= 5 else ("gaia",)
    gaia, ground = load_data(name, target, wd, cfg, use=use, scale=p.get("scale"), floor=p.get("floor"), offset=p.get("offset"))
    truth, vel = {}, None
    if m2 is not None:
        # the size of the orbit follows from the parallax that the fit will find, without the zero point of Gaia's
        gaia, ground, truth = inject_orbit(gaia, ground, m2, period_yr, float(target["parallax"]) - float(gaia.parallax_bias.iloc[0]),
                                           m1=m1, seed=seed, cosi=cosi)
        truth["cosi"] = float(np.cos(np.radians(truth["incl"])))
    if rv:
        plan = rv_plan(rv, seed=seed, **rv_kw)
        if truth:
            vel = inject_rv(plan, truth, seed=seed)
        else:
            vel = plan.assign(v=np.random.default_rng(seed + 7919).normal(0.0, plan.sig.to_numpy(float)), key=np.arange(len(plan)).astype(str))
    fit_stream = np.random.SeedSequence([seed, 917]).spawn(1)[0]
    fit_seed = int(fit_stream.generate_state(1, dtype=np.uint64)[0])
    s, dropped, ground = scan_with_clipping(gaia, ground, cfg, seed=fit_seed, rv=vel)
    b = s.best; n_gaia = sum(k.startswith("gaia:") for k in dropped)
    used = {} if ground is None else ground.groupby(["survey", "positions"]).size()
    row = dict(name=name, g=target.get("g"), parallax=target.get("parallax"), n_ground=0 if ground is None else len(ground),
               surveys=" ".join("%s%s:%d" % (sv, "_img" if kind == "images" else "", n) for (sv, kind), n in used.items()), rv_plan=rv or "none",
               inj_m2=m2, inj_period_yr=period_yr, inj_fm=truth.get("fm"), inj_a0_mas=truth.get("a0"), inj_e=truth.get("e"),
               inj_incl=truth.get("incl"), inj_cosi=truth.get("cosi"), inj_tau=truth.get("tau"),
               inj_trial=trial, inj_trials=trials if truth else 1, inj_seed=seed,
               class_scan=classify(s, cfg), dchi2_orbit=s.dchi2_orbit, P_best_d=b["P_d"], P_lo_d=s.P_lo,
               P_hi_d=s.P_hi, period_open=s.open, a0_best_mas=b["a0"], fm_best=b["fm"], fm_lo=s.fm_lo, fm_hi=s.fm_hi, clipped=len(dropped) - n_gaia, clipped_gaia=n_gaia)
    if m2 is not None:
        row["truth_in_range"] = bool(s.fm_lo <= truth["fm"] <= s.fm_hi)
        row["period_in_range"] = bool(s.P_lo <= truth["P_d"] <= s.P_hi) or bool(s.open and truth["P_d"] >= s.P_lo)
        row["m2_best"] = float(m2_from_fm(b["fm"], m1))
    return row
