"""One figure per target: the orbit on the sky against time, the period scan, and the velocities.

Needs matplotlib (``pip install longarc[plots]``).  Colours follow the data set throughout: blue is Gaia, orange
is the ground surveys, green is the radial velocities; the model is black and the allowed orbits are grey.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import Config
from .forecast import now_jyear
from .joint import JointModel, rv_curve
from .orbit import T_REF, OrbitModel, orbit_offsets
from .workdir import Workdir

BLUE, ORANGE, GREEN, INK, MUTED, GRID, BAND = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6", "#d9d9d9"
MARKERS = {"sdss": "s", "ps1": "o", "ztf": "^", "ptf": "D", "nsc": "v", "tmass": "P", "urat1": "X", "ucac4": "*"}
LABELS = {"sdss": "SDSS", "ps1": "Pan-STARRS1", "ztf": "ZTF", "ptf": "PTF", "nsc": "DECam", "tmass": "2MASS", "urat1": "URAT1", "ucac4": "UCAC4"}
RV_LABELS = {"gaia_rvs": "Gaia RVS", "lamost_lrs": "LAMOST", "lamost_mrs": "LAMOST MRS", "apogee": "APOGEE", "boss": "BOSS", "galah": "GALAH",
             "desi": "DESI", "segue": "SEGUE", "rave": "RAVE", "ges": "Gaia-ESO", "user": "own spectra"}


def _wmean(v, sig):
    w = 1.0 / np.asarray(sig, float) ** 2
    return float(np.sum(w * v) / w.sum()), float(w.sum() ** -0.5)


def _limits(curve, points, pad=0.08):
    """Axis limits that hold the model curve and every point with a usable error bar: one season with an error ten
    times the rest must not flatten the panel."""
    lo, hi = float(np.nanmin(curve)), float(np.nanmax(curve))
    pts = np.concatenate([np.asarray(q, float).reshape(-1, 3) for q in points]) if points else np.empty((0, 3))
    if len(pts):
        keep = pts[:, 2] <= 4.0 * np.median(pts[:, 2])
        lo = min(lo, float((pts[keep, 1] - pts[keep, 2]).min())); hi = max(hi, float((pts[keep, 1] + pts[keep, 2]).max()))
    d = pad * (hi - lo or 1.0)
    return lo - d, hi + d


def gaia_chunks(gaia, mod: OrbitModel, x, P, e, tau, n_chunks=8):
    """Two-dimensional Gaia positions from groups of transits: the offset from the model orbit that the along-scan
    residuals of a group give, added back to the model.  Rows: t, east, north, sig_east, sig_north."""
    th = np.radians(gaia.theta.to_numpy(float)); ca, cd = np.sin(th), np.cos(th); t = gaia.t.to_numpy(float)
    oe, on = orbit_offsets(t, P, e, tau, x["A"], x["B"], x["F"], x["G"])
    n = len(gaia); res = mod.residuals(P, e, tau)[:n] * gaia.sig.to_numpy(float)       # along-scan, mas
    rows = []
    for idx in np.array_split(np.argsort(t), n_chunks):
        if len(idx) < 3:
            continue
        M = np.column_stack([ca[idx], cd[idx]]) / gaia.sig.to_numpy(float)[idx, None]
        N = M.T @ M
        if np.linalg.cond(N) > 1e6:
            continue
        C = np.linalg.inv(N); d = C @ (M.T @ (res[idx] / gaia.sig.to_numpy(float)[idx]))
        rows.append((t[idx].mean(), oe[idx].mean() + d[0], on[idx].mean() + d[1], np.sqrt(C[0, 0]), np.sqrt(C[1, 1])))
    return np.array(rows)


def fitted_model(name, target, wd: Workdir, cfg: Config | None = None) -> dict:
    """What a figure of one scanned target starts from: the stored fit, the tables it used and the model at its best orbit.

    Keys: ``result``, ``cfg`` (the stored settings unless given), ``fit`` (the scan with velocities where there is one),
    ``orbit`` (period in years, eccentricity, phase), ``gaia``, ``ground``, ``rv``, ``mod`` and the linear terms ``x``.
    """
    from .pipeline import load_fitted, load_rv_table, rv_as_fitted, stored_config
    r = json.loads(wd.path(name, "result.json").read_text()); cfg = stored_config(r) if cfg is None else cfg
    fit = r.get("rv") or r["joint"]; b = fit["best"]; orbit = b["P_d"] / 365.25, b["e"], b["tau"]
    gaia, ground = load_fitted(name, target, wd, r, cfg)
    rv = rv_as_fitted(load_rv_table(name, wd, cfg), r) if r.get("rv") else None
    mod = JointModel(gaia, ground, rv)
    return dict(result=r, cfg=cfg, fit=fit, orbit=orbit, gaia=gaia, ground=ground, rv=rv, mod=mod, x=mod.fit(*orbit)[1])


def plot_target(name, target, wd: Workdir, cfg: Config | None = None, out=None, title=None, horizon_yr=3.0):
    """Draw the figure for one scanned target and save it; returns the path.

    It shows the data and settings of the stored fit unless ``cfg`` is given.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = fitted_model(name, target, wd, cfg); r, cfg, fit, gaia, ground, rv, mod, x = (s[k] for k in ("result", "cfg", "fit", "gaia", "ground", "rv", "mod", "x"))
    b = fit["best"]; P, e, tau = s["orbit"]; now = now_jyear()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False})
    fig, m = plt.subplot_mosaic([["key", "key"], ["a", "b"], ["c", "d"]], figsize=(11, 7.7), height_ratios=[0.09, 1, 1], constrained_layout=True)
    ax = np.array([[m["a"], m["b"]], [m["c"], m["d"]]]); m["key"].axis("off")
    t0 = min(gaia.t.min(), ground.t.min() if ground is not None else 9e9, rv.t.min() if rv is not None else 9e9) - 0.5
    tt = np.linspace(t0, now + horizon_yr, 800)
    oe, on = orbit_offsets(tt, P, e, tau, x["A"], x["B"], x["F"], x["G"])
    gc = gaia_chunks(gaia, mod, x, P, e, tau)
    for k, (a, curve, lab) in enumerate(((ax[0, 0], oe, "East offset (mas)"), (ax[0, 1], on, "North offset (mas)"))):
        a.plot(tt, curve, color=INK, lw=1.6, zorder=3, label="best-fit orbit"); shown = []
        if len(gc):
            a.errorbar(gc[:, 0], gc[:, 1 + k], yerr=gc[:, 3 + k], fmt="o", ms=5, color=BLUE, mec="white", mew=0.8, elinewidth=1, zorder=5,
                       label="Gaia (groups of transits)")
            shown.append(gc[:, [0, 1 + k, 3 + k]])
        if ground is not None:
            dt = ground.t.to_numpy(float) - T_REF
            kap = np.array([x.get("kappa_" + str(bd), 0.0) for bd in ground.band])
            off = np.array([x.get(("off_x_" if k == 0 else "off_y_") + str(sv), 0.0) for sv in ground.survey])   # fitted survey offset
            if k == 0:
                res = ground.x - (x["dra0"] + x["pmra"] * dt + x["parallax"] * ground.pa + kap * ground.zx + off)
            else:
                res = ground.y - (x["ddec0"] + x["pmdec"] * dt + x["parallax"] * ground.pd + kap * ground.zy + off)
            for sv, g in ground.assign(res=res, yr=np.floor(ground.t)).groupby("survey"):
                pts = np.array([(gg.t.mean(),) + _wmean(gg.res, gg.sig) for _, gg in g.groupby("yr")])
                img = "positions" in g and (g.positions == "images").all()
                a.errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=MARKERS.get(sv, "o"), ms=5.5, color=ORANGE, mec="white", mew=0.8,
                           elinewidth=1, zorder=4, label=LABELS.get(sv, sv) + (", from images" if img else "") + " (yearly means)")
                shown.append(pts)
        a.set_ylim(*_limits(curve, shown)); a.axvline(now, color=MUTED, lw=0.8, ls=":"); a.set_xlabel("Year"); a.set_ylabel(lab)
        if k == 0:                                         # one legend for both sky panels, outside the data
            hl = a.get_legend_handles_labels()             # at most three to a row, so a long key cannot squeeze the panels
            m["key"].legend(*hl, loc="center left", ncols=min(3, len(hl[0])), fontsize=8, handlelength=1.6, columnspacing=1.4,
                            borderaxespad=0)
        a.set_title("abcd"[k] + ". " + lab.split(" (")[0] + " after position, proper motion, parallax and refraction", loc="left", fontsize=9, color=INK)

    from matplotlib.ticker import MaxNLocator, NullFormatter
    for a in (ax[0, 0], ax[0, 1], ax[1, 1]):               # whole years on the time axes
        a.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    a = ax[1, 0]                                           # period scan
    curves = [("scan_gaia.csv", "Gaia alone", BLUE, "--"), ("scan.csv", "Gaia + surveys", ORANGE, "-"), ("scan_rv.csv", "+ velocities", GREEN, "-")]
    top, first = 60.0, np.inf
    for fn, lab, col, ls in curves:
        f = wd.path(name, fn)
        if f.exists():
            c = pd.read_csv(f); y = c.chi2 - c.chi2.min(); first = min(first, float(c.P_d[y < top].min()))
            a.plot(c.P_d / 365.25, y, color=col, lw=1.8, ls=ls, label=lab)
    a.axhline(cfg.dchi2, color=MUTED, lw=0.9, ls=":", label="limit of allowed fits")
    # short periods are shown only where an orbit there comes into the panel
    lo = min(cfg.p_grid_d, 0.8 * first) / 365.25; hi = cfg.p_max_d / 365.25
    ticks = [k for k in ([3, 5, 10, 20, 30, 50] if lo > 1 else [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]) if lo <= k <= hi]
    a.set_xscale("log"); a.set_xlim(lo * 0.93, hi * 1.07); a.set_ylim(0, top); a.set_xlabel("Trial period (yr)"); a.set_ylabel("Chi-squared above best fit")
    a.set_xticks(ticks); a.set_xticklabels(["%g" % k for k in ticks])
    a.xaxis.set_minor_formatter(NullFormatter()); a.legend(loc="upper right", fontsize=8)
    a.set_title("c. Period scan", loc="left", fontsize=9, color=INK)

    a = ax[1, 1]                                           # velocities
    al = wd.path(name, "allowed_rv.csv" if r.get("rv") else "allowed.csv")
    gam = b.get("gamma", 0.0) or 0.0; env = []
    if al.exists():
        A = pd.read_csv(al); A = A[(A.parallax > 0) & np.isfinite(A.A)]
        for s in A.itertuples():
            xs = dict(A=s.A, B=s.B, F=s.F, G=s.G, parallax=s.parallax)
            if rv is not None:
                try:
                    _, xj = mod.fit(s.P_d / 365.25, s.e, s.tau); env.append(xj["gamma"] + rv_curve(tt, s.P_d / 365.25, s.e, s.tau, xj, sign=xj["rv_sign"]))
                except Exception:
                    pass
            else:
                v = rv_curve(tt, s.P_d / 365.25, s.e, s.tau, xs); env += [v, -v]
        env = np.array(env)
        if len(env):
            a.fill_between(tt, np.nanmin(env, 0), np.nanmax(env, 0), color=BAND, lw=0, zorder=1, label="allowed orbits")
    best = gam + rv_curve(tt, P, e, tau, x, sign=x.get("rv_sign", 1.0)); shown = []
    a.plot(tt, best, color=INK, lw=1.6, zorder=3, label="best fit")
    if rv is not None:
        for inst, g in rv.groupby("inst"):
            if len(g) > 12:                                # many noisy transits: show half-year means
                pts = np.array([(gg.t.mean(),) + _wmean(gg.v, gg.sig) for _, gg in g.groupby(np.floor(2 * g.t))])
            else:
                pts = g[["t", "v", "sig"]].to_numpy(float)
            a.errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt="o" if inst == "gaia_rvs" else "s", ms=5.5, color=GREEN, mec="white",
                       mew=0.8, elinewidth=1, zorder=5, label=RV_LABELS.get(inst, inst) + (" (half-year means)" if len(g) > 12 else ""))
            shown.append(pts)
        a.set_ylabel("Radial velocity (km/s)")
        a.set_title("d. Radial velocity of the visible star, with the dark-companion orbit", loc="left", fontsize=9, color=INK)
    else:
        a.set_ylabel("Velocity about the mean (km/s)")
        a.set_title("d. Predicted velocity for a dark companion (sign unknown)", loc="left", fontsize=9, color=INK)
    lo, hi = _limits(best if not len(env) else np.concatenate([best, np.nanmin(env, 0), np.nanmax(env, 0)]), shown)
    a.set_ylim(lo, hi + 0.2 * (hi - lo))                   # room above for the legend
    a.axvline(now, color=MUTED, lw=0.8, ls=":"); a.text(now, 0.0, " today", transform=a.get_xaxis_transform(), va="bottom", fontsize=8, color=MUTED)
    a.set_xlabel("Year"); a.legend(loc="upper left", fontsize=7.5, ncols=4, handlelength=1.6, columnspacing=1.2)
    fig.suptitle(title or "%s (Gaia DR4 %s): %s; period %.0f d, mass function %.2f (%.2f to %.2f) Msun" % (
        name, target["source_id"], r.get("class_final", r.get("class_scan")), b["P_d"], b["fm"], fit["fm_lo"], fit["fm_hi"]),
        fontsize=10, color=INK, x=0.01, ha="left")
    out = out or wd.path(name, "orbit.png")
    fig.savefig(out, dpi=140, facecolor="white"); plt.close(fig)
    return out
