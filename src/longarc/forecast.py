"""What a new spectrum would show: the velocity each allowed orbit predicts, heavy companions against light ones.

A scan leaves a set of allowed orbits.  Where the period is open that set holds long orbits with a heavy
companion and shorter ones with a light companion, and astrometry cannot choose.  Their velocity curves differ.
This module takes the allowed solutions a scan kept (``<name>_allowed.csv``, or ``<name>_allowed_rv.csv`` when
velocities were fitted) and gives, for each family, the velocity change a spectrum taken now would show against
the mean Gaia RVS velocity, and the change over the next one and two years.  If the two families do not
overlap, one or two spectra settle the star.

Astrometry does not fix the sign of the velocity curve, so absolute changes are compared, and two orbits count
as told apart only if they differ for either sign.  That holds for a fit with velocities too: the allowed
solutions are stored without the sign the velocities chose, so those forecasts are on the cautious side.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import Config
from .joint import rv_curve
from .workdir import Workdir

GAIA_RVS_WINDOW = (2014.56, 2020.05)        # Julian years covered by Gaia DR4


def now_jyear():
    return 1970.0 + time.time() / (365.25 * 86400.0)


def _range(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [float(v.min()), float(v.max())] if len(v) else [None, None]


def _separated(U, V, Cinv, limit=11.83):
    """Share of the pairs (row of U, row of V) that differ by more than ``limit`` in chi-squared, for either sign of
    one of them (the node is unknown without velocities, and a pair that differs only by sign cannot be told apart)."""
    if not len(U) or not len(V):
        return None
    d = lambda s: np.einsum("ijk,kl,ijl->ij", U[:, None, :] - s * V[None, :, :], Cinv, U[:, None, :] - s * V[None, :, :])
    return float(np.mean(np.minimum(d(1.0), d(-1.0)) > limit))


def forecast_target(name, wd: Workdir, cfg: Config = Config(), now=None, horizons=(1.0, 2.0), sig_new=1.0) -> dict:
    """Velocity predictions of the allowed orbits of one scanned target; a flat dict (one table row).

    ``dv_gaia_*`` is |v(now) - mean v over the Gaia RVS transits|, ``dv<h>_*`` is |v(now + h yr) - v(now)|, each as
    the range over the heavy (mass function at least ``cfg.fm_candidate``) and the light allowed solutions.
    ``gap_*`` is the distance between the two ranges (negative when they overlap).

    The ranges of many orbits usually overlap even where most single orbits differ, so two shares say what new
    spectra would do.  For spectra now and after each of ``horizons`` years, each with error ``sig_new`` km/s:
    ``detect`` is the share of allowed orbits whose velocity changes are found at 3 sigma, and ``decide`` the
    share of (heavy, light) pairs of allowed orbits that those changes tell apart at 3 sigma.  Only velocity
    differences between the new spectra are used, so neither needs Gaia's velocities or a zero point.
    """
    now = now_jyear() if now is None else float(now)
    f = wd.path(name, "allowed_rv.csv"); with_rv = f.exists()
    if not with_rv:
        f = wd.path(name, "allowed.csv")
    if not f.exists():
        return dict(name=name, status="no scan")
    a = pd.read_csv(f); a = a[(a.parallax > 0) & np.isfinite(a.fm) & np.isfinite(a.A)].reset_index(drop=True)
    out = dict(name=name, status="ok", used_velocities=with_rv, now=round(now, 3), n_allowed=len(a))
    if not len(a):
        return dict(out, status="no allowed solution with a positive parallax")
    tg = np.linspace(*GAIA_RVS_WINDOW, 40)
    rvf = wd.path(name, "rv.csv")
    if rvf.exists():
        r = pd.read_csv(rvf); tr = pd.to_numeric(r.t, errors="coerce").to_numpy(float)[(r.inst == "gaia_rvs").to_numpy()]
        if np.isfinite(tr).sum() >= 5:
            tg = tr[np.isfinite(tr)]
    times = np.concatenate([[now], now + np.asarray(horizons, float), tg])
    rows, diffs = [], []
    for s in a.itertuples():
        x = dict(A=s.A, B=s.B, F=s.F, G=s.G, parallax=s.parallax)
        v = rv_curve(times, s.P_d / 365.25, s.e, s.tau, x)
        rows.append([abs(v[0] - v[1 + len(horizons):].mean())] + [abs(v[1 + k] - v[0]) for k in range(len(horizons))])
        diffs.append([v[1 + k] - v[0] for k in range(len(horizons))])
    d = np.array(rows); U = np.array(diffs); heavy = (a.fm >= cfg.fm_candidate).to_numpy()
    nh = len(horizons); Cinv = np.linalg.inv(sig_new ** 2 * (np.eye(nh) + np.ones((nh, nh))))      # differences share the first spectrum
    limit = {1: 9.0, 2: 11.83, 3: 14.16}.get(nh, 9.0 + 2.6 * (nh - 1))                             # 3 sigma for nh numbers
    out.update(sig_new=sig_new, detect=float(np.mean(np.einsum("ik,kl,il->i", U, Cinv, U) > limit)),
               decide=_separated(U[heavy], U[~heavy], Cinv, limit))
    out.update(n_heavy=int(heavy.sum()), n_light=int((~heavy).sum()), K_heavy=_range(a.K[heavy]), K_light=_range(a.K[~heavy]),
               P_heavy_d=_range(a.P_d[heavy]), P_light_d=_range(a.P_d[~heavy]))
    for k, label in enumerate(["dv_gaia"] + ["dv%g" % h for h in horizons]):
        hv, lv = _range(d[heavy, k]), _range(d[~heavy, k])
        out[label + "_heavy"], out[label + "_light"] = hv, lv
        out["gap_" + label] = None if hv[0] is None or lv[0] is None else float(max(hv[0] - lv[1], lv[0] - hv[1]))
    return out


def forecast_table(targets: dict, wd: Workdir, cfg: Config = Config(), names=None, now=None, sig_new=1.0) -> pd.DataFrame:
    """``forecast_target`` for every scanned target, ranges written as ``lo-hi`` strings for reading."""
    rows = []
    for n in (names or targets):
        r = forecast_target(n, wd, cfg, now=now, sig_new=sig_new)
        rows.append({k: ("%.1f to %.1f" % tuple(v) if isinstance(v, list) and v[0] is not None else "" if isinstance(v, list) else v)
                     for k, v in r.items()})
    return pd.DataFrame(rows)
