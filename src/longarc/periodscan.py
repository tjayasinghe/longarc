"""Period scans: where an orbit is allowed, and how small or large its mass function can be.

Posterior chains are unreliable when Gaia covers a fraction of an orbit: they pile up at the long-period
edge of the prior.  A scan does not depend on a prior.  Chi-squared is evaluated on a grid of period,
eccentricity and phase (linear terms solved at each point), refined near the minimum, and every point
within ``dchi2`` of the best fit counts as allowed.  The quoted mass-function range also includes the
uncertainty of the linear terms at each allowed point.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import Config
from .joint import make_model, semi_amplitude
from .orbit import OrbitModel, campbell, mass_function

COLS = ["P_d", "e", "tau", "chi2", "parallax", "A", "B", "F", "G"]


@dataclass
class ScanResult:
    best: dict                 # P_d, e, tau, chi2, parallax, a0, incl, fm and the Thiele-Innes constants
    null_chi2: float           # chi-squared of the single-star fit
    dchi2_orbit: float         # gain of the orbit over the single-star fit
    n_values: int
    P_lo: float
    P_hi: float
    fm_lo: float               # lowest allowed mass function, linear-term uncertainty included
    fm_hi: float
    a0_lo: float
    a0_hi: float
    open: bool                 # allowed periods reach the upper scan limit
    chi: dict                  # chi-squared and number of values per data set at the best fit
    n_grid: int
    n_allowed: int
    curve: pd.DataFrame = field(repr=False, default=None)   # best chi-squared per grid period
    allowed: pd.DataFrame = field(repr=False, default=None)  # a sample of the allowed solutions, spread over mass function
    inflation: dict = field(default_factory=dict)            # factors applied to the errors of data sets (``set_inflation``)
    n_par: int = 0             # free parameters of the astrometric fit: linear terms, period, eccentricity, phase (0: not recorded)

    def summary(self):
        d = {k: v for k, v in self.__dict__.items() if k not in ("curve", "allowed")}
        return d


def _derived(g):
    a0, incl = campbell(g[:, 5], g[:, 6], g[:, 7], g[:, 8])
    return a0, incl, mass_function(a0, g[:, 4], g[:, 0] / 365.25)


RV_E_EXTRA = (0.93, 0.949)  # eccentricities added to the grid when the model has velocities (0.949: the scan's upper limit)
RV_ZOOM = 24                # phases tried between the grid neighbours of each row's best phase, with velocities, at e >= 0.7


def grid(mod, periods_d, e_grid, n_tau):
    """Chi-squared on a grid of period, eccentricity and phase; rows of ``COLS``.

    With velocities the surface is far narrower in phase at high eccentricity than without: the velocity curve
    is a spike at periastron that lasts a fraction (1 - e)^1.5 of the period, and a fit is only good where the
    spike falls between the right two spectra.  The phase grid is therefore denser at high eccentricity (2, 4
    and 8 times from e = 0.7, 0.85 and 0.92), and each such row is searched again between the neighbours of its
    best phase.  Without this the best fit of a period was missed at some periods and found at others, and the
    period profile came out jagged.
    """
    rv = bool(getattr(mod, "has_rv", False))
    if rv:
        e_grid = np.unique(np.append(np.asarray(e_grid, float), RV_E_EXTRA))
    out = []
    for P in np.atleast_1d(periods_d):
        for e in e_grid:
            n = n_tau * (1 if not rv or e < 0.7 else 2 if e < 0.85 else 4 if e < 0.92 else 8)
            taus = np.linspace(0.0, 1.0, n, endpoint=False)
            chi2, xf, xo, _, _ = mod.solve(P / 365.25, float(e), taus)
            out.append(np.column_stack([np.full(n, P), np.full(n, e), taus, chi2, xf[:, 4], xo]))
            if rv and e >= 0.7 and np.isfinite(chi2).any():
                k = int(np.nanargmin(chi2)); fine = (taus[k] + np.linspace(-1.0, 1.0, RV_ZOOM + 2)[1:-1] / n) % 1.0
                chi2, xf, xo, _, _ = mod.solve(P / 365.25, float(e), fine)
                out.append(np.column_stack([np.full(len(fine), P), np.full(len(fine), e), fine, chi2, xf[:, 4], xo]))
    return np.vstack(out)


def _fm_sigma(x, cov, period_yr):
    """One-sigma uncertainty of the mass function from the covariance of (parallax, A, B, F, G)."""
    p0 = np.array([x["parallax"], x["A"], x["B"], x["F"], x["G"]], float)

    def fm(p):
        return float(mass_function(campbell(p[1], p[2], p[3], p[4])[0], p[0], period_yr))

    f0, grad = fm(p0), np.zeros(5)
    for k in range(5):
        h = 1e-4 * max(abs(p0[k]), 1e-3)
        dp = np.zeros(5); dp[k] = h
        grad[k] = (fm(p0 + dp) - fm(p0 - dp)) / (2 * h)
    var = float(grad @ cov @ grad)
    return f0, np.sqrt(var) if var > 0 and np.isfinite(var) else 0.0


def scan(mod: OrbitModel, cfg: Config = Config(), refine=True, seed=0) -> ScanResult:
    """Scan one data set.  ``refine=False`` gives the coarse grid and one polish of its best point (used before
    outlier clipping)."""
    lo, hi = np.log(cfg.p_min_d), np.log(cfg.p_max_d)
    e_grid = np.asarray(cfg.e_grid, float)
    coarse_P = np.exp(np.linspace(lo, hi, cfg.n_period))
    g = grid(mod, coarse_P, e_grid, cfg.n_tau)
    curve_P = list(coarse_P)

    def clipped(th):
        return float(np.clip(th[0], lo, hi)), float(np.clip(th[1], 0.0, cfg.e_max)), float(th[2] % 1.0)

    def f(th):
        lp, e, tau = clipped(th)
        try:
            c = mod.chi2(np.exp(lp) / 365.25, e, tau)
        except Exception:
            return 1e30
        return c if np.isfinite(c) else 1e30

    def point(th):
        lp, e, tau = clipped(th)
        c, x = mod.fit(np.exp(lp) / 365.25, e, tau)
        return np.array([np.exp(lp), e, tau, c, x["parallax"], x["A"], x["B"], x["F"], x["G"]])

    def polish(i):
        """Best point reachable from grid row ``i`` by a local search in all three parameters."""
        r = minimize(f, [np.log(g[i, 0]), g[i, 1], g[i, 2]], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-3, maxiter=400))
        # the optimiser may stop outside the bounds, where the clipped objective is flat: bring it back in
        return np.array(clipped(r.x)) if r.fun < g[i, 3] else np.array([np.log(g[i, 0]), g[i, 1], g[i, 2]])

    if not refine:
        g = np.vstack([g, point(polish(int(np.nanargmin(g[:, 3]))))[None, :]])
    else:
        rng = np.random.default_rng(seed)
        for half, n in ((0.06, 25), (0.012, 17)):
            th = polish(int(np.nanargmin(g[:, 3])))
            extra_P = np.exp(np.linspace(max(lo, th[0] - half), min(hi, th[0] + half), n))
            g = np.vstack([g, grid(mod, extra_P, e_grid, cfg.n_tau), point(th)[None, :]])
            curve_P += list(extra_P)
        # With precise data the minimum is far narrower in eccentricity and phase than the grid is fine, so the
        # best grid point at a period can sit well above the true minimum there.  Each grid period is therefore
        # polished in eccentricity and phase: the curve becomes a true profile over period.
        prof = []
        for P in curve_P:
            m = np.where(g[:, 0] == P)[0]; i = m[int(np.nanargmin(g[m, 3]))]; lp = np.log(P); e0, t0 = g[i, 1], g[i, 2]
            simplex = [[e0, t0], [e0 + (0.03 if e0 < 0.9 else -0.03), t0], [e0, t0 + 0.015]]
            r = minimize(lambda v: f([lp, v[0], v[1]]), [e0, t0], method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-2, maxiter=cfg.n_profile_iter, initial_simplex=simplex))
            if r.fun < g[i, 3]:
                row = point([lp, r.x[0], r.x[1]]); row[0] = P; prof.append(row)
        if prof:
            g = np.vstack([g, np.array(prof)])
        # a cloud of points around the minimum, so that a sharp minimum is still sampled
        i = int(np.nanargmin(g[:, 3]))
        th0, c0 = np.array([np.log(g[i, 0]), g[i, 1], g[i, 2]]), g[i, 3]
        scales = []
        for k, h in enumerate((0.02, 0.02, 0.01)):
            for _ in range(30):
                step = np.zeros(3); step[k] = h
                d = 0.5 * (f(th0 + step) + f(th0 - step)) - c0
                if d > 2.0:
                    h *= 0.5
                elif d < 0.5 and h < 0.5:
                    h *= 2.0
                else:
                    break
            scales.append(h)
        cloud = th0 + rng.standard_normal((cfg.n_cloud, 3)) * np.array(scales) * 1.5
        pts = np.array([point(t) for t in cloud])
        keep = pts[:, 3] < c0 + cfg.dchi2
        if keep.sum() >= 10:
            lp = np.column_stack([np.log(pts[keep, 0]), pts[keep, 1], pts[keep, 2]])
            # phases are compared on a branch centred on the best phase, so a wrap does not inflate the spread
            lp[:, 2] = th0[2] + ((lp[:, 2] - th0[2] + 0.5) % 1.0 - 0.5)
            cov = np.cov(lp.T) * 1.5 ** 2 + 1e-14 * np.eye(3)
            more = rng.multivariate_normal(lp.mean(0), cov, size=cfg.n_cloud)
            pts = np.vstack([pts, np.array([point(t) for t in more])])
        g = np.vstack([g, pts])

    g = g[np.isfinite(g[:, 3])]
    a0, incl, fm = _derived(g)
    i = int(np.argmin(np.where(np.isfinite(fm), g[:, 3], np.inf)))
    best = dict(zip(COLS, map(float, g[i]))); best.update(a0=float(a0[i]), incl=float(incl[i]), fm=float(fm[i]))
    ok = (g[:, 3] < best["chi2"] + cfg.dchi2) & np.isfinite(fm)
    fm_lo, fm_hi = float(np.min(fm[ok])), float(np.max(fm[ok]))
    # widen by the linear-term uncertainty at the allowed points with the most extreme mass functions
    idx = np.where(ok)[0]
    order = idx[np.argsort(fm[idx])]
    for j in np.unique(np.concatenate([order[:150], order[-150:]])):
        try:
            c, x, cov = mod.fit(g[j, 0] / 365.25, g[j, 1], g[j, 2], cov=True)
            f0, s = _fm_sigma(x, cov, g[j, 0] / 365.25)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError):   # a singular point; nothing else is hidden
            continue
        k = np.sqrt(max(cfg.dchi2 - (g[j, 3] - best["chi2"]), 0.0))
        if np.isfinite(f0) and np.isfinite(s):
            fm_lo, fm_hi = min(fm_lo, max(f0 - k * s, 0.0)), max(fm_hi, f0 + k * s)

    df = pd.DataFrame(g, columns=COLS).assign(a0=a0, incl=incl, fm=fm, ok=ok)
    on_grid = df[df.P_d.isin(curve_P)]
    curve = on_grid.loc[on_grid.groupby("P_d").chi2.idxmin()].sort_values("P_d").reset_index(drop=True)
    al = on_grid[on_grid.ok].groupby("P_d").fm.agg(["min", "max", "size"])
    curve["fm_allowed_min"] = curve.P_d.map(al["min"]); curve["fm_allowed_max"] = curve.P_d.map(al["max"])
    curve["n_allowed"] = curve.P_d.map(al["size"]).fillna(0).astype(int)
    P_hi = float(g[ok, 0].max())
    # a sample of the allowed solutions for forecasts: evenly spread in rank of mass function, best fit included
    al_idx = np.where(ok)[0][np.argsort(fm[ok])]
    if len(al_idx) > cfg.n_allowed_keep:
        al_idx = al_idx[np.unique(np.round(np.linspace(0, len(al_idx) - 1, cfg.n_allowed_keep)).astype(int))]
    allowed = df.iloc[np.unique(np.append(al_idx, i))].drop(columns="ok").assign(dchi2=lambda d: d.chi2 - best["chi2"]).reset_index(drop=True)
    with np.errstate(all="ignore"):
        allowed["K"] = [float(semi_amplitude(r.P_d / 365.25, r.e, dict(A=r.A, B=r.B, F=r.F, G=r.G, parallax=r.parallax)))
                        for r in allowed.itertuples()]
    best["K"] = float(semi_amplitude(best["P_d"] / 365.25, best["e"], best)) if best["parallax"] > 0 else float("nan")
    if getattr(mod, "has_rv", False):
        _, xb = mod.fit(best["P_d"] / 365.25, best["e"], best["tau"])
        best.update(gamma=float(xb["gamma"]), rv_sign=float(xb["rv_sign"]))
    return ScanResult(best=best, null_chi2=float(mod.null_chi2), dchi2_orbit=float(mod.null_chi2 - best["chi2"]),
                      n_values=int(mod.n + getattr(mod, "n_rv", 0)), P_lo=float(g[ok, 0].min()), P_hi=P_hi, fm_lo=fm_lo, fm_hi=fm_hi,
                      a0_lo=float(a0[ok].min()), a0_hi=float(a0[ok].max()), open=bool(P_hi >= 0.95 * cfg.p_max_d),
                      chi=mod.chi2_by_set(best["P_d"] / 365.25, best["e"], best["tau"]),
                      n_grid=int(len(g)), n_allowed=int(ok.sum()), curve=curve.drop(columns="ok"), allowed=allowed,
                      n_par=int(len(mod.names) + 3))


def _excess(chi2, n, n_par, cfg: Config):
    """Error factor that brings ``chi2`` of ``n`` values to its expectation, or None when chance explains it."""
    from scipy.stats import chi2 as chi2_dist
    dof = n - n_par
    if not cfg.set_inflate_p or n < cfg.set_inflate_min_points or dof < 5 or chi2_dist.sf(chi2, dof) >= cfg.set_inflate_p:
        return None
    return float(min(np.sqrt(chi2 / dof), cfg.set_inflate_max))


def set_inflation(gaia, ground, cfg: Config = Config()) -> dict:
    """Factors by which the errors of each astrometric data set must grow for the best orbit to explain its scatter.

    Quoted errors that are too small make the allowed ranges too narrow: single stars with an injected orbit, whose
    Gaia transits scatter 1.5 times their errors, had the true orbit outside the allowed range in most trials.
    Gaia is judged against its own best orbit (a coarse scan of Gaia alone), so that a disagreement with the
    ground surveys cannot pass as Gaia noise; each ground survey against the best joint orbit, with Gaia's errors
    already raised.  Only an excess that chance gives less often than ``cfg.set_inflate_p`` counts, and errors
    are never lowered.  Returns ``{set: factor}`` for the sets that need one.
    """
    out = {}
    if not cfg.set_inflate_p:
        return out
    if gaia is not None and len(gaia):
        mg = OrbitModel(gaia, None); c, n = scan(mg, cfg, refine=False).chi["gaia"]
        f = _excess(c, n, len(mg.fixed_names) + 7, cfg)    # linear terms, and period, eccentricity and phase
        if f:
            out["gaia"] = f
    if ground is not None and len(ground):
        mod = OrbitModel(*apply_inflation(gaia, ground, out))
        for k, (c, n) in scan(mod, cfg, refine=False).chi.items():
            f = None if k == "gaia" else _excess(c, n, 0, cfg)   # the orbit is set by Gaia: no terms are charged to a survey
            if f:
                out[k] = f
    return out


def apply_inflation(gaia, ground, inflation):
    """Copies of the two tables with the errors of the sets named in ``inflation`` multiplied by their factors."""
    inflation = inflation or {}
    if gaia is not None and inflation.get("gaia"):
        gaia = gaia.assign(sig=gaia.sig * inflation["gaia"])
    if ground is not None and len(ground) and any(k != "gaia" for k in inflation):
        f = ground.survey.astype(str).map(lambda k: inflation.get(k, 1.0)).to_numpy(float)
        ground = ground.assign(sig=ground.sig * f)        # the seasonal floor is part of sig and grows with it
    return gaia, ground


def scan_with_clipping(gaia, ground, cfg: Config = Config(), seed=0, rv=None):
    """Coarse scan, removal of ground epochs beyond ``clip_sigma`` of the best fit, error check, then the full scan.

    Epochs are clipped against the astrometric fit alone, so velocities (``rv``, the table of
    ``joint.prepare_rv``) cannot decide which positions are kept; they enter the full scan only.  Velocities are
    not clipped here: the few far from the best joint orbit are dealt with in ``pipeline.scan_rv``.  After clipping, the errors
    of a data set that the best orbit does not explain are raised (``set_inflation``; the factors are in the
    result's ``inflation``).
    Returns the scan result, the list of removed epochs as ``survey:key`` and the ground table without them (its
    errors as given: ``apply_inflation`` gives the tables the scan used).
    """
    dropped = []
    if ground is not None and len(ground) and cfg.clip_sigma:
        mod = OrbitModel(gaia, ground)
        first = scan(mod, cfg, refine=False)
        r = mod.residuals(first.best["P_d"] / 365.25, first.best["e"], first.best["tau"])
        n, n0 = len(ground), mod.n - 2 * len(ground)
        bad = (np.abs(r[n0:n0 + n]) > cfg.clip_sigma) | (np.abs(r[n0 + n:]) > cfg.clip_sigma)
        if bad.any() and (~bad).sum() >= 5:
            dropped = list((ground["survey"].astype(str) + ":" + ground["key"].astype(str))[bad])
            ground = ground[~bad].reset_index(drop=True)
    infl = set_inflation(gaia, ground, cfg)
    s = scan(make_model(*apply_inflation(gaia, ground, infl), rv), cfg, seed=seed); s.inflation = infl
    return s, dropped, ground


def too_few_data(s: ScanResult | dict, cfg: Config = Config()) -> str | None:
    """Why a scan has too few positions to be classed, or None when it has enough.

    An orbit fit to Gaia alone has 12 free parameters.  With fewer values than that the linear solve is
    singular: 9 transits of one star gave a chi-squared of -660 and a mass function of 1e13 Msun, which passed
    as a candidate.  A fit is classed only if its astrometric values exceed its free parameters by at least
    ``cfg.min_dof``.  Velocities are not counted: they fix period, eccentricity and phase, not the nine linear
    terms.  A result saved before the parameter count was recorded (``n_par`` absent) is not judged.
    """
    d = s.summary() if isinstance(s, ScanResult) else s
    n_par = int(d.get("n_par") or 0)
    if not n_par:
        return None
    n_ast = int(d["n_values"]) - int((d.get("chi") or {}).get("rv", (0, 0))[1])
    if n_ast - n_par < cfg.min_dof:
        return "too few data: %d astrometric values for %d free parameters" % (n_ast, n_par)
    return None


def classify(s: ScanResult | dict, cfg: Config = Config()) -> str:
    """Class from a scan alone: ``candidate``, ``possible``, ``ordinary``, ``unresolved`` or ``no orbit``.

    no orbit    the orbit gains less than ``min_dchi2_orbit`` over a single star, or the fit has too few
                values to say (``too_few_data``)
    candidate   the lowest allowed mass function is at least ``fm_candidate`` (vetting still to come)
    possible    only the best fit is at least ``fm_possible``
    unresolved  the best fit is below that but the allowed periods reach the scan limit
    ordinary    below that, with a bounded period
    """
    d = s.summary() if isinstance(s, ScanResult) else s
    if too_few_data(d, cfg) or d["dchi2_orbit"] < cfg.min_dchi2_orbit:
        return "no orbit"
    if d["fm_lo"] >= cfg.fm_candidate:
        return "candidate"
    if d["best"]["fm"] >= cfg.fm_possible:
        return "possible"
    return "unresolved" if d["open"] else "ordinary"
