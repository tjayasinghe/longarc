"""Period scans: where an orbit is allowed, and how small or large its mass function can be.

Every orbit within ``dchi2`` of the best fit counts as allowed.  That does not depend on a prior, which matters where
Gaia covers a fraction of an orbit: a posterior then piles up at the long-period edge of its prior.  The quoted
mass-function range also includes the uncertainty of the linear terms at each allowed orbit.  Percentiles under the
prior of the OpenOrbit catalogue are given besides (``ScanResult.posterior``); they mean something where the allowed
periods are closed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .config import Config
from .joint import make_model, semi_amplitude
from .orbit import ORBIT, OrbitModel, campbell, mass_function
from .search import COLUMNS as COLS
from .search import Surface, coordinates, descend_from, dips, elements, explore, kernels, period_grid, search, surface, with_limits

LEVELS = (2.5, 16.0, 50.0, 84.0, 97.5)      # percentiles given for each quantity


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
    n_grid: int                # orbits evaluated, and those of them within ``dchi2`` of the best
    n_allowed: int
    curve: pd.DataFrame = field(repr=False, default=None)   # the best orbit at each of a row of periods
    allowed: pd.DataFrame = field(repr=False, default=None)  # a sample of the allowed solutions, spread over mass function
    inflation: dict = field(default_factory=dict)            # factors applied to the errors of data sets (``set_inflation``)
    n_par: int = 0             # free parameters of the astrometric fit: linear terms, period, eccentricity, phase (0: not recorded)
    minima: list = field(default_factory=list)               # the separate minima of chi-squared, best first
    posterior: dict = field(default_factory=dict)            # percentiles (``levels``) of each quantity, and the effective number of samples
    searched: list = field(default_factory=list)             # the shortest and longest period looked for, in days
    without_rv: dict = field(default_factory=dict)           # with velocities: the best orbit of the positions alone, and its gain
    gaia_scatter: float | None = None                        # of Gaia's transits about their own best orbit, in units of their errors (``scatter``)
    scan_angle_dbic: float | None = None                     # how far the orbit beats a signal tied to the scan angle (``scan_angle_test``)

    def summary(self):
        d = {k: v for k, v in self.__dict__.items() if k not in ("curve", "allowed")}
        return d


def _derived(g):
    a0, incl = campbell(g[:, 5], g[:, 6], g[:, 7], g[:, 8])
    return a0, incl, mass_function(a0, g[:, 4], g[:, 0] / 365.25)


RV_E_EXTRA = (0.93, 0.949)  # eccentricities added to the grid when the model has velocities


def grid_starts(sf: Surface, periods_d, cfg: Config, limit, n_best=8):
    """The most promising eccentricities and phases at each period, from a grid: rows of (index of the period, eccentricity, phase).

    With velocities the surface is far narrower in phase at high eccentricity than without: the velocity curve
    is a spike at periastron that lasts a fraction (1 - e)^1.5 of the period, and a fit is only good where the
    spike falls between the right two spectra.  The phase grid is therefore denser at high eccentricity (2, 4
    and 8 times from e = 0.7, 0.85 and 0.92).  Without this the best fit of a period was missed at some periods and
    found at others, and the period profile came out jagged.  The joint fit is left out where positions and velocities, each
    fitted on its own, already give a chi-squared above ``limit``.
    """
    rv, out = sf.has_rv, [[] for _ in periods_d]
    for e in np.unique(np.append(np.asarray(cfg.e_grid, float), RV_E_EXTRA if rv else ())):
        n = 1 if e == 0 else cfg.n_tau * (1 if not rv or e < 0.7 else 2 if e < 0.85 else 4 if e < 0.92 else 8)
        c = sf.eccentric(periods_d, e, n)
        if rv:
            i, j = np.where(c < limit); c = c + sf.mod.rv_c0; c[i, j] = sf.quick(periods_d[i] / 365.25, e, j / n)
        for i, row in enumerate(c):
            out[i] += [(row[k % n], i, e, (k % n) / n) for k in dips(np.append(row, row[0]))[:2]]
    return np.array([v[1:] for row in out for v in sorted(row)[:n_best]])


def profile(sf: Surface, periods_d, starts, cfg: Config):
    """The best orbit at each period: rows of ``COLS``, by least squares in eccentricity and phase.

    ``starts`` are rows of (index of the period, eccentricity, phase); each period is then tried again from the
    orbits found at its two neighbours, with the same time of periastron.
    """
    P = np.asarray(periods_d, float); n = len(P); best = np.full((n, 3), np.nan); chi2 = np.full(n, np.inf)

    def fit(i, e, tau):
        th, c, _ = sf.descend(coordinates(P[i], e, tau), cfg.p_min_d, cfg.p_max_d, cfg.e_max, n_iter=cfg.n_profile_iter, hold_period=True)
        for k in np.argsort(c)[::-1]:                     # the lowest of each period is written last
            if c[k] < chi2[i[k]]:
                chi2[i[k]], best[i[k]] = c[k], th[k]

    fit(starts[:, 0].astype(int), starts[:, 1], starts[:, 2])
    for _ in range(2):
        k = np.where(np.isfinite(chi2))[0]; order = k[np.argsort(P[k])]
        to, frm = np.concatenate([order[1:], order[:-1]]), np.concatenate([order[:-1], order[1:]])
        _, e, tau = elements(best[frm])
        if len(to):
            fit(to, e, tau * P[frm] / P[to])
    ok = np.isfinite(chi2); _, e, tau = elements(best[ok]); r = sf.at(P[ok] / 365.25, e, tau); r[:, 0] = P[ok]
    return r


def mass_range(sf: Surface, g, floor, cfg: Config, seed=0, rounds=12, n=400):
    """The lowest and highest mass function among the orbits within ``dchi2`` of ``floor``, linear terms included.

    ``g`` holds rows of ``COLS`` and the mass function, spread over the allowed orbits.  About those that give the lowest and
    the highest values more orbits are drawn, and again about the new extremes; ten different places are followed at each end,
    since the value can peak in more than one.  Returns the two values and the allowed orbits that were added.
    """
    rng = np.random.default_rng([seed, 2]); lo, hi = np.log(cfg.p_min_d / 365.25), np.log(cfg.p_max_d / 365.25)

    b = g[np.argmin(g[:, 3])]; floor = max(floor, float(sf.at(b[0] / 365.25, b[1], b[2])[0, 3]))      # rounding can raise the same orbit a little
    j = np.argsort(g[:, 9]); j = j if len(j) <= 2000 else np.concatenate([j[:1000], j[-1000:]])      # column 9: mass function
    limit = floor + cfg.dchi2; r, x = sf.masses(g[j, 0] / 365.25, g[j, 1], g[j, 2], limit); new = []
    for k in range(rounds):
        z = coordinates(*r[:, :3].T); cell = np.unique(np.round(z / 0.3), axis=0, return_inverse=True)[1].ravel(); near = []
        for order in (np.argsort(x[:, 0]), np.argsort(-x[:, 1])):      # the best orbit in each cell, and the best ten of those
            near.append(order[np.sort(np.unique(cell[order], return_index=True)[1])[:10]])
        centre = z[np.unique(np.concatenate(near))]; L = kernels(sf.normal(centre)[2], (1.2 * 0.8 ** k) ** 2)[0]
        i = rng.integers(len(centre), size=n); z = centre[i] + np.einsum("jkl,jl->jk", L[i], rng.standard_normal((n, 3)))
        z[:, 0] = np.clip(z[:, 0], lo, hi); z = z[np.hypot(z[:, 1], z[:, 2]) <= cfg.e_max]; a, b = sf.masses(*elements(z), limit)
        new.append(a); r, x = np.vstack([r, a]), np.vstack([x, b])
    return float(np.min(x[:, 0])), float(np.max(x[:, 1])), np.vstack(new)


def percentiles(samples: pd.DataFrame, levels=LEVELS) -> dict:
    """Weighted percentiles of period, eccentricity, parallax, orbit size, inclination, mass function and velocity amplitude."""
    out = dict(levels=list(levels))
    for k in ("P_d", "e", "parallax", "a0", "incl", "fm", "K"):
        v, w = samples[k].to_numpy(float), samples.weight.to_numpy(float); ok = np.isfinite(v) & (w > 0); o = np.argsort(v[ok])
        v, w = v[ok][o], w[ok][o]
        out[k] = [float(x) for x in np.interp(np.asarray(levels) / 100.0, (np.cumsum(w) - 0.5 * w) / w.sum(), v)] if len(v) else None
    return out


def find_minima(mod: OrbitModel, cfg: Config = Config(), known: dict | None = None, positions_only=False) -> pd.DataFrame:
    """``search`` between the limits of ``cfg``, with the velocities of the model or without them.  A dict given as ``known``
    keeps the answers: the steps before a scan ask for the same data several times."""
    cfg = with_limits(cfg, mod); known = {} if known is None else known; rv = getattr(mod, "has_rv", False) and not positions_only
    key = mod.yw.tobytes(), mod.rv_v.tobytes() + mod.rv_sig.tobytes() if rv else b"", cfg.p_min_d, cfg.p_max_d, cfg.e_max
    if key not in known:
        known[key] = search(mod if rv else Surface(mod), *key[2:])
    return known[key]


def best_orbit(mod: OrbitModel, cfg: Config = Config(), known: dict | None = None):
    """Period in years, eccentricity and phase of the best orbit between the limits of ``cfg``."""
    b = find_minima(mod, cfg, known).iloc[0]
    return b.P_d / 365.25, b.e, b.tau


def positions_first(mod: OrbitModel, cfg: Config = Config(), known: dict | None = None):
    """What the positions of a model with velocities show by themselves, and ``cfg`` with the search narrowed to it.

    A few velocities can be fitted at many short periods by chance, and those of a star with a close third body follow
    that one.  Where the positions show an orbit, the velocities refine it: the search then starts at 1000 days
    (``p_grid_d``), or just below the shortest period at which the positions have a minimum within 25 of their best.
    Returns the settings and a dict with period, eccentricity, phase and gain of the best orbit of the positions alone.
    """
    cfg = with_limits(cfg, mod); m = find_minima(mod, cfg, known, positions_only=True); b = m.iloc[0]
    own = dict(P_d=float(b.P_d), e=float(b.e), tau=float(b.tau), gain=float(mod.null_ast - b.chi2))
    if own["gain"] >= needed_gain(own, cfg):
        cfg = replace(cfg, p_min_d=max(cfg.p_min_d, min(cfg.p_grid_d, 0.9 * float(m.P_d[m.dchi2 < 25.0].min()))))
    return cfg, own


def scan(mod: OrbitModel, cfg: Config = Config(), seed=0, known: dict | None = None) -> ScanResult:
    """Scan one data set.

    The minima of chi-squared are looked for between the period limits (``search``).  At a row of periods from
    ``cfg.p_grid_d``, and closer together about the best one, the best orbit is fitted (``profile``).  Orbits are then drawn
    about all of these (``explore``).  What is allowed, and the ranges, come from every orbit evaluated on the way.
    With velocities the orbit that the positions show comes first (``positions_first``).
    """
    cfg = with_limits(cfg, mod); sf = surface(mod); cfg, own = positions_first(mod, cfg, known) if sf.has_rv else (cfg, {})
    lo, hi = cfg.p_min_d, cfg.p_max_d; first = cfg.p_grid_d if lo < cfg.p_grid_d < hi else lo
    found = find_minima(mod, cfg, known); three = COLS[:3]
    P = np.clip(np.exp(np.linspace(np.log(first), np.log(hi), cfg.n_period)), lo, hi)
    prof = profile(sf, P, grid_starts(sf, P, cfg, found.chi2[0] + 60.0), cfg)

    def settle(found):
        """The minima, with those that the least squares reach from the profile where it is not above them."""
        low = prof[prof[:, 3] < found.chi2[0] + 1.0]
        return descend_from(sf, np.vstack([found[three], low[np.argsort(low[:, 3])[:20], :3]]), lo, hi, cfg.e_max) if len(low) else found

    found = settle(found); b = found.iloc[0]; near = np.log(b.P_d)
    P2 = np.unique(np.exp(np.clip(np.concatenate([near + np.linspace(-h, h, n) for h, n in ((0.06, 25), (0.012, 17))]), np.log(lo), np.log(hi))))
    P2 = np.clip(P2[~np.isin(P2, P)], lo, hi); known = np.vstack([prof, b[COLS].to_numpy(float)[None]])
    k = np.argsort(np.abs(np.log(P2)[:, None] - np.log(known[:, 0])[None]), axis=1)[:, :3]     # the best orbit and the nearest others of the row
    k = np.column_stack([k, np.full(len(P2), len(known) - 1)]); i = np.repeat(np.arange(len(P2)), 4); k = k.ravel()
    prof = np.vstack([prof, profile(sf, P2, np.column_stack([i, known[k, 1], ((known[k, 2] + 0.5) % 1.0 - 0.5) * known[k, 0] / P2[i]]), cfg)])
    found = settle(found); minima = found[COLS].to_numpy(float)
    if first > lo:                                        # below the row of periods: the best circular orbit in each of 100 steps, and the minima
        short = period_grid(sf.span, lo, first); c = sf.circular(short); step = np.floor(100 * np.log(short / lo) / np.log(first / lo))
        k = pd.Series(c).groupby(step).idxmin().dropna().astype(int); circ = sf.at(short[k] / 365.25, 0.0, 0.0); circ[:, 0] = short[k]
        prof = np.vstack([prof, circ, minima[minima[:, 0] < first]])
    n = max(300, 3 * cfg.n_cloud // 8); s = explore(sf, prof, minima, lo, hi, cfg.e_max, n=n, n_final=cfg.n_cloud, n_kernels=min(150, n // 4), seed=seed)

    g = np.vstack([prof, s.seen]); g = g[np.isfinite(g[:, 3])]
    a0, incl, fm = _derived(g)
    if not np.isfinite(fm).any():
        raise ValueError("no orbit with a positive parallax fits these data")
    i = int(np.argmin(np.where(np.isfinite(fm), g[:, 3], np.inf)))
    best = dict(zip(COLS, map(float, g[i]))); best.update(a0=float(a0[i]), incl=float(incl[i]), fm=float(fm[i]))
    ok = (g[:, 3] < best["chi2"] + cfg.dchi2) & np.isfinite(fm)
    fm_lo, fm_hi, more = mass_range(sf, np.column_stack([g, fm])[ok], best["chi2"], cfg, seed)
    g = np.vstack([g, more]); a0, incl, fm = _derived(g); ok = (g[:, 3] < best["chi2"] + cfg.dchi2) & np.isfinite(fm)

    df = pd.DataFrame(g, columns=COLS).assign(a0=a0, incl=incl, fm=fm, ok=ok)
    curve = df.iloc[:len(prof)].sort_values("chi2").drop_duplicates("P_d").sort_values("P_d").reset_index(drop=True)
    al = df[ok]; x = np.log(curve.P_d.to_numpy(float)); at = np.searchsorted((x[1:] + x[:-1]) / 2, np.log(al.P_d.to_numpy(float)))
    al = al.fm.groupby(at).agg(["min", "max", "size"])    # allowed orbits, each counted at the nearest period of the curve
    curve["fm_allowed_min"] = al["min"].reindex(curve.index); curve["fm_allowed_max"] = al["max"].reindex(curve.index)
    curve["n_allowed"] = al["size"].reindex(curve.index).fillna(0).astype(int)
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
    others = found[found.dchi2 < 25.0].head(6)[["P_d", "P_err", "e", "e_err", "a0", "fm", "chi2", "dchi2"]]
    return ScanResult(best=best, null_chi2=float(mod.null_chi2), dchi2_orbit=float(mod.null_chi2 - best["chi2"]),
                      n_values=int(mod.n + getattr(mod, "n_rv", 0)), P_lo=float(g[ok, 0].min()), P_hi=P_hi, fm_lo=fm_lo, fm_hi=fm_hi,
                      a0_lo=float(a0[ok].min()), a0_hi=float(a0[ok].max()), open=bool(P_hi >= 0.95 * cfg.p_max_d),
                      chi=mod.chi2_by_set(best["P_d"] / 365.25, best["e"], best["tau"]),
                      n_grid=int(len(g)), n_allowed=int(ok.sum()), curve=curve.drop(columns="ok"), allowed=allowed,
                      n_par=int(len(mod.names) + 3), minima=others.to_dict("records"),
                      posterior=dict(percentiles(s.table(sf, seed)), n_eff=round(s.n_eff, 1)), searched=[float(lo), float(hi)], without_rv=own)


def _excess(chi2, n, n_par, cfg: Config):
    """Error factor that brings ``chi2`` of ``n`` values to its expectation, or None when chance explains it."""
    from scipy.stats import chi2 as chi2_dist
    dof = n - n_par
    if not cfg.set_inflate_p or n < cfg.set_inflate_min_points or dof < 5 or chi2_dist.sf(chi2, dof) >= cfg.set_inflate_p:
        return None
    return float(min(np.sqrt(chi2 / dof), cfg.set_inflate_max))


def set_inflation(gaia, ground, cfg: Config = Config(), known: dict | None = None) -> dict:
    """Factors by which the errors of each astrometric data set must grow for the best orbit to explain its scatter.

    Quoted errors that are too small make the allowed ranges too narrow: single stars with an injected orbit, whose
    Gaia transits scatter 1.5 times their errors, had the true orbit outside the allowed range in most trials.
    Gaia is judged against its own best orbit, so that a disagreement with the
    ground surveys cannot pass as Gaia noise; each ground survey against the best joint orbit, with Gaia's errors
    already raised.  Only an excess that chance gives less often than ``cfg.set_inflate_p`` counts, and errors
    are never lowered.  Returns ``{set: factor}`` for the sets that need one.
    """
    out = {}
    if not cfg.set_inflate_p:
        return out
    if gaia is not None and len(gaia):
        mg = OrbitModel(gaia, None); c, n = mg.chi2_by_set(*best_orbit(mg, cfg, known))["gaia"]
        f = _excess(c, n, len(mg.fixed_names) + 7, cfg)    # linear terms, and period, eccentricity and phase
        if f:
            out["gaia"] = f
    if ground is not None and len(ground):
        mod = OrbitModel(*apply_inflation(gaia, ground, out))
        for k, (c, n) in mod.chi2_by_set(*best_orbit(mod, cfg, known)).items():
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


def epoch_keys(table) -> pd.Series:
    """The name of each epoch of a Gaia or ground table in a list of epochs left out: ``gaia:transit`` or ``survey:key``."""
    if "survey" in table:
        return table.survey.astype(str) + ":" + table.key.astype(str)
    return "gaia:" + (table.transit_id if "transit_id" in table else table.index.to_series()).astype(str)


def leave_out(table, dropped):
    """A Gaia or ground table without the epochs named in ``dropped`` (the list that ``scan_with_clipping`` returns)."""
    if table is None or not len(table) or not dropped:
        return table
    return table[~epoch_keys(table).isin(set(dropped)).to_numpy()].reset_index(drop=True)


def clip_gaia(gaia, cfg: Config = Config(), known: dict | None = None) -> list:
    """Gaia transits that are outliers, as ``gaia:transit``, by the rule of OpenOrbit (arXiv:2612.30798, section 2.6).

    A transit is one if it lies further from Gaia's own best orbit than ``clip_sigma`` times the scatter: 1.4826 times the
    median of the residuals in units of their errors, and at least 1.  The orbit is then fitted again without it, up
    to four times.  Where more than ``gaia_clip_max`` transits would go, or fewer than 20 stay, the orbit is what is wrong
    and all are kept.
    """
    if gaia is None or not cfg.gaia_clip_max or not cfg.clip_sigma or len(gaia) < 21:
        return []
    full = OrbitModel(gaia, None); keep = np.ones(len(gaia), bool)
    for _ in range(4):
        mod = OrbitModel(gaia[keep], None); b = best_orbit(mod, cfg, known); _, x = mod.fit(*b)
        z = np.abs(full.yw - full.Fw @ [x[k] for k in full.fixed_names] - full._cols(b[0], b[1], np.array([b[2]]))[0] @ [x[k] for k in "ABFG"])
        new = z < cfg.clip_sigma * max(1.0, 1.4826 * float(np.median(z[keep])))
        if (~new).sum() > cfg.gaia_clip_max or new.sum() < 20:
            return []
        if (new == keep).all():
            break
        keep = new
    return list(epoch_keys(gaia)[~keep])


def _nights(ground):
    """Number of the night of each survey epoch: epochs of one survey with no gap above 0.3 d between them share it."""
    survey, t = ground.survey.astype(str).to_numpy(), ground.t.to_numpy(float); o = np.lexsort((t, survey))
    new = np.r_[False, (survey[o][1:] != survey[o][:-1]) | (np.diff(t[o]) * 365.25 > 0.3)]; night = np.empty(len(o), int)
    night[o] = np.cumsum(new)
    return night


def _gain(mod: OrbitModel, orbit, night):
    """Fall of chi-squared if the epochs of each night had an offset of their own in east and north and the orbit were fitted again,
    from the derivatives of the model at ``orbit``."""
    P, e, tau = orbit; x = mod.fit(P, e, tau)[1]; c = np.array([x[k] for k in ORBIT]); th = coordinates(P * 365.25, e, tau)

    def curve(th):
        P, e, tau = elements(th)
        return mod._cols(P[0], e[0], tau)[0] @ c

    J = np.column_stack([mod.Fw, mod._cols(P, e, np.array([tau]))[0]] + [(curve(th + d) - curve(th - d)) / 2e-5 for d in 1e-5 * np.eye(3)])
    N = J.T @ J; k = len(mod.Gff); N[:k, :k] = mod.Gff; s = 1.0 / np.sqrt(np.maximum(np.diag(N), 1e-300))
    V = np.linalg.pinv(N * s[:, None] * s, rcond=1e-12, hermitian=True) * s[:, None] * s
    r = mod.residuals(P, e, tau); n = mod.n_ground; out = np.empty(night.max() + 1)
    for i in range(len(out)):
        j = np.where(night == i)[0] + mod.n - 2 * n; rows = (j, j + n); a = [1.0 / np.linalg.norm(1.0 / mod.sig[k]) / mod.sig[k] for k in rows]
        U = np.array([x @ J[k] for x, k in zip(a, rows)]); w, u = np.linalg.eigh(np.eye(2) - U @ V @ U.T)      # what the fit leaves of such an offset
        out[i] = np.sum((u.T @ [x @ r[k] for x, k in zip(a, rows)]) ** 2 / np.maximum(w, 0.02))
    return out


def _bad_night(gaia, ground, found, cfg: Config):
    """Rows of the night whose epochs share the worst error, or None where chance explains it.  ``found``: the minima with all nights.

    Counted is how far chi-squared falls once the night has an offset of its own.  Scatter among its epochs is not: a night of a
    hundred exposures that scatter widely about the right place still says where the star was, only less well than their errors
    claim.  So the errors of a night of five exposures or more are raised to its scatter before the count.
    """
    from scipy.stats import chi2 as chi2_dist, norm
    mod, n = OrbitModel(gaia, ground), len(ground); cfg = with_limits(cfg, mod); survey = ground.survey.astype(str).to_numpy()
    night = np.unique(_nights(ground), return_inverse=True)[1]; k = np.bincount(night)

    def residuals(mod, b):
        return mod.residuals(b.P_d / 365.25, b.e, b.tau)[-2 * n:].reshape(2, n)

    def refit(table):
        return descend_from(surface(OrbitModel(gaia, table)), found[COLS[:3]], cfg.p_min_d, cfg.p_max_d, cfg.e_max)

    w = 1.0 / ground.sig.to_numpy(float); r = residuals(mod, found.iloc[0])
    own = sum(np.bincount(night, x * x) - np.bincount(night, x * w) ** 2 / np.bincount(night, w * w) for x in r)
    more = np.where(k >= 5, own / (2 * np.maximum(k, 2) - 2), 0.0)                         # scatter of a night about its mean, in units of its errors, squared
    if (more > 1.0).any():
        ground = ground.assign(sig=ground.sig * np.sqrt(np.maximum(more, 1.0))[night]); mod, found = OrbitModel(gaia, ground), refit(ground)
    low = [(b.P_d / 365.25, b.e, b.tau, b.dchi2) for b in found[found.dchi2 < 25.0].head(6).itertuples()]; r = np.abs(residuals(mod, found.iloc[0]))
    wide = pd.Series({s: max(1.0, 1.4826 * float(np.median(r[:, survey == s]))) for s in np.unique(survey)})      # a survey whose errors are too small
    need = chi2_dist.isf(4.0 * norm.sf(cfg.clip_sigma), 2) * wide[survey].groupby(night).first().to_numpy() ** 2
    guess = np.max([_gain(mod, b[:3], night) - b[3] for b in low], axis=0) / need; worst, most = None, 1.0
    for i in np.argsort(-guess)[:10]:                     # the guess says where to look: the orbit is fitted again with an offset for each of these nights
        this = night == i
        if guess[i] > 0.5 and (~this).sum() >= 5:
            free = ground.assign(survey=np.where(this, "night", survey), off=np.where(this, 1e4, ground.off if "off" in ground else 0.0))
            gain = (found.chi2.iloc[0] - refit(free).chi2.iloc[0]) / need[i]
            if gain > most:
                worst, most = this, gain
    return worst


def clip_ground(gaia, ground, cfg: Config = Config(), known: dict | None = None) -> list:
    """Survey epochs that are outliers, as ``survey:key``.

    An epoch is one if it lies further than ``clip_sigma`` from the best orbit in east or north.  An error that all
    epochs of a night share can hide from this: the orbit bends to follow it, above all at high eccentricity.  So a night
    is left out as well if an offset of its own lowers chi-squared by more than chance does as rarely as it puts one epoch
    beyond ``clip_sigma``.  Where more than ``night_clip_max`` nights would go, the orbit or the errors are what is wrong,
    and all of them stay.
    """
    if ground is None or not len(ground) or not cfg.clip_sigma:
        return []
    keys, night = epoch_keys(ground).to_numpy(), _nights(ground); out = np.zeros(len(ground), bool); first = None

    def fit(keep):
        mod = OrbitModel(gaia, ground[keep])
        return mod, find_minima(mod, cfg, known)

    for _ in range(cfg.night_clip_max + 1):
        keep = ~out; mod, found = fit(keep); b = found.iloc[0]
        near = (np.abs(mod.residuals(b.P_d / 365.25, b.e, b.tau)[-2 * keep.sum():].reshape(2, -1)) <= cfg.clip_sigma).all(0)
        if near.sum() >= 5 and not near.all():
            keep[keep] = near; mod, found = fit(keep)
        first = keep if first is None else first; bad = _bad_night(gaia, ground[keep], found, cfg) if cfg.night_clip_max else None
        if bad is None:
            return list(keys[~keep])
        out |= np.isin(night, night[keep][bad])
    return list(keys[~first])


def scan_with_clipping(gaia, ground, cfg: Config = Config(), seed=0, rv=None):
    """Removal of outliers, error check, then the scan.

    Gaia's transits are judged against Gaia's own best orbit (``clip_gaia``), ground epochs against the best orbit of
    both (``clip_ground``).  After that the errors of a data set that the best orbit does not explain are raised
    (``set_inflation``; the factors are in the result's ``inflation``).  Velocities (``rv``, the table of
    ``joint.prepare_rv``) enter the full scan only: they do not decide which positions are kept, and the few that are far
    from the best joint orbit are dealt with in ``pipeline.scan_rv``.

    Returns the scan result, the list of removed epochs as ``survey:key`` and ``gaia:transit``, and the ground table
    without them, with its errors as given.  ``leave_out`` does the same for Gaia's table, and ``apply_inflation`` gives the
    tables that the scan used.
    """
    cfg = with_limits(cfg, OrbitModel(gaia, None) if gaia is not None and len(gaia) else OrbitModel(None, ground))
    known = {}; dropped = clip_gaia(gaia, cfg, known); gaia = leave_out(gaia, dropped)
    out = clip_ground(gaia, ground, cfg, known); dropped, ground = dropped + out, leave_out(ground, out)
    infl = set_inflation(gaia, ground, cfg, known)
    gi, qi = apply_inflation(gaia, ground, infl); s = scan(make_model(gi, qi, rv), cfg, seed=seed, known=known)
    return judge(s, gi, infl, scatter(gaia, cfg, known)), dropped, ground


def scan_angle_test(gaia, chi2_orbit, period_d) -> float:
    """How far the orbit explains Gaia's transits better than a signal tied to the scan angle does, as a difference in BIC.

    A close neighbour or a source that is not a point moves the along-scan position by an amount that depends on the scan
    angle, and Gaia's scanning law can make that look like an orbit.  The single star is given odd harmonics of the scan angle
    (the third; the third and fifth; up to the ninth; above 1000 days only the third).  OpenOrbit (arXiv:2612.30798,
    section 3.2) keeps orbits for which the difference is at least 10.
    """
    m = OrbitModel(gaia, None); th = np.radians(gaia.theta.to_numpy(float)); M, low = m.Fw, np.inf
    for h in (3,) if period_d > 1000.0 else (3, 5, 7, 9):
        M = np.column_stack([M, np.cos(h * th) / m.sig, np.sin(h * th) / m.sig]); r = m.yw - M @ np.linalg.lstsq(M, m.yw, rcond=None)[0]
        low = min(low, float(r @ r) + M.shape[1] * np.log(m.n))
    return float(low - chi2_orbit - 12 * np.log(m.n))


def scatter(gaia, cfg: Config = Config(), known: dict | None = None) -> float | None:
    """Scatter of Gaia's transits about their own best orbit, in units of their errors; None where they are too few to tell."""
    if gaia is None or len(gaia) < 12 + cfg.min_dof:
        return None
    mod = OrbitModel(gaia, None); c, n = mod.chi2_by_set(*best_orbit(mod, cfg, known))["gaia"]
    return float(np.sqrt(c / (n - 12)))


def judge(s: ScanResult, gaia, inflation: dict | None = None, gaia_scatter: float | None = None) -> ScanResult:
    """Adds to a scan result what ``other_signal`` asks for, and the factors by which errors were raised before the scan.

    ``gaia`` holds the transits as the scan used them; ``gaia_scatter`` is their ``scatter`` before their errors were raised.
    """
    s.inflation, s.gaia_scatter = dict(inflation or {}), gaia_scatter
    if gaia is not None and len(gaia):
        s.scan_angle_dbic = scan_angle_test(gaia, s.chi["gaia"][0], s.best["P_d"])
    return s


def other_signal(s: ScanResult | dict, cfg: Config = Config()) -> str | None:
    """Why Gaia's transits show something else than the best orbit, or None where they may show it.

    A close pair, a third star, a galaxy or a neighbour also moves the transits, and with periods from 10 days on the search
    finds an orbit that follows part of it, often at a period of the scanning law and with a mass function of 1e3 to 1e6 Msun.
    OpenOrbit (arXiv:2612.30798) drops such fits, and by the same two signs they are no orbit here: the transits scatter
    about their best orbit by more than ``cfg.orbit_scatter_max`` times their errors (there the limit is a reduced chi-squared
    of 2; longarc raises errors, up to that factor); or the orbit is shorter than 1000 days and beats a signal tied to the
    scan angle by less than ``cfg.scan_angle_min`` in BIC.  A result saved before these numbers were recorded is not judged.
    """
    d = s.summary() if isinstance(s, ScanResult) else s; wide, tied, P = d.get("gaia_scatter"), d.get("scan_angle_dbic"), d["best"]["P_d"]
    if wide is not None and cfg.orbit_scatter_max and wide > cfg.orbit_scatter_max:
        return "no orbit explains Gaia's transits: they scatter about the best one by %.1f times their errors" % wide
    if tied is not None and cfg.scan_angle_min is not None and P < 1000.0 and tied < cfg.scan_angle_min and d["dchi2_orbit"] >= needed_gain(d["best"], cfg):
        return "a signal tied to the scan angle fits Gaia's transits about as well as an orbit of %.0f d (BIC difference %.0f)" % (P, tied)
    return None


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


def needed_gain(best: dict, cfg: Config = Config()) -> float:
    """The gain in chi-squared over a single star from which an orbit counts: ``min_dchi2_orbit``, and more for one shorter than 1000 days.

    The search tries about N = (1000 d / P) / (1 - e)^1.5 times as many separate orbits there, and the best of N gains 2 ln N
    more by chance.  An orbit of 16 days and e = 0.99 gained 62 by running through a few of the noisier transits.
    """
    n = 1000.0 / best["P_d"] / max(1.0 - best["e"], 1e-3) ** 1.5 if best["P_d"] < 1000.0 else 1.0
    return cfg.min_dchi2_orbit + 2.0 * float(np.log(n))


def classify(s: ScanResult | dict, cfg: Config = Config()) -> str:
    """Class from a scan alone: ``candidate``, ``possible``, ``ordinary``, ``unresolved`` or ``no orbit``.

    no orbit    the orbit gains less than ``needed_gain`` over a single star, or the fit has too few
                values to say (``too_few_data``); or Gaia's transits follow something else
                (``other_signal``); or it is one of less than 1000 days that velocities suggest and
                the positions by themselves do not show
    candidate   the lowest allowed mass function is at least ``fm_candidate`` (vetting still to come)
    possible    only the best fit is at least ``fm_possible``
    unresolved  the best fit is below that but the allowed periods reach the scan limit
    ordinary    below that, with a bounded period
    """
    d = s.summary() if isinstance(s, ScanResult) else s
    own = d.get("without_rv")
    if too_few_data(d, cfg) or other_signal(d, cfg) or d["dchi2_orbit"] < needed_gain(d["best"], cfg):
        return "no orbit"
    if own and d["best"]["P_d"] < 1000.0 and own["gain"] < needed_gain(own, cfg):
        return "no orbit"
    if d["fm_lo"] >= cfg.fm_candidate:
        return "candidate"
    if d["best"]["fm"] >= cfg.fm_possible:
        return "possible"
    return "unresolved" if d["open"] else "ordinary"
