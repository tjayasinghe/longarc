"""Tie single survey exposures to the Gaia frame and measure the target in it.

For each exposure a six-parameter linear transform is fitted between the survey positions of Gaia
reference stars and their Gaia positions propagated to the exposure epoch.  The target's position in the
Gaia frame follows from the transform.  Control stars of similar brightness are held out of the fit; their
residuals show whether the quoted errors are right.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import Config
from .gaia_epoch import mjd_to_jyear
from .orbit import T_REF

RAD2MAS = np.degrees(1) * 3.6e6
SITES = {"ps1": (-156.2559, 20.7082, 3048.0), "ztf": (-116.8650, 33.3563, 1712.0), "sdss": (-105.8203, 32.7803, 2788.0),
         "ptf": (-116.8650, 33.3563, 1712.0), "ctio": (-70.8065, -30.1690, 2207.0), "kpno": (-111.6000, 31.9640, 2120.0)}  # lon, lat, height (m)
NSC_SITE = {"c4d": "ctio", "k4m": "kpno", "ksb": "kpno"}   # DECam on the Blanco; Mosaic-3 on the Mayall; 90Prime on the Bok
PS1_FILTER = {1: "g", 2: "r", 3: "i", 4: "z", 5: "y"}


def earth_bary(tj):
    """Barycentric position of the Earth (au, ICRS) at Julian years ``tj``."""
    import astropy.units as u
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    p = get_body_barycentric("earth", Time(np.atleast_1d(np.asarray(tj, float)), format="jyear", scale="tcb"))
    return np.column_stack([p.x.to_value(u.au), p.y.to_value(u.au), p.z.to_value(u.au)])


def par_factors(ra, dec, tj):
    """Parallax factors in right ascension (times cos dec) and declination."""
    E = earth_bary(tj); a, d = np.radians(ra), np.radians(dec)
    return (E[:, 0] * np.sin(a) - E[:, 1] * np.cos(a),
            E[:, 0] * np.cos(a) * np.sin(d) + E[:, 1] * np.sin(a) * np.sin(d) - E[:, 2] * np.cos(d))


def tan_proj(ra, dec, ra0, dec0):
    """Tangent-plane offsets (east, north) in mas about (ra0, dec0); all angles in degrees."""
    a, d, a0, d0 = np.radians(ra), np.radians(dec), np.radians(ra0), np.radians(dec0)
    cc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    return (np.cos(d) * np.sin(a - a0) / cc * RAD2MAS,
            (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cc * RAD2MAS)


def zenith_terms(site, ra, dec, mjd):
    """Direction to the zenith (east, north) times tan(zenith distance) times the pressure ratio; and the airmass."""
    import astropy.units as u
    from astropy.time import Time
    lon, lat, h = SITES[site]
    lst = Time(np.atleast_1d(mjd), format="mjd", scale="utc").sidereal_time("mean", longitude=lon * u.deg).to_value(u.rad)
    H = lst - np.radians(ra); ph, d = np.radians(lat), np.radians(dec)
    sinalt = np.sin(ph) * np.sin(d) + np.cos(ph) * np.cos(d) * np.cos(H)
    tanz = np.sqrt(np.clip(1 - sinalt ** 2, 0, None)) / sinalt
    q = np.arctan2(np.sin(H), np.tan(ph) * np.cos(d) - np.sin(d) * np.cos(H))
    p = np.exp(-h / 8400.0)
    return p * tanz * np.sin(q), p * tanz * np.cos(q), 1 / sinalt


def rob(v):
    """Robust scatter: 1.4826 times the median absolute deviation."""
    v = np.asarray(v, float)
    return 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) else np.nan


def season_index(t, ra_deg):
    """Observing season of Julian years ``t`` for a star at right ascension ``ra_deg``: the year is cut where the
    Sun passes the star, so one season is one unbroken stretch of visibility."""
    return np.floor(np.asarray(t, float) - (79.0 / 365.25 + float(ra_deg) / 360.0) % 1.0).astype(int)


def season_floor(ctrl: pd.DataFrame, epochs: pd.DataFrame, ra_deg, scale=1.0, cfg: Config = Config(), default=None):
    """Error shared by the exposures of one season and band, measured on the control stars.

    Hundreds of exposures average their random errors down to a milliarcsecond, and below that an error common
    to a season shows (about 2 mas for ZTF; arXiv:2612.05617, appendix A.6).  For every control star and band
    a constant offset and one refraction coefficient are removed, as the orbit fit does for the target, and
    the residuals are averaged by season.  The floor is the scatter of those seasonal means beyond what their
    random errors give.

    ``default`` is the floor expected for the survey (mas).  Faint control stars cannot show a 2 mas floor under
    seasonal means good to 7 mas, and "not seen" is then not "absent": the default is kept unless the control
    stars are precise enough to show a smaller one (their two-sigma upper limit is below it) or they show a
    larger one.  Returns ``(floor in mas, or None without a measurement and without a default; seasonal means used)``.
    """
    if ctrl is None or epochs is None or not len(ctrl) or not len(epochs) or "zx" not in epochs:
        return default, 0
    z = epochs.assign(key=epochs.key.astype(str)).drop_duplicates("key").set_index("key")[["zx", "zy"]]
    c = ctrl[np.isfinite(ctrl.sig) & (ctrl.sig > 0)].assign(key=lambda d: d.key.astype(str)).join(z, on="key", how="inner")
    if not len(c):
        return default, 0
    c = c.assign(season=season_index(c.t.to_numpy(float), ra_deg))
    means, errs = [], []
    for _, g in c.groupby(["source_id", "band"]):
        n = len(g)
        if n < 3 * cfg.season_min_exposures:
            continue
        w = 1.0 / g.sig.to_numpy(float); M = np.zeros((2 * n, 3))
        M[:n, 0] = 1.0; M[n:, 1] = 1.0; M[:n, 2] = g.zx.to_numpy(float); M[n:, 2] = g.zy.to_numpy(float)
        y, ww = np.concatenate([g.rx.to_numpy(float), g.ry.to_numpy(float)]), np.concatenate([w, w])
        res = y - M @ np.linalg.lstsq(M * ww[:, None], y * ww, rcond=None)[0]
        cells = [idx for idx in g.groupby("season").indices.values() if len(idx) >= cfg.season_min_exposures]
        if len(cells) < 3:
            continue
        up = np.sqrt(len(cells) / (len(cells) - 1.0))       # the removed constant takes one seasonal mean's worth of scatter
        for idx in cells:
            wi = 1.0 / (scale * g.sig.to_numpy(float)[idx]) ** 2
            for r in (res[:n][idx], res[n:][idx]):
                means.append(up * float(np.sum(wi * r) / wi.sum())); errs.append(float(wi.sum() ** -0.5))
    if len(means) < cfg.season_min_cells:
        return default, len(means)
    e2 = float(np.median(np.square(errs)))
    excess = rob(means) ** 2 - e2
    if default:                                             # see the docstring: keep the default unless the data can overrule it
        err = 1.65 * e2 * np.sqrt(2.0 / (len(means) - 1.0))  # of the excess; 1.65 because the robust scatter is noisier than the rms
        if excess + 2.0 * err < float(default) ** 2:
            excess = excess + 2.0 * err                     # the controls show less: take their upper limit
        elif excess - 2.0 * err <= float(default) ** 2:
            excess = float(default) ** 2                    # the controls cannot tell: keep the default
    return float(min(np.sqrt(max(excess, 0.0)), cfg.season_floor_max_mas)), len(means)


def survey_offsets(ctrl: pd.DataFrame, epochs: pd.DataFrame, ra_deg, scale=1.0, floor_mas=None, min_epochs=12, pool_bands=False):
    """Offset of each control star from its Gaia prediction over all its exposures of one survey.

    One refraction coefficient per band is removed first, as the orbit fit removes it for the target, and the
    exposures are weighted as the target's are (error scale and seasonal floor).  Returns the offsets in x and y
    of all stars in one array, and their errors.
    """
    out, err = [], []
    if ctrl is None or epochs is None or not len(ctrl) or not len(epochs) or "zx" not in epochs:
        return np.array(out), np.array(err)
    z = epochs.assign(key=epochs.key.astype(str)).drop_duplicates("key").set_index("key")[["zx", "zy"]]
    c = ctrl[np.isfinite(ctrl.sig) & (ctrl.sig > 0)].drop(columns=["zx", "zy"], errors="ignore")
    c = c.assign(key=lambda d: d.key.astype(str)).join(z, on="key", how="inner")
    for _, g in c.groupby("source_id"):
        g = apply_season_floor(g.assign(sig=g.sig * scale), floor_mas, ra_deg, pool_bands)
        bands = [b for b, k in g.band.value_counts().items() if k >= 3]; g = g[g.band.isin(bands)]; n = len(g)
        if n < min_epochs:
            continue
        M = np.zeros((2 * n, 2 + len(bands))); M[:n, 0] = 1.0; M[n:, 1] = 1.0
        for j, b in enumerate(bands):
            m = (g.band == b).to_numpy(); M[:n, 2 + j] = np.where(m, g.zx, 0.0); M[n:, 2 + j] = np.where(m, g.zy, 0.0)
        w = 1.0 / g.sig.to_numpy(float); ww = np.concatenate([w, w]); A = M * ww[:, None]
        cov = np.linalg.pinv(A.T @ A); x = cov @ (A.T @ (np.concatenate([g.rx.to_numpy(float), g.ry.to_numpy(float)]) * ww))
        out += [float(x[0]), float(x[1])]; err += [float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))]
    return np.array(out), np.array(err)


def offset_floor(ctrl: pd.DataFrame, epochs: pd.DataFrame, ra_deg, scale=1.0, floor_mas=None, cfg: Config = Config(), default=None,
                 pool_bands=False):
    """Width (mas, per coordinate) of the offset between one star's positions in a survey and the Gaia frame.

    The frame tie removes what is common to the stars of an exposure.  What is particular to one star and the same
    in all its exposures (its colour and brightness against those of the reference stars, the detector's response
    near saturation, light of a neighbour) stays: over 17 fields the mean position of a control star in
    Pan-STARRS1 or ZTF was off its Gaia prediction by 3.5 mas per coordinate beyond its error of 2 to 3 mas, and
    one star in eight by more than three times its error.  The orbit fit gives the target one free offset per
    survey with a Gaussian prior of this width (``OrbitModel``).

    The width is the one that brings the scatter of the control stars' offsets to their errors.  It is measured
    when ``cfg.offset_min_stars`` control stars have ``cfg.offset_min_epochs`` exposures each.  A few dozen stars
    give it to a third at best, so ``default`` (the width over many fields) is kept unless the stars of this
    field overrule it at two sigma: they show more (the measured width is used), or less (their upper limit is).
    Returns ``(width or None, number of stars used)``.
    """
    o, e = survey_offsets(ctrl, epochs, ra_deg, scale, floor_mas, cfg.offset_min_epochs, pool_bands)
    k = e < 3.0 * np.median(e) if len(e) else np.zeros(0, bool); o, e = o[k], e[k]; n = len(o) // 2
    if n < cfg.offset_min_stars:
        return default, n
    fs = np.linspace(0.0, cfg.offset_max_mas, 201)
    zs = np.array([rob(o / np.sqrt(e ** 2 + f ** 2)) for f in fs])

    def width(level):                                     # the width at which the scatter falls to ``level`` times the errors
        return float(fs[np.argmax(zs <= level)]) if (zs <= level).any() else float(cfg.offset_max_mas)

    if not default:
        return width(1.0), n
    two = 2.0 * 0.82 / np.sqrt(len(o))                    # two sigma of a robust scatter of len(o) values
    if width(1.0 - two) < default:
        return width(1.0 - two), n                        # the controls show less: their upper limit
    if width(1.0 + two) > default:
        return width(1.0), n                              # the controls show more
    return float(default), n


def exposure_spread(e: pd.DataFrame, ctrl: pd.DataFrame, scale=1.0) -> pd.DataFrame:
    """The epochs of one survey with two more columns: ``ctrl_rms``, the scatter of the control stars of each exposure in units of their errors,
    and ``ctrl_p``, how often chance gives as much.

    An exposure can shift every star as bright as the target, and the errors of the positions do not say so.  The worst
    are from Pan-STARRS1 before 2011-05-03, when the camera moved bright stars along its rows by up to 250 mas (Magnier et
    al. 2020, arXiv:1612.05242): the survey's correction leaves up to 90 mas.  The residuals of a control star are counted
    from their median in the band and in units of the star's own scatter where that is above its errors.  For ``ctrl_p``
    none counts for more than 3 of them, so that one bad star seldom condemns an exposure, and for ``ctrl_rms`` none for
    more than 10.
    """
    from scipy.stats import chi2
    if ctrl is None or not len(ctrl) or not len(e):
        return e.assign(ctrl_rms=0.0, ctrl_p=1.0) if len(e) else e
    c = ctrl[np.isfinite(ctrl.sig) & (ctrl.sig > 0)]; g = c.groupby(["source_id", "band"])
    z = pd.concat([pd.DataFrame(dict(key=c.key.astype(str), star=c.source_id, z=(c[k] - g[k].transform("median")) / (c.sig * scale))) for k in ("rx", "ry")])
    z2 = (z.z / np.maximum(1.0, 1.4826 * z.z.abs().groupby(z.star).transform("median"))) ** 2
    s = pd.DataFrame(dict(low=np.minimum(z2, 9.0), high=np.minimum(z2, 100.0))).groupby(z.key).agg(["sum", "size"]); key = e.key.astype(str)
    return e.assign(ctrl_rms=key.map(np.sqrt(s.high["sum"] / s.high["size"])).fillna(0.0).astype(float),
                    ctrl_p=key.map(pd.Series(chi2.sf(s.low["sum"], s.low["size"]), index=s.index)).fillna(1.0).astype(float))


def apply_season_floor(e: pd.DataFrame, floor_mas, ra_deg, pool_bands=False) -> pd.DataFrame:
    """Add the seasonal floor to the errors of one survey's epochs: each of the n exposures of a season and band
    (of a season, with ``pool_bands``) gets ``sig^2 + n floor^2``, so that their mean carries the floor undiminished."""
    if not floor_mas or not len(e):
        return e
    e = e.copy(); cell = pd.Series(season_index(e.t.to_numpy(float), ra_deg), index=e.index).astype(str)
    if not pool_bands:
        cell = cell + e.band.astype(str)
    n = cell.map(cell.value_counts()).to_numpy(float)
    e["sig"] = np.sqrt(e.sig.to_numpy(float) ** 2 + n * float(floor_mas) ** 2)
    return e


def load_refs(cone: pd.DataFrame, target: dict, cfg: Config = Config()):
    """Reference and control stars from a Gaia cone around the target; returns (refs, target_row)."""
    c = cone.reset_index(drop=True)
    tgt = c[c.source_id == target["source_id"]].iloc[0]
    g = c.phot_g_mean_mag.to_numpy(float)
    ok = (c.source_id != target["source_id"]) & c.pmra.notna() & c.parallax.notna() & (c.ruwe < cfg.ref_ruwe_max) \
        & c.phot_g_mean_mag.between(cfg.ref_g_min, cfg.ref_g_max)
    x, y = tan_proj(c.ra.to_numpy(float), c.dec.to_numpy(float), target["ra"], target["dec"])
    xy = np.column_stack([x, y]); tree = cKDTree(xy); crowd = np.zeros(len(c), bool)
    for i, nb in enumerate(tree.query_ball_point(xy, cfg.crowd_radius_mas)):
        crowd[i] = any(j != i and g[j] < g[i] + cfg.crowd_dmag for j in nb)
    r = c[ok.to_numpy() & ~crowd].copy()
    r["dist"] = np.hypot(*tan_proj(r.ra.to_numpy(float), r.dec.to_numpy(float), target["ra"], target["dec"])) / 1000.0  # arcsec
    cand = r[(r.phot_g_mean_mag - tgt.phot_g_mean_mag).abs() < cfg.control_dmag].sort_values("dist")
    r["control"] = r.source_id.isin(set(cand.source_id.head(min(cfg.control_max, len(r) // 3))))
    return r.reset_index(drop=True), tgt


def predict(refs, tj, ra0, dec0):
    """Gaia positions of the reference stars at Julian year ``tj`` as tangent-plane offsets (mas)."""
    pa, pdl = par_factors(ra0, dec0, [tj]); dt = tj - T_REF
    ra = refs.ra.to_numpy(float) + (refs.pmra.to_numpy(float) * dt + refs.parallax.to_numpy(float) * pa[0]) / np.cos(np.radians(refs.dec.to_numpy(float))) / 3.6e6
    dec = refs.dec.to_numpy(float) + (refs.pmdec.to_numpy(float) * dt + refs.parallax.to_numpy(float) * pdl[0]) / 3.6e6
    return tan_proj(ra, dec, ra0, dec0)


def sigma_near(rx, ry, mags, keep, m0):
    """Scatter of reference residuals near magnitude ``m0`` (the paper uses stars within 0.75 mag)."""
    for dm in (0.75, 1.5, 99):
        k = keep & (np.abs(mags - m0) < dm)
        if k.sum() >= 6:
            return rob(np.concatenate([rx[k], ry[k]])), int(k.sum())
    return np.nan, 0


def process_exposure(target, refs, tgt, x5, ra, dec, mjd, site, band, key, survey, cfg: Config = Config(),
                     mag_terms=False, match_target_mas=None, target_index=None):
    """One exposure: returns (epoch dict or None, list of control-star residual dicts).

    ``x5`` is the single-star solution of the target (offsets, proper motion, parallax) used to find it: the
    target is the detection nearest that prediction.  Where the caller knows which detection is the target's
    (positions measured on the images carry the star's identifier) it gives ``target_index``, and no other
    detection can stand in for the target.
    """
    tj = float(mjd_to_jyear(mjd)); dt = tj - T_REF
    pa, pdl = par_factors(target["ra"], target["dec"], [tj])
    tx, ty = x5[0] + x5[2] * dt + x5[4] * pa[0], x5[1] + x5[3] * dt + x5[4] * pdl[0]
    X, Y = tan_proj(ra, dec, target["ra"], target["dec"])
    dd = np.hypot(X - tx, Y - ty); it = int(np.argmin(dd)) if target_index is None else int(target_index)
    if dd[it] > (match_target_mas or cfg.match_target_mas):
        return None, []
    Xg, Yg = predict(refs, tj, target["ra"], target["dec"])
    dist, idx = cKDTree(np.column_stack([X, Y])).query(np.column_stack([Xg, Yg]))
    m = (dist < cfg.match_ref_mas) & (idx != it)
    if m.sum() < 8:
        return None, []
    R = refs[m]; Xm, Ym = X[idx[m]], Y[idx[m]]; frame = ~R.control.to_numpy(bool)
    mags = R.phot_g_mean_mag.to_numpy(float); dm = mags - tgt.phot_g_mean_mag
    nfr = int(frame.sum())
    extra = [dm, dm ** 2] if (mag_terms and nfr >= 30) else [dm] if (mag_terms and nfr >= 15) else []
    if survey in cfg.colour_terms and "bp_rp" in R and np.isfinite(tgt.get("bp_rp", np.nan)) and nfr >= 20:
        # an offset that grows with colour (refraction, and whatever else the optics do to red and blue stars),
        # measured on the reference stars of this exposure and counted from the target's colour, so that the
        # transform is the one for a star of that colour; a star without a colour is taken to have the target's
        dc = np.nan_to_num(R.bp_rp.to_numpy(float) - float(tgt.bp_rp), nan=0.0)
        if np.std(dc[frame]) > 0.1:
            extra = extra + [np.clip(dc, -2.0, 2.0)]
    L = cfg.local_scale_arcsec if nfr >= cfg.local_min_refs else 1e9
    M = np.column_stack([Xm / 1e5, Ym / 1e5, np.ones_like(Xm)] + extra)
    w = np.sqrt(np.exp(-R.dist.to_numpy(float) ** 2 / (2 * L ** 2))); keep = frame.copy()
    for _ in range(4):                                   # four passes of 3-sigma clipping
        if keep.sum() < M.shape[1] + 3:
            return None, []
        Mw = M[keep] * w[keep, None]
        cx = np.linalg.lstsq(Mw, Xg[m][keep] * w[keep], rcond=None)[0]
        cy = np.linalg.lstsq(Mw, Yg[m][keep] * w[keep], rcond=None)[0]
        rx, ry = Xg[m] - M @ cx, Yg[m] - M @ cy
        s = rob(np.concatenate([rx[keep], ry[keep]]))
        keep = frame & (np.abs(rx) < 3 * s) & (np.abs(ry) < 3 * s)
    if keep.sum() < M.shape[1] + 3:
        return None, []
    Mw = M[keep] * w[keep, None]; N = np.linalg.inv(Mw.T @ Mw); W2 = M[keep] * (w[keep] ** 2)[:, None]
    C = N @ (W2.T @ W2) @ N                              # covariance of the transform per unit variance
    v = np.zeros(M.shape[1]); v[0], v[1], v[2] = X[it] / 1e5, Y[it] / 1e5, 1.0
    gx = gy = 0.0; gp_info = {}
    if cfg.frame_model == "gp" and keep.sum() >= cfg.gp_min_refs:
        # what the linear transform leaves is partly a smooth field (atmospheric turbulence): model it and take it out
        near = np.where(keep)[0][np.argsort(R.dist.to_numpy(float)[keep])[:cfg.gp_max_refs]]
        gp = fit_turbulence_gp(Xm[near] / 1e3, Ym[near] / 1e3, rx[near], ry[near], cfg.gp_lengths_arcsec, cfg.gp_fractions)
        if gp is not None:
            px, py = gp.predict(Xm / 1e3, Ym / 1e3)
            rx, ry = rx - px, ry - py                    # every star: residual after the field is removed ...
            rx[near], ry[near] = gp.loo_x, gp.loo_y      # ... and for the stars that built the field, leave-one-out
            tx_, ty_ = gp.predict(np.array([X[it] / 1e3]), np.array([Y[it] / 1e3])); gx, gy = float(tx_[0]), float(ty_[0])
            gp_info = dict(gp_len=gp.length, gp_frac=gp.fraction)
    sig_meas, nn = sigma_near(rx, ry, mags, keep, tgt.phot_g_mean_mag)
    sig_frame = s * np.sqrt(float(v @ C @ v))
    zx, zy, am = zenith_terms(site, target["ra"], target["dec"], [mjd])
    ep = dict(survey=survey, band=band, key=key, mjd=float(mjd), t=tj, x=float(v @ cx) + gx, y=float(v @ cy) + gy,
              sig=float(np.hypot(sig_meas, sig_frame)), sig_meas=sig_meas, sig_frame=sig_frame, n_ref=int(keep.sum()),
              n_near=nn, frame_rms=s, zx=zx[0], zy=zy[0], airmass=am[0], **gp_info)
    ctrl = []
    for j in np.where(R.control.to_numpy(bool))[0]:
        sc, _ = sigma_near(rx, ry, mags, keep, mags[j])
        ctrl.append(dict(survey=survey, key=key, t=tj, source_id=R.source_id.to_numpy()[j], rx=rx[j], ry=ry[j],
                         sig=float(np.hypot(sc, s * np.sqrt(float(M[j] @ C @ M[j])))), g=mags[j], band=band))
    return ep, ctrl


class TurbulenceGP:
    """A curl-free Gaussian process for the displacement field left by a linear frame tie.

    Atmospheric turbulence shifts stars by the gradient of a smooth phase screen, so the two components of
    the shift are not independent: the field has no curl (Fortino et al. 2021, AJ 162, 106).  With a
    squared-exponential potential of length ``ell`` the covariance of shifts at separation (dx, dy) is
    ``amp * exp(-r^2 / 2 ell^2) * [[1 - dx^2/ell^2, -dx dy/ell^2], [-dx dy/ell^2, 1 - dy^2/ell^2]]``.
    """

    def __init__(self, u, v, length, fraction, total, alpha, loo):
        self.u, self.v, self.length, self.fraction, self.amp, self.alpha = u, v, float(length), float(fraction), fraction * total, alpha
        n = len(u); self.loo_x, self.loo_y = loo[:n], loo[n:]

    @staticmethod
    def blocks(dx, dy, ell):
        g = np.exp(-0.5 * (dx * dx + dy * dy) / ell ** 2)
        return (1 - dx * dx / ell ** 2) * g, (-dx * dy / ell ** 2) * g, (1 - dy * dy / ell ** 2) * g

    def predict(self, up, vp):
        """Expected shift (x, y) of the field at positions ``up, vp`` (arcsec)."""
        kxx, kxy, kyy = self.blocks(up[:, None] - self.u[None, :], vp[:, None] - self.v[None, :], self.length)
        n = len(self.u); ax, ay = self.alpha[:n], self.alpha[n:]
        return self.amp * (kxx @ ax + kxy @ ay), self.amp * (kxy @ ax + kyy @ ay)


def fit_turbulence_gp(u, v, rx, ry, lengths=(15.0, 30.0, 60.0, 120.0, 240.0), fractions=(0.2, 0.4, 0.6, 0.8, 0.95), min_gain=2.0):
    """Fit a ``TurbulenceGP`` to residuals (mas) at positions (arcsec); None when the residuals show no smooth field.

    Length and the share of the variance that is correlated are chosen on a grid by marginal likelihood; the
    total variance is the robust variance of the residuals.  The fit must beat white noise by ``min_gain`` in
    log-likelihood to be used.
    """
    from scipy.linalg import cho_factor, cho_solve
    n = len(u); y = np.concatenate([rx, ry]); total = float(rob(y)) ** 2
    if n < 8 or not np.isfinite(total) or total <= 0:
        return None
    dx, dy = u[:, None] - u[None, :], v[:, None] - v[None, :]
    white = -0.5 * float(y @ y) / total - n * np.log(total)
    best = None
    for ell in lengths:
        kxx, kxy, kyy = TurbulenceGP.blocks(dx, dy, ell); K0 = np.block([[kxx, kxy], [kxy, kyy]])
        for f in fractions:
            K = f * total * K0 + (1 - f) * total * np.eye(2 * n)
            try:
                cf = cho_factor(K, lower=True)
            except np.linalg.LinAlgError:
                continue
            a = cho_solve(cf, y); lml = -0.5 * float(y @ a) - float(np.sum(np.log(np.diag(cf[0]))))
            if best is None or lml > best[0]:
                best = (lml, ell, f, cf, a)
    if best is None or best[0] < white + min_gain:
        return None
    lml, ell, f, cf, a = best
    kinv_diag = np.diag(cho_solve(cf, np.eye(2 * n)))
    return TurbulenceGP(u, v, ell, f, total, a, a / kinv_diag)


def tie_ps1(det: pd.DataFrame, target, refs, tgt, x5, cfg: Config = Config()):
    """Pan-STARRS1 DR2 single-epoch detections, one frame per ``imageID``."""
    det = det[(det.psfQfPerfect > 0.9) & (det.obsTime > 50000)]
    eps, ctrl = [], []
    for img, g in det.groupby("imageID"):
        e, c = process_exposure(target, refs, tgt, x5, g.ra.to_numpy(float), g.dec.to_numpy(float), float(g.obsTime.median()),
                                "ps1", PS1_FILTER.get(int(g.filterID.iloc[0]), "?"), int(img), "ps1", cfg)
        if e:
            eps.append(e); ctrl += c
    return pd.DataFrame(eps), pd.DataFrame(ctrl)


def tie_sdss(cat: pd.DataFrame, target, refs, tgt, x5, cfg: Config = Config()):
    """SDSS DR13 primary photometry, one frame per run and camera column."""
    eps, ctrl = [], []
    for (run, cam), g in cat.groupby(["run", "camcol"]):
        e, c = process_exposure(target, refs, tgt, x5, g.ra.to_numpy(float), g.dec.to_numpy(float), float(g.mjd.median()),
                                "sdss", "r", "%d-%d" % (run, cam), "sdss", cfg, match_target_mas=2500.0)
        if e:
            eps.append(e); ctrl += c
    return pd.DataFrame(eps), pd.DataFrame(ctrl)


def tie_ztf(cat: pd.DataFrame, target, refs, tgt, x5, cfg: Config = Config()):
    """ZTF PSF-fit catalogues, one frame per exposure; magnitude terms absorb charge-transfer effects."""
    z = cat[cat["flags"].isin([0, 4096]) & (cat.snr > 5) & (cat.sharp.abs() < 0.6)]
    eps, ctrl = [], []
    for ffd, g in z.groupby("filefracday"):
        e, c = process_exposure(target, refs, tgt, x5, g.ra.to_numpy(float), g.dec.to_numpy(float), float(g.obsjd.iloc[0]) - 2400000.5,
                                "ztf", str(g.filtercode.iloc[0])[1], int(ffd), "ztf", cfg, mag_terms=True)
        if e:
            e["seeing"] = float(g.seeing.iloc[0]); eps.append(e); ctrl += c
    return pd.DataFrame(eps), pd.DataFrame(ctrl)


def tie_ptf(cat: pd.DataFrame, target, refs, tgt, x5, cfg: Config = Config()):
    """PTF and iPTF epoch source catalogue (IRSA ``ptf_sources``), one frame per processed image ``pid``."""
    # the low byte of ``flags`` holds the SExtractor flags; neighbours (1) and deblending (2) are tolerated,
    # saturation, truncation and corrupt apertures are not; higher bits carry other pipeline marks
    c = cat[(cat["flags"].fillna(0).astype("int64") & 0xFC) == 0] if "flags" in cat else cat
    eps, ctrl = [], []
    for pid, g in c.groupby("pid"):
        band = {1: "g", 2: "r"}.get(int(g.fid.iloc[0]), "?")            # the R filter shares the r refraction term
        e, k = process_exposure(target, refs, tgt, x5, g.ra.to_numpy(float), g.dec.to_numpy(float), float(g.obsmjd.median()),
                                "ptf", band, int(pid), "ptf", cfg, mag_terms=True)
        if e:
            eps.append(e); ctrl += k
    return pd.DataFrame(eps), pd.DataFrame(ctrl)


def tie_nsc(meas: pd.DataFrame, target, refs, tgt, x5, cfg: Config = Config()):
    """NOIRLab Source Catalog DR2 single-exposure measurements (DECam, Mosaic-3, 90Prime), one frame per exposure and CCD."""
    m = meas[meas["flags"] == 0] if "flags" in meas else meas
    eps, ctrl = [], []
    for (expo, ccd), g in m.groupby(["exposure", "ccdnum"]):
        site = NSC_SITE.get(str(expo)[:3], "ctio")
        e, k = process_exposure(target, refs, tgt, x5, g.ra.to_numpy(float), g.dec.to_numpy(float), float(g.mjd.median()),
                                site, str(g["filter"].iloc[0]).strip().lower(), "%s-%s" % (expo, ccd), "nsc", cfg)
        if e:
            eps.append(e); ctrl += k
    return pd.DataFrame(eps), pd.DataFrame(ctrl)


def tie_tmass(cat: pd.DataFrame, target, refs, tgt, x5, cfg: Config = Config()):
    """2MASS point sources: one frame per observing date (a field is usually one scan)."""
    eps, ctrl = [], []
    for jd, g in cat.groupby(cat.j_date.round(2)):
        e, k = process_exposure(target, refs, tgt, x5, g.ra.to_numpy(float), g.dec.to_numpy(float), float(jd) - 2400000.5,
                                "ctio" if target["dec"] < 12 else "kpno", "J", "%.2f" % jd, "tmass", cfg, match_target_mas=2500.0)
        if e:
            eps.append(e); ctrl += k
    return pd.DataFrame(eps), pd.DataFrame(ctrl)


def tie_mean_catalog(cat: pd.DataFrame, target, refs, tgt, x5, survey, cfg: Config = Config(), match_mas=1500.0):
    """Tie a catalogue of mean positions, each star at its own mean epoch (UCAC4, URAT1), to Gaia.

    ``cat`` needs ``ra``, ``dec`` (degrees, at the star's mean epoch) and ``epoch`` (Julian year).  Reference
    stars are moved to the epoch of their own catalogue entry with Gaia proper motions; parallax is ignored
    because a mean over seasons averages most of it out.  Returns one epoch row (or none) and control residuals.
    """
    if len(cat) < 10:  # Empty CSV cones can have object-typed columns.
        return pd.DataFrame(), pd.DataFrame()
    c = cat[np.isfinite(cat.ra) & np.isfinite(cat.dec) & np.isfinite(cat.epoch)].reset_index(drop=True)
    if len(c) < 10:
        return pd.DataFrame(), pd.DataFrame()
    X, Y = tan_proj(c.ra.to_numpy(float), c.dec.to_numpy(float), target["ra"], target["dec"]); ep = c.epoch.to_numpy(float)
    tree = cKDTree(np.column_stack([X, Y])); t0 = float(np.median(ep))

    def moved(ra, dec, pmra, pmdec, t):          # Gaia position at Julian year t, as offsets about the target
        dt = t - T_REF
        return tan_proj(ra + pmra * dt / np.cos(np.radians(dec)) / 3.6e6, dec + pmdec * dt / 3.6e6, target["ra"], target["dec"])

    dt0 = t0 - T_REF; d, it = tree.query([x5[0] + x5[2] * dt0, x5[1] + x5[3] * dt0])
    # A distant blend can bias the first orbit and cause valid exposures to
    # be clipped even if that blend is itself rejected by the next scan.
    if d > cfg.match_target_mas:
        return pd.DataFrame(), pd.DataFrame()
    ra, dec, pmra, pmdec = (refs[k].to_numpy(float) for k in ("ra", "dec", "pmra", "pmdec"))
    dist, idx = tree.query(np.column_stack(moved(ra, dec, pmra, pmdec, t0)))
    m = (dist < match_mas) & (idx != it)
    if m.sum() < 8:
        return pd.DataFrame(), pd.DataFrame()
    R = refs[m]; Xm, Ym = X[idx[m]], Y[idx[m]]
    Xg, Yg = moved(ra[m], dec[m], pmra[m], pmdec[m], ep[idx[m]])
    frame = ~R.control.to_numpy(bool); mags = R.phot_g_mean_mag.to_numpy(float)
    L = cfg.local_scale_arcsec if frame.sum() >= cfg.local_min_refs else 1e9
    M = np.column_stack([Xm / 1e5, Ym / 1e5, np.ones_like(Xm)]); w = np.sqrt(np.exp(-R.dist.to_numpy(float) ** 2 / (2 * L ** 2))); keep = frame.copy()
    for _ in range(4):
        if keep.sum() < 6:
            return pd.DataFrame(), pd.DataFrame()
        Mw = M[keep] * w[keep, None]
        cx = np.linalg.lstsq(Mw, Xg[keep] * w[keep], rcond=None)[0]; cy = np.linalg.lstsq(Mw, Yg[keep] * w[keep], rcond=None)[0]
        rx, ry = Xg - M @ cx, Yg - M @ cy; s = rob(np.concatenate([rx[keep], ry[keep]]))
        keep = frame & (np.abs(rx) < 3 * s) & (np.abs(ry) < 3 * s)
    if keep.sum() < 6:
        return pd.DataFrame(), pd.DataFrame()
    Mw = M[keep] * w[keep, None]; N = np.linalg.inv(Mw.T @ Mw); W2 = M[keep] * (w[keep] ** 2)[:, None]; C = N @ (W2.T @ W2) @ N
    v = np.array([X[it] / 1e5, Y[it] / 1e5, 1.0]); sig_meas, nn = sigma_near(rx, ry, mags, keep, tgt.phot_g_mean_mag)
    row = dict(survey=survey, band="cat", key=survey, mjd=51544.5 + (ep[it] - 2000.0) * 365.25, t=float(ep[it]), x=float(v @ cx), y=float(v @ cy),
               sig=float(np.hypot(sig_meas, s * np.sqrt(float(v @ C @ v)))), sig_meas=sig_meas, sig_frame=float(s * np.sqrt(float(v @ C @ v))),
               n_ref=int(keep.sum()), n_near=nn, frame_rms=s, zx=0.0, zy=0.0, airmass=1.0, no_parallax=1)
    ctrl = [dict(survey=survey, key=survey, t=float(ep[idx[m]][j]), source_id=R.source_id.to_numpy()[j], rx=rx[j], ry=ry[j],
                 sig=float(np.hypot(sigma_near(rx, ry, mags, keep, mags[j])[0], s * np.sqrt(float(M[j] @ C @ M[j])))), g=mags[j], band="cat")
            for j in np.where(R.control.to_numpy(bool))[0]]
    return pd.DataFrame([row]), pd.DataFrame(ctrl)


def tie_urat1(cat, target, refs, tgt, x5, cfg: Config = Config()):
    """URAT1: mean positions at each star's mean epoch, 2012 to 2015."""
    return tie_mean_catalog(cat, target, refs, tgt, x5, "urat1", cfg)


def tie_ucac4(cat, target, refs, tgt, x5, cfg: Config = Config()):
    """UCAC4: the catalogue gives J2000 positions; they are moved back to the mean epoch of observation with UCAC4's own
    proper motions, which recovers what its CCD frames measured (about 1998 to 2004)."""
    c = cat[cat.pmra.notna() & cat.pmde.notna() & cat.mean_epoch_ra.notna()].copy()
    c["epoch"] = 0.5 * (c.mean_epoch_ra + c.mean_epoch_dec); dt = c.epoch - 2000.0
    c["ra"] = c.ra + c.pmra * dt / np.cos(np.radians(c.dec)) / 3.6e6; c["dec"] = c.dec + c.pmde * dt / 3.6e6
    return tie_mean_catalog(c, target, refs, tgt, x5, "ucac4", cfg)
