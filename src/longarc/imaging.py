"""Image-level astrometry: scene-fit centroids on survey images instead of catalogue positions.

A catalogue centroid of a star with a neighbour a few arcsec away is pulled towards the neighbour, by an
amount that differs between surveys and with seeing; an orbit fit turns that into a false signal.  Here
every star is measured on the images themselves (after arXiv:2612.05617, Appendix A.1, with changes):

* The PSF is an elliptical Moffat profile (Gaussian as fallback) whose shape is fitted on bright, isolated,
  unsaturated stars and then held fixed for the image.  Pixels are integrated by sub-sampling where the
  survey undersamples the PSF (ZTF).
* Each star is fitted in a stamp with a planar background, simultaneously with every other Gaia source
  whose light reaches the stamp.
* Two passes.  Pass 1 measures the isolated reference stars, with the other Gaia sources at the positions
  the image header predicts, and fits a linear correction from header-predicted to measured pixel
  positions.  Pass 2 measures every star (reference, control, blend control, target) the same way, now
  with each other Gaia source held at its corrected prediction (a few mas to tens of mas, set by the
  atmosphere) and only its flux free.  Fitting both positions of a pair separated by about the seeing is
  degenerate; holding the neighbour where Gaia puts it is not.  A neighbour without a Gaia proper motion
  lies inside the stamp is fitted freely (within ``NB_FREE_MAX_SHIFT_ARCSEC``): its Gaia position,
  carried to a ground epoch without proper motion, can be off by hundreds of mas.  When such a neighbour
  is within ``NB2P_SEP_FWHM`` FWHM and less than ``NB2P_DMAG`` fainter, the pair is degenerate and the
  star gets the soft flag ``FLAG_NB2P``.  Neighbours outside the stamp are held: they overlap the star too
  little for their position to matter.
* Stars whose fit is far worse than that of stars of the same S/N on the same image (saturated cores that
  the pipeline interpolated, a bright star's spike) are rejected at the tie (``chi2_outliers``).
* Positions go through the image WCS to the sky and through the same frame tie as the catalogues
  (``frames.process_exposure``), so biases common to all stars cancel.

Blend controls (good Gaia single stars that fail only the crowding cut) are measured exactly as a blended
target and held out of the tie; their residuals along the direction to the neighbour show whether the
scene fit removes the neighbour's pull (``blend_controls``, ``blend_report``).

Hosts contacted: ps1images.stsci.edu (Pan-STARRS1 warps), data.sdss.org and skyserver.sdss.org (SDSS DR17
frames and the runs covering a position), irsa.ipac.caltech.edu (ZTF science-image cutouts).
"""
from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.parse
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import archives, frames
from .config import Config
from .gaia_epoch import mjd_to_jyear
from .orbit import T_REF
from .workdir import Workdir

# -- archives -------------------------------------------------------------------------------------------------
PS1_LIST = "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py?ra=%.6f&dec=%.6f&type=warp&filters=grizy"
PS1_CUT = "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?ra=%.6f&dec=%.6f&size=%d&format=fits&red=%s"
SDSS_RUNS = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch?format=csv&cmd="
SDSS_RUNS_SQL = "SELECT DISTINCT p.run, p.camcol, p.field FROM dbo.fGetNearbyObjAllEq(%.6f,%.6f,0.1) n JOIN PhotoObjAll p ON p.objid = n.objid"
SDSS_FRAME = "https://data.sdss.org/sas/dr17/eboss/photoObj/frames/301/%d/%d/frame-%s-%06d-%d-%04d.fits.bz2"
ZTF_CUT = archives.ZTF_PSFCAT.replace("psfcat.fits", "sciimg.fits") + "?center=%.6f,%.6f&size=%darcsec&gzip=false"

# Cutout sizes.  The frame tie weights reference stars by exp(-d^2 / 2 (90")^2) and uses stars to about
# 3.5 arcmin, as the paper did (3.6' for PS1, 4' for SDSS); a cutout reaching 200 to 240" from the target in
# each direction holds all of them (corners to 280 to 340").
PS1_CUT_PIX = 1600            # 0.25"/pixel warps: 400" square, 10 MB per float32 cutout
PS1_DISCOVER_DEG = 0.035      # also list the sky cells covering points this far from the target (cell boundaries)
ZTF_CUT_ARCSEC = 480          # 1.01"/pixel: 475 pixels square, 0.9 MB
SDSS_BANDS = ("r", "i")       # full DR17 frames (13.5' x 9.8', 3.4 MB compressed), field and the two adjacent ones
PS1_THREADS, SDSS_THREADS, ZTF_THREADS = 4, 3, 2   # ZTF: at most 2 connections to IRSA (it throttles)
ZTF_TRIES = 7
DISK_BUDGET_GB = 2.5          # images on disk at any time (they are deleted once measured unless keep=True)

# -- model and measurement ------------------------------------------------------------------------------------
PIXSCALE = {"ps1": 0.25, "sdss": 0.396, "ztf": 1.012}     # arcsec, nominal; the WCS gives the actual value
FWHM_GUESS = {"ps1": 1.4, "sdss": 1.5, "ztf": 2.2}        # arcsec, starting value for the PSF fit
SUBSAMPLE = {"ps1": 1, "sdss": 2, "ztf": 3}                # sub-pixels per axis for pixel integration
STAMP_HALF_FWHM = 2.0         # centroid stamp half-width in FWHM (at least STAMP_MIN_HALF_PIX)
STAMP_MIN_HALF_PIX = 4
NB_MARGIN_FWHM = 2.0          # Gaia sources this far outside the stamp still enter the model
MIN_COL_WEIGHT = 0.01         # ... unless less than this fraction of their light falls on good stamp pixels
PSF_STAMP_HALF_FWHM = 3.5     # PSF-shape stamp half-width in FWHM (wings carry beta)
PSF_G_RANGE = (13.8, 18.0)    # PSF stars: Gaia G range, and ...
PSF_ISO_STEPS = ((8.0, 5.0), (5.0, 3.0), (3.5, 2.0))   # ... no Gaia source within (arcsec) less than (mag) fainter; relaxed in turn
PSF_MAX_STARS, PSF_MIN_STARS = 40, 5
PSF_MIN_SNR = 50.0
BETA_RANGE = (1.2, 25.0)
STAR_MAX_SHIFT_ARCSEC = 1.0   # the measured star may move this far from its prediction
NB_FREE_MAX_SHIFT_ARCSEC = 0.5
NB2P_SEP_FWHM, NB2P_DMAG = 1.5, 1.5   # a free (no proper motion) neighbour this close and bright: soft flag
CHI2_EXCESS = 30.0            # chi2 this many times the median of stars of similar flux on the image: rejected (broken fits only)
CHI2_FLUX_DEX = 0.2
SAT_FRAC = 0.8                # pixels above this fraction of the saturation level are bad
PS1_SATURATION = 55500.0
SDSS_SAT_COUNTS = 45000.0
BAD_RADIUS_FWHM = 1.0         # a bad pixel within this of the star flags it
MIN_GOOD_FRAC = 0.6           # stamps with fewer good pixels than this fraction are flagged
REF_MAX_DIST_ARCSEC = 260.0   # stars measured: within this of the target
PASS1_MIN_SNR, PASS1_MIN_STARS = 20.0, 8
TIE_MIN_SNR = 5.0
BLEND_CTRL_MAX_DIST_ARCSEC = 220.0
BLEND_CTRL_MAX = 150
BLEND_SEP_BINS = (0.0, 2.5, 3.25, 4.01)     # arcsec
BLEND_DMAG_BINS = (-20.0, 0.0, 1.5, 3.01)   # G(neighbour) - G(star)
FLAG_BAD, FLAG_EDGE, FLAG_SAT, FLAG_FAIL, FLAG_SHIFT, FLAG_LOWSNR = 1, 2, 4, 8, 16, 32
FLAG_NB2P = 128              # soft: kept by ``usable``
HARD_FLAGS = FLAG_BAD | FLAG_EDGE | FLAG_SAT | FLAG_FAIL | FLAG_SHIFT | FLAG_LOWSNR
MEAS_COLUMNS = ["exposure", "mjd", "band", "source_id", "ra", "dec", "flux", "snr", "chi2", "n_fit", "n_fixed", "fwhm_arcsec", "flag",
                "role", "image", "x", "y", "sig_mas", "edge", "psf"]


# ======================================================================================================== PSF
class PSF:
    """Elliptical Moffat ``(1 + Q)^-beta`` or Gaussian ``exp(-Q)`` with ``Q = A dx^2 + 2 B dx dy + C dy^2`` (pixels),
    normalised to unit total flux; evaluated as the mean over ``sub`` x ``sub`` points in each pixel."""

    def __init__(self, kind, A, B, C, beta=np.inf, sub=1):
        self.kind, self.A, self.B, self.C, self.beta, self.sub = kind, float(A), float(B), float(C), float(beta), int(sub)
        det = self.A * self.C - self.B ** 2
        self.norm = (self.beta - 1.0) * np.sqrt(det) / np.pi if kind == "moffat" else np.sqrt(det) / np.pi
        o = (np.arange(self.sub) + 0.5) / self.sub - 0.5
        self._ox, self._oy = [v.ravel() for v in np.meshgrid(o, o)]

    @staticmethod
    def from_axes(kind, a, b, theta, beta=np.inf, sub=1):
        c, s = np.cos(theta), np.sin(theta)
        return PSF(kind, c * c / a ** 2 + s * s / b ** 2, c * s * (1 / a ** 2 - 1 / b ** 2), s * s / a ** 2 + c * c / b ** 2, beta, sub)

    @staticmethod
    def from_fwhm(kind, fwhm, beta=3.0, sub=1, ellip=0.0, theta=0.0):
        """Round (or elliptical with axis ratio 1 - ellip) profile with the given geometric-mean FWHM in pixels."""
        q = np.sqrt(2.0 ** (1.0 / beta) - 1.0) if kind == "moffat" else np.sqrt(np.log(2.0))
        r = fwhm / (2 * q); k = np.sqrt(1.0 - ellip)
        return PSF.from_axes(kind, r / k, r * k, theta, beta, sub)

    @property
    def fwhm(self):
        """Geometric-mean FWHM in pixels."""
        q = 2.0 ** (1.0 / self.beta) - 1.0 if self.kind == "moffat" else np.log(2.0)
        return 2.0 * np.sqrt(q) * (self.A * self.C - self.B ** 2) ** -0.25

    def __call__(self, dx, dy):
        if self.sub > 1:
            dx = dx[..., None] + self._ox; dy = dy[..., None] + self._oy
        q = self.A * dx * dx + 2 * self.B * dx * dy + self.C * dy * dy
        v = np.power(1.0 + q, -self.beta) if self.kind == "moffat" else np.exp(-q)
        v = self.norm * v
        return v.mean(-1) if self.sub > 1 else v


def _cut(shape, xc, yc, half):
    ny, nx = shape; ix, iy = int(round(xc)), int(round(yc))
    x0, x1, y0, y1 = ix - half, ix + half + 1, iy - half, iy + half + 1
    clipped = x0 < 0 or y0 < 0 or x1 > nx or y1 > ny
    return max(x0, 0), min(x1, nx), max(y0, 0), min(y1, ny), clipped


def fit_scene(img, bad, psf, xs, ys, free, half, max_shift, center=0, nb_weight_min=MIN_COL_WEIGHT):
    """Fit point sources plus a planar background in a square stamp about source ``center``.

    ``xs, ys``: pixel positions (0-based, x along columns) of every source in the model; ``free`` marks those
    whose positions are fitted, each within ``max_shift`` pixels (scalar or per source) of its start; every
    flux is free.  Fluxes and background enter linearly and are solved for at each step (variable
    projection), so the nonlinear search is over free positions only.  Unweighted least squares, as in the
    paper.  Returns a dict with positions, fluxes and their errors (from the residual scatter), or
    ``dict(ok=False)``.
    """
    xs = np.asarray(xs, float).copy(); ys = np.asarray(ys, float).copy(); free = np.asarray(free, bool).copy()
    ms = np.broadcast_to(np.asarray(max_shift, float), xs.shape).astype(float)
    xc, yc = xs[center], ys[center]
    x0, x1, y0, y1, clipped = _cut(img.shape, xc, yc, half)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return dict(ok=False, clipped=True)
    good = ~bad[y0:y1, x0:x1]
    Y, X = np.mgrid[y0:y1, x0:x1]
    X, Y, d = X[good].astype(float), Y[good].astype(float), img[y0:y1, x0:x1][good].astype(float)
    ntot = (x1 - x0) * (y1 - y0)
    if len(d) < 12:
        return dict(ok=False, clipped=clipped, error="%d good pixels" % len(d))
    keep = np.ones(len(xs), bool)
    for k in range(len(xs)):                          # sources whose light barely reaches the good pixels are dropped
        if k != center and psf(X - xs[k], Y - ys[k]).sum() < nb_weight_min:
            keep[k] = False
    idx = np.where(keep)[0]; ci = int(np.where(idx == center)[0][0])
    xs, ys, free, ms = xs[idx], ys[idx], free[idx], ms[idx]
    fi = np.where(free)[0]; bx, by = (X - xc) / half, (Y - yc) / half; one = np.ones_like(X)

    def design(px, py):
        return np.column_stack([psf(X - px[k], Y - py[k]) for k in range(len(px))] + [one, bx, by])

    def pos(p):
        px, py = xs.copy(), ys.copy(); px[fi] += p[0::2]; py[fi] += p[1::2]
        return px, py

    def resid(p):
        D = design(*pos(p)); return D @ np.linalg.lstsq(D, d, rcond=None)[0] - d

    nfree = 2 * len(fi); ok = True; hit = False
    if nfree:
        lim = np.repeat(ms[fi], 2)
        try:
            r = least_squares(resid, np.zeros(nfree), bounds=(-lim, lim), method="trf", xtol=1e-7, ftol=1e-10, max_nfev=100 * nfree)
        except Exception as e:
            return dict(ok=False, clipped=clipped, error="%s %s" % (type(e).__name__, str(e)[:80]))
        p, J, ok = r.x, r.jac, bool(r.success)
        ic = np.where(fi == ci)[0]                     # the bound matters only for the star being measured
        if len(ic):
            hit = bool(np.any(np.abs(p[2 * ic[0]:2 * ic[0] + 2]) > 0.97 * lim[2 * ic[0]]))
    else:
        p, J = np.zeros(0), np.zeros((len(d), 0))
    px, py = pos(p); D = design(px, py); coef = np.linalg.lstsq(D, d, rcond=None)[0]; res = D @ coef - d
    dof = max(len(d) - D.shape[1] - nfree, 1); s2 = float(res @ res) / dof
    sx = sy = cxy = np.nan
    if nfree:
        cov = s2 * np.linalg.pinv(J.T @ J); ic = np.where(fi == ci)[0]
        if len(ic):
            j = 2 * ic[0]; sx, sy, cxy = np.sqrt(cov[j, j]), np.sqrt(cov[j + 1, j + 1]), cov[j, j + 1]
    cl = s2 * np.linalg.pinv(D.T @ D)
    return dict(ok=ok, x=px[ci], y=py[ci], flux=coef[ci], sig_flux=float(np.sqrt(max(cl[ci, ci], 0))), sig_x=sx, sig_y=sy, cov_xy=cxy,
                s2=s2, rss=float(res @ res), npix=len(d), good_frac=len(d) / ntot, clipped=clipped, hit=hit,
                n_fit=int(len(fi) - (1 if ci in fi else 0)), n_fixed=int(len(idx) - 1 - (len(fi) - (1 if ci in fi else 0))),
                bkg=coef[-3:], fluxes=coef[:-3], used=idx)


def fit_psf_star(img, bad, x, y, kind, fwhm0, half, sub=1):
    """Shape fit of one isolated star: position, axes, orientation (and beta) free; returns (dict or None)."""
    x0, x1, y0, y1, clipped = _cut(img.shape, x, y, half)
    if clipped:
        return None
    good = ~bad[y0:y1, x0:x1]
    if good.mean() < 0.97:
        return None
    Y, X = np.mgrid[y0:y1, x0:x1]
    X, Y, d = X[good].astype(float), Y[good].astype(float), img[y0:y1, x0:x1][good].astype(float)
    bx, by, one = (X - x) / half, (Y - y) / half, np.ones_like(X)
    beta0 = 3.0 if kind == "moffat" else np.inf
    q = np.sqrt(2.0 ** (1.0 / beta0) - 1.0) if kind == "moffat" else np.sqrt(np.log(2.0)); r0 = fwhm0 / (2 * q)

    def model(p):
        beta = 1.0 + np.exp(p[5]) if kind == "moffat" else np.inf
        f = PSF.from_axes(kind, np.exp(p[2]), np.exp(p[3]), p[4], beta, sub)
        return np.column_stack([f(X - x - p[0], Y - y - p[1]), one, bx, by])

    def resid(p):
        D = model(p); return D @ np.linalg.lstsq(D, d, rcond=None)[0] - d

    p0 = [0.0, 0.0, np.log(r0), np.log(r0), 0.3] + ([np.log(beta0 - 1)] if kind == "moffat" else [])
    lo = [-1.5 * fwhm0, -1.5 * fwhm0, np.log(0.15), np.log(0.15), -4.0] + ([np.log(BETA_RANGE[0] - 1)] if kind == "moffat" else [])
    hi = [1.5 * fwhm0, 1.5 * fwhm0, np.log(60.0), np.log(60.0), 4.0] + ([np.log(BETA_RANGE[1] - 1)] if kind == "moffat" else [])
    p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    try:
        r = least_squares(resid, p0, bounds=(lo, hi), method="trf", x_scale=1.0, max_nfev=400)
    except Exception:
        return None
    D = model(r.x); coef = np.linalg.lstsq(D, d, rcond=None)[0]
    if not r.success or coef[0] <= 0:
        return None
    f = PSF.from_axes(kind, np.exp(r.x[2]), np.exp(r.x[3]), r.x[4], 1.0 + np.exp(r.x[5]) if kind == "moffat" else np.inf, sub)
    res = D @ coef - d
    return dict(A=f.A, B=f.B, C=f.C, beta=f.beta, fwhm=f.fwhm, rss=float(res @ res), npix=len(d), flux=coef[0], x=x + r.x[0], y=y + r.x[1])


def fit_psf_shape(img, bad, xs, ys, kind="moffat", fwhm0=4.0, sub=1, half=None):
    """PSF shape of an image from the stars at ``xs, ys``: per-star fits, outliers in FWHM rejected, median of
    the quadratic-form coefficients (and beta).  Returns ``(PSF or None, per-star DataFrame)``."""
    half = half or max(STAMP_MIN_HALF_PIX, int(np.ceil(PSF_STAMP_HALF_FWHM * fwhm0)))
    rows = [r for r in (fit_psf_star(img, bad, x, y, kind, fwhm0, half, sub) for x, y in zip(xs, ys)) if r is not None]
    t = pd.DataFrame(rows)
    if len(t) < PSF_MIN_STARS:
        return None, t
    med = np.median(t.fwhm); s = max(frames.rob(t.fwhm.to_numpy()), 0.02 * med)
    k = np.array(np.abs(t.fwhm - med) < 3 * s, bool)
    if kind == "moffat":
        k = k & (np.array(t.beta < BETA_RANGE[1] * 0.95, bool) | (k.sum() < PSF_MIN_STARS))
    t["used"] = k
    if k.sum() < PSF_MIN_STARS:
        return None, t
    u = t[k]
    return PSF(kind, u.A.median(), u.B.median(), u.C.median(), u.beta.median() if kind == "moffat" else np.inf, sub), t


# ================================================================================================ one image
def predict_radec(cone: pd.DataFrame, mjd):
    """Gaia positions at ``mjd`` (proper motion and parallax where present; two-parameter sources stay put)."""
    tj = float(mjd_to_jyear(mjd)); dt = tj - T_REF
    ra, dec = cone.ra.to_numpy(float), cone.dec.to_numpy(float)
    pmra, pmdec, plx = (np.nan_to_num(cone[k].to_numpy(float)) for k in ("pmra", "pmdec", "parallax"))
    pa, pdl = frames.par_factors(ra, dec, [tj])
    return (ra + (pmra * dt + plx * pa) / np.cos(np.radians(dec)) / 3.6e6, dec + (pmdec * dt + plx * pdl) / 3.6e6)


def _image_noise(img, bad):
    v = img[~bad]
    if len(v) > 200000:
        v = v[:: len(v) // 200000]
    return float(frames.rob(v)) if len(v) else np.nan


def measure_image(img, bad, wcs, mjd, cone, stars, survey, psf_model="moffat", sat=None, sub=None, fwhm_guess=None):
    """Scene-fit centroids of ``stars`` (``source_id``, ``role``) on one image.

    ``cone`` holds every Gaia source of the field (``source_id, ra, dec, pmra, pmdec, parallax,
    phot_g_mean_mag``).  ``bad`` marks unusable pixels; ``sat`` (optional) saturated ones, which are bad too.
    Returns ``(rows DataFrame, info dict)``; rows have the ``MEAS_COLUMNS`` except the image bookkeeping ones.
    """
    img = np.where(np.isfinite(img), img, 0.0).astype(float)
    bad = np.asarray(bad, bool) | ~np.isfinite(img)
    if sat is not None:
        bad = bad | sat
    ny, nx = img.shape
    scale = float(np.sqrt(np.abs(np.linalg.det(wcs.pixel_scale_matrix)))) * 3600.0    # arcsec per pixel
    sub = sub or SUBSAMPLE.get(survey, 1)
    info = dict(psf=psf_model, scale=scale)
    ra, dec = predict_radec(cone, mjd)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        px, py = wcs.all_world2pix(ra, dec, 0)
    g = cone.phot_g_mean_mag.to_numpy(float); g = np.where(np.isfinite(g), g, 21.5)
    has_pm = (cone.pmra.notna() & cone.parallax.notna()).to_numpy()
    inside = np.isfinite(px) & (px > -20) & (px < nx + 20) & (py > -20) & (py < ny + 20)
    sid = cone.source_id.to_numpy()
    row_of = {s: i for i, s in enumerate(sid)}
    tree = cKDTree(np.column_stack([np.where(inside, px, -1e6), np.where(inside, py, -1e6)]))
    sky = _image_noise(img, bad)

    # -- PSF shape from bright, isolated stars ----------------------------------------------------------------
    fw0 = (fwhm_guess or FWHM_GUESS.get(survey, 1.5)) / scale
    cand = [row_of[s] for s, r in zip(stars.source_id, stars.role) if r in ("ref", "control") and s in row_of]
    cand = [i for i in cand if inside[i] and PSF_G_RANGE[0] < g[i] < PSF_G_RANGE[1]]
    for riso, diso in PSF_ISO_STEPS:                  # crowded fields: relax the isolation until enough stars fit
        iso = []
        for i in sorted(cand, key=lambda i: g[i]):
            nb = [j for j in tree.query_ball_point([px[i], py[i]], riso / scale) if j != i]
            if all(g[j] > g[i] + diso for j in nb):
                iso.append(i)
        iso = iso[:PSF_MAX_STARS * 2]
        gpsf, gt = fit_psf_shape(img, bad, px[iso], py[iso], "gauss", fw0, sub)
        if gpsf is not None:
            break
    info["psf_iso"] = riso
    if gpsf is None:
        info["error"] = "PSF fit failed (%d stars)" % len(gt)
        return pd.DataFrame(), info
    fw = gpsf.fwhm; half_psf = max(STAMP_MIN_HALF_PIX, int(np.ceil(PSF_STAMP_HALF_FWHM * fw)))
    gt["snr"] = gt.flux / np.sqrt(gt.rss / np.maximum(gt.npix - 7, 1) * 4 * np.pi * (fw / 2.355) ** 2)
    use = gt[gt.used & (gt.snr >= PSF_MIN_SNR)].sort_values("snr", ascending=False).head(PSF_MAX_STARS)
    if len(use) < PSF_MIN_STARS:
        use = gt[gt.used].sort_values("snr", ascending=False).head(PSF_MAX_STARS)
    sx, sy = use.x.to_numpy(float), use.y.to_numpy(float); info["n_psf"] = int(len(use))
    psf_g2, tg = fit_psf_shape(img, bad, sx, sy, "gauss", fw, sub, half_psf)
    psf_m, tm = fit_psf_shape(img, bad, sx, sy, "moffat", fw, sub, half_psf)
    if len(tg) and len(tm):
        mm = pd.merge(tg[["x", "y", "rss"]].round({"x": 0, "y": 0}), tm[["x", "y", "rss"]].round({"x": 0, "y": 0}), on=["x", "y"], suffixes=("_g", "_m"))
        if len(mm):
            info["rss_moffat_over_gauss"] = float(np.median(mm.rss_m / mm.rss_g)); info["n_psf_cmp"] = int(len(mm))
    if psf_model == "moffat" and psf_m is not None:
        psf = psf_m; info["beta"] = psf.beta
    else:
        psf = psf_g2 or gpsf; info["psf"] = "gauss"
    fw = psf.fwhm; info.update(fwhm_arcsec=fw * scale, sky=sky)
    half = max(STAMP_MIN_HALF_PIX, int(np.ceil(STAMP_HALF_FWHM * fw))); margin = NB_MARGIN_FWHM * fw

    def measure(i, qx, qy):
        """Star ``i`` with every other Gaia source within reach at (qx, qy)."""
        lim = half + margin
        nb = [j for j in tree.query_ball_point([qx[i], qy[i]], lim * 1.42) if j != i and abs(qx[j] - qx[i]) < lim and abs(qy[j] - qy[i]) < lim]
        ids = [i] + nb; sep = np.hypot(qx[nb] - qx[i], qy[nb] - qy[i]) if nb else np.zeros(0)
        free = np.array([True] + [(not has_pm[j]) and abs(qx[j] - qx[i]) < half and abs(qy[j] - qy[i]) < half for j in nb], bool)
        soft = any(f and s < NB2P_SEP_FWHM * fw and g[j] < g[i] + NB2P_DMAG for j, s, f in zip(nb, sep, free[1:]))
        shift = np.array([STAR_MAX_SHIFT_ARCSEC] + [NB_FREE_MAX_SHIFT_ARCSEC] * len(nb)) / scale
        r = fit_scene(img, bad, psf, qx[ids], qy[ids], free, half, shift, center=0)
        flag = FLAG_NB2P if soft else 0
        if not r.get("ok", False) or not np.isfinite(r.get("sig_x", np.nan)):
            flag |= FLAG_FAIL
            if "x" not in r:
                return dict(flag=flag | (FLAG_EDGE if r.get("clipped") else 0))
        if r["clipped"] or r["good_frac"] < MIN_GOOD_FRAC:
            flag |= FLAG_EDGE
        if r["hit"]:
            flag |= FLAG_SHIFT
        rad = BAD_RADIUS_FWHM * fw; xi, yi = r["x"], r["y"]
        a0, a1, b0, b1 = int(max(np.floor(xi - rad), 0)), int(min(np.ceil(xi + rad) + 1, nx)), int(max(np.floor(yi - rad), 0)), int(min(np.ceil(yi + rad) + 1, ny))
        if a1 <= a0 or b1 <= b0:
            flag |= FLAG_EDGE
        else:
            YY, XX = np.mgrid[b0:b1, a0:a1]; near = np.hypot(XX - xi, YY - yi) <= rad
            if bad[b0:b1, a0:a1][near].any():
                flag |= FLAG_BAD
            if sat is not None and sat[b0:b1, a0:a1][near].any():
                flag |= FLAG_SAT
        snr = r["flux"] / r["sig_flux"] if r["sig_flux"] > 0 else 0.0
        if not snr >= 3:
            flag |= FLAG_LOWSNR
        sig = np.sqrt(0.5 * (r["sig_x"] ** 2 + r["sig_y"] ** 2)) * scale * 1e3 if np.isfinite(r["sig_x"]) else np.nan
        edge = min(xi, yi, nx - 1 - xi, ny - 1 - yi) * scale
        return dict(x=xi, y=yi, flux=r["flux"], snr=snr, chi2=r["s2"] / sky ** 2 if sky > 0 else np.nan, n_fit=r["n_fit"], n_fixed=r["n_fixed"],
                    flag=flag, sig_mas=sig, edge=edge)

    # -- pass 1: isolated reference stars with neighbours where the header puts them ---------------------------
    todo = [(row_of[s], r) for s, r in zip(stars.source_id, stars.role) if s in row_of and inside[row_of[s]]]
    p1 = [(i, measure(i, px, py)) for i, r in todo if r == "ref"]
    p1 = [(i, m) for i, m in p1 if m.get("flag", 1) == 0 and m.get("snr", 0) >= PASS1_MIN_SNR]
    qx, qy = px.copy(), py.copy(); info["pass1_n"] = len(p1); corr = None
    if len(p1) >= PASS1_MIN_STARS:
        ii = np.array([i for i, _ in p1]); mx = np.array([m["x"] for _, m in p1]); my = np.array([m["y"] for _, m in p1])
        cx0, cy0 = nx / 2.0, ny / 2.0
        M = np.column_stack([np.ones(len(ii)), (px[ii] - cx0) / 1e3, (py[ii] - cy0) / 1e3])
        keep = np.ones(len(ii), bool); dx, dy = mx - px[ii], my - py[ii]
        for _ in range(4):
            ax = np.linalg.lstsq(M[keep], dx[keep], rcond=None)[0]; ay = np.linalg.lstsq(M[keep], dy[keep], rcond=None)[0]
            rx, ry = dx - M @ ax, dy - M @ ay; s = max(frames.rob(np.concatenate([rx[keep], ry[keep]])), 1e-3)
            keep = (np.abs(rx) < 3 * s) & (np.abs(ry) < 3 * s)
            if keep.sum() < PASS1_MIN_STARS:
                break
        if keep.sum() >= PASS1_MIN_STARS:
            Mall = np.column_stack([np.ones(len(px)), (px - cx0) / 1e3, (py - cy0) / 1e3])
            qx, qy = px + Mall @ ax, py + Mall @ ay; corr = (ax, ay, cx0, cy0)
            info.update(pass1_rms_mas=float(s * scale * 1e3), wcs_offset_mas=float(np.hypot(ax[0], ay[0]) * scale * 1e3))
    # -- pass 2: every star, each neighbour held at its corrected prediction -----------------------------------
    rows = []
    for i, role in todo:
        m = measure(i, qx, qy)
        if "x" not in m:
            continue
        rows.append(dict(source_id=sid[i], role=role, **m))
    out = pd.DataFrame(rows)
    if len(out):
        # sky positions through the header WCS with the pass-1 correction removed, so that images merged into one
        # exposure (two PS1 sky cells, adjacent SDSS fields) agree; the frame tie refits the linear part anyway
        ox, oy = out.x.to_numpy(float), out.y.to_numpy(float)
        if corr is not None:
            ax, ay, cx0, cy0 = corr; Mo = np.column_stack([np.ones(len(ox)), (ox - cx0) / 1e3, (oy - cy0) / 1e3])
            ox, oy = ox - Mo @ ax, oy - Mo @ ay
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["ra"], out["dec"] = wcs.all_pix2world(ox, oy, 0)
        out["fwhm_arcsec"] = fw * scale; out["mjd"] = float(mjd); out["psf"] = psf.kind
    info["n_meas"] = int(len(out)); info["n_good"] = int((out.flag == 0).sum()) if len(out) else 0
    return out, info


# ============================================================================================ survey readers
def _wcs(header):
    from astropy.wcs import WCS
    h = header.copy()
    for i in (1, 2):
        for j in (1, 2):
            k = "PC%03d%03d" % (i, j)
            if k in h:
                h["PC%d_%d" % (i, j)] = h[k]; del h[k]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WCS(h, naxis=2)


def load_image(survey, path):
    """``(img, bad, sat, wcs, mjd_mid, band, meta)`` of a downloaded image."""
    from astropy.io import fits
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(path, memmap=False) as h:
            hd = h[0].header; d = np.array(h[0].data, dtype=float)
            if survey == "ps1":
                if "BSOFTEN" in hd and "BOFFSET" in hd:      # asinh-compressed pixels
                    d = hd["BOFFSET"] + hd["BSOFTEN"] * 2.0 * np.sinh(d / (2.5 / np.log(10.0)))
                satl = float(hd.get("CELL.SATURATION", PS1_SATURATION) or PS1_SATURATION)
                sat = np.isfinite(d) & (d > SAT_FRAC * satl)
                mjd = float(hd["MJD-OBS"]) + float(hd.get("EXPTIME", 0.0)) / 2 / 86400.0
                band = str(hd.get("FPA.FILTER", hd.get("FILTER", "?")))[0]
                meta = dict(exptime=hd.get("EXPTIME"), airmass=hd.get("AIRMASS"))
            elif survey == "sdss":
                calib = np.array(h[1].data, float); sky = float(np.median(h[2].data["ALLSKY"]))
                counts = d / calib[None, :] + sky
                sat = counts > SDSS_SAT_COUNTS
                mjd = float(hd["TAI"]) / 86400.0 + float(hd.get("EXPTIME", 0.0)) / 2 / 86400.0
                band = str(hd.get("FILTER", "?")).strip()
                meta = dict(exptime=hd.get("EXPTIME"), airmass=hd.get("AIRMASS"))
            else:
                satl = float(hd.get("SATURATE", 5e4) or 5e4)
                sat = np.isfinite(d) & (d > SAT_FRAC * satl)
                mjd = float(hd["OBSMJD"]) + float(hd.get("EXPTIME", 30.0)) / 2 / 86400.0
                band = str(hd.get("FILTER", "ZTF_?")).replace("ZTF_", "").strip()[:1]
                meta = dict(exptime=hd.get("EXPTIME"), airmass=hd.get("AIRMASS"), seeing=hd.get("SEEING"))
            w = _wcs(hd)
    bad = ~np.isfinite(d)
    return d, bad, sat, w, mjd, band, meta


# ============================================================================================== downloads
def _img_dir(name, wd: Workdir, survey):
    p = wd.root / ("%s_img" % name) / survey; p.mkdir(parents=True, exist_ok=True)
    return p


def _state(name, wd):
    f = wd.path(name, "img.json")
    return json.loads(f.read_text()) if f.exists() else {}


def _save_state(name, wd, st, sv):
    """Write the record of survey ``sv`` only, re-reading the file first: separate processes may work on the
    other surveys of the same target."""
    f = wd.path(name, "img.json"); cur = _state(name, wd); cur[sv] = st[sv]
    tmp = f.with_suffix(".%s.tmp" % sv); tmp.write_text(json.dumps(cur, indent=0))
    for k in range(20):
        try:
            tmp.replace(f); return
        except PermissionError:                       # Windows: the other process is reading it
            time.sleep(0.2)


def _list_ps1(ra, dec):
    seen = {}
    offs = [(0, 0)] + [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    for dx, dy in offs:
        r0, d0 = ra + dx * PS1_DISCOVER_DEG / np.cos(np.radians(dec)), dec + dy * PS1_DISCOVER_DEG
        try:
            t = pd.read_csv(io.BytesIO(archives.http_get(PS1_LIST % (r0, d0), timeout=60, tries=3)), sep=r"\s+")
        except Exception:
            if (dx, dy) == (0, 0):
                raise
            continue
        for r in t.itertuples():
            stem = r.shortname.replace(".fits", "")
            seen.setdefault(stem, dict(exposure="%s.%s" % (r.filter, stem.split(".")[-1]), band=r.filter, url=PS1_CUT % (ra, dec, PS1_CUT_PIX, r.filename),
                                       file=stem + ".fits", status="todo", cell="%s.%s" % (r.projcell, r.subcell)))
    return seen


def _list_sdss(name, ra, dec, wd, bands):
    try:
        t = pd.read_csv(io.BytesIO(archives.http_get(SDSS_RUNS + urllib.parse.quote(SDSS_RUNS_SQL % (ra, dec)), timeout=90, tries=3)), comment="#")
        t.columns = [c.strip().lower() for c in t.columns]
        runs = {(int(r.run), int(r.camcol), int(r.field)) for r in t.itertuples()}
    except Exception:
        runs = set()
    if not runs and wd.has(name, "sdss_cone.csv"):                 # fallback: the primary objects nearest the target
        c = pd.read_csv(wd.path(name, "sdss_cone.csv"))
        if len(c):
            dd = np.hypot((c.ra - ra) * np.cos(np.radians(dec)), c.dec - dec) * 3600
            runs = {(int(r.run), int(r.camcol), int(r.field)) for r in c[dd < 60].itertuples()}
    out = {}
    for run, cam, fld in runs:
        for f in (fld - 1, fld, fld + 1):
            for b in bands:
                stem = "frame-%s-%06d-%d-%04d" % (b, run, cam, f)
                out[stem] = dict(exposure="%d-%d-%s" % (run, cam, b), band=b, url=SDSS_FRAME % (run, cam, b, run, cam, f), file=stem + ".fits.bz2",
                                 status="todo", run=run, camcol=cam, field=f)
    return out


def _list_ztf(name, ra, dec, wd, cfg):
    _, sel = archives._ztf_selection(name, ra, dec, wd, cfg)
    out = {}
    for r in sel.itertuples():
        f = "%014d" % int(r.filefracday)
        stem = "ztf_%s_%06d_%s_c%02d_q%d" % (f, int(r.field), r.filtercode, int(r.ccdid), int(r.qid))
        out[stem] = dict(exposure=str(int(r.filefracday)), band=r.filtercode[1:], file=stem + ".fits", status="todo",
                         url=ZTF_CUT % (f[:4], f[4:8], f[8:], f, int(r.field), r.filtercode, int(r.ccdid), int(r.qid), ra, dec, ZTF_CUT_ARCSEC))
    return out


def _fetch(survey, rec, folder):
    """Download one image; returns (status, bytes, error)."""
    try:
        if survey == "ztf":
            b = archives.http_get(rec["url"], timeout=120, tries=ZTF_TRIES, pause=4, busy_pause=1.0, slots=archives._irsa_slots)
        else:
            b = archives.http_get(rec["url"], timeout=240, tries=3, pause=4, busy_pause=2.0)
    except urllib.error.HTTPError as e:
        return ("missing" if e.code == 404 else "failed"), 0, "HTTP %d" % e.code
    except Exception as e:
        return "failed", 0, "%s %s" % (type(e).__name__, str(e)[:80])
    if not (b[:6] == b"SIMPLE" or b[:3] == b"BZh"):
        return "failed", 0, "not FITS: " + b[:60].decode(errors="replace")
    (folder / rec["file"]).write_bytes(b)
    return "ok", len(b), ""


def _dir_bytes(p: Path):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def download_images(name, target, wd: Workdir, surveys=("ps1", "sdss", "ztf"), cfg: Config = Config(), max_new=None,
                    sdss_bands=SDSS_BANDS, budget_gb=DISK_BUDGET_GB) -> dict:
    """List and download the images of one target; safe to call again (nothing is fetched twice).

    Records every image and its status (todo, ok = on disk, measured, missing, failed) in ``<name>_img.json``.
    Stops early when ``max_new`` images were fetched or the images on disk exceed ``budget_gb``.  Failures
    are recorded and do not stop the others.  Returns counts per survey and status.
    """
    st = _state(name, wd); ra, dec = float(target["ra"]), float(target["dec"])
    for sv in surveys:
        s = st.setdefault(sv, {})
        if "images" not in s:
            try:
                s["images"] = _list_ps1(ra, dec) if sv == "ps1" else _list_sdss(name, ra, dec, wd, sdss_bands) if sv == "sdss" \
                    else _list_ztf(name, ra, dec, wd, cfg)
                s["listed"] = len(s["images"])
            except Exception as e:
                s["list_error"] = "%s %s" % (type(e).__name__, str(e)[:100]); continue
            _save_state(name, wd, st, sv)
        folder = _img_dir(name, wd, sv)
        todo = [(k, r) for k, r in s["images"].items() if r["status"] == "todo" or (r["status"] == "failed" and r.get("tries", 0) < 2)]
        if max_new is not None:
            todo = todo[:max_new]
        room = budget_gb * 1e9 - _dir_bytes(wd.root / ("%s_img" % name))
        per = {"ps1": 10.3e6, "sdss": 3.5e6, "ztf": 1.0e6}[sv]
        todo = todo[:max(0, int(room // per))]
        if not todo:
            continue
        nthr = {"ps1": PS1_THREADS, "sdss": SDSS_THREADS, "ztf": ZTF_THREADS}[sv]
        with ThreadPoolExecutor(max_workers=nthr) as ex:
            futs = {ex.submit(_fetch, sv, r, folder): k for k, r in todo}
            for n, f in enumerate(as_completed(futs)):
                k = futs[f]; status, nb, err = f.result(); r = s["images"][k]
                r["status"] = status; r["bytes"] = nb; r["tries"] = r.get("tries", 0) + 1
                if err:
                    r["error"] = err
                if n % 20 == 19:
                    _save_state(name, wd, st, sv)
        _save_state(name, wd, st, sv)
    return {sv: pd.Series([r["status"] for r in st.get(sv, {}).get("images", {}).values()], dtype=object).value_counts().to_dict() for sv in surveys}


# =============================================================================================== measuring
def select_blend_controls(cone: pd.DataFrame, target, cfg: Config = Config()) -> pd.DataFrame:
    """Good Gaia single stars that fail only the crowding cut, with their dominant neighbour.

    Same cuts as ``frames.load_refs`` (RUWE, proper motion and parallax, G range) but *with* a neighbour within
    ``cfg.crowd_radius_mas`` less than ``cfg.crowd_dmag`` fainter.  The dominant neighbour is the one with the
    largest flux / separation^2.  Columns added: ``nb_source_id, nb_sep`` (arcsec), ``nb_dmag`` (G_nb - G),
    ``nb_ux, nb_uy`` (unit vector to the neighbour, east and north), ``nb_has_pm``, ``dist``, ``control=True``.
    """
    c = cone.reset_index(drop=True); g = c.phot_g_mean_mag.to_numpy(float)
    ok = ((c.source_id != target["source_id"]) & c.pmra.notna() & c.parallax.notna() & (c.ruwe < cfg.ref_ruwe_max)
          & c.phot_g_mean_mag.between(cfg.ref_g_min, cfg.ref_g_max)).to_numpy()
    x, y = frames.tan_proj(c.ra.to_numpy(float), c.dec.to_numpy(float), target["ra"], target["dec"])
    xy = np.column_stack([x, y]); tree = cKDTree(xy); rows = []
    for i in np.where(ok)[0]:
        nb = [j for j in tree.query_ball_point(xy[i], cfg.crowd_radius_mas) if j != i and np.isfinite(g[j]) and g[j] < g[i] + cfg.crowd_dmag]
        if not nb:
            continue
        sep = np.hypot(x[nb] - x[i], y[nb] - y[i]); w = 10 ** (-0.4 * (g[nb] - g[i])) / np.maximum(sep, 1.0) ** 2; j = nb[int(np.argmax(w))]
        s = np.hypot(x[j] - x[i], y[j] - y[i])
        rows.append(dict(idx=i, nb_source_id=c.source_id[j], nb_sep=s / 1e3, nb_dmag=g[j] - g[i], nb_ux=(x[j] - x[i]) / s, nb_uy=(y[j] - y[i]) / s,
                         nb_has_pm=bool(np.isfinite(c.pmra[j]) and np.isfinite(c.parallax[j])), dist=np.hypot(x[i], y[i]) / 1e3))
    if not rows:
        return c.iloc[:0].assign(control=True, dist=0.0)
    t = pd.DataFrame(rows); out = c.iloc[t.idx.to_numpy()].reset_index(drop=True)
    for k in t.columns.drop("idx"):
        out[k] = t[k].to_numpy()
    out["control"] = True
    out = out[out.dist < BLEND_CTRL_MAX_DIST_ARCSEC].sort_values("dist").head(BLEND_CTRL_MAX)
    return out.reset_index(drop=True)


def stars_to_measure(cone, target, cfg: Config = Config()):
    """``(stars, refs, blend_controls)``: everything that is measured on an image, with its role."""
    refs, _ = frames.load_refs(cone, target, cfg); bc = select_blend_controls(cone, target, cfg)
    r = refs[refs.dist < REF_MAX_DIST_ARCSEC]
    stars = pd.concat([pd.DataFrame(dict(source_id=[target["source_id"]], role=["target"])),
                       pd.DataFrame(dict(source_id=r.source_id, role=np.where(r.control, "control", "ref"))),
                       pd.DataFrame(dict(source_id=bc.source_id, role="blendctrl"))], ignore_index=True)
    return stars.drop_duplicates("source_id").reset_index(drop=True), refs, bc


def _meas_file(name, wd, sv, model, psf_models):
    return wd.path(name, "meas_%s%s.csv.gz" % (sv, "" if model == psf_models[0] else "_" + model))


def _flush(name, wd, sv, psf_models, new_rows, new_qa, done_images):
    for model in psf_models:
        f = _meas_file(name, wd, sv, model, psf_models)
        old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=MEAS_COLUMNS)
        if len(old):
            old = old[~old.image.isin(done_images)]
        new = [r for r in new_rows.get(model, []) if len(r)]
        allr = pd.concat([old] + new, ignore_index=True) if new else old
        for c in MEAS_COLUMNS:
            if c not in allr:
                allr[c] = np.nan
        allr[MEAS_COLUMNS].to_csv(f, index=False, compression="gzip")
    qf = wd.path(name, "imgqa_%s.csv" % sv)
    try:
        q = pd.read_csv(qf) if qf.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:                      # written by a batch in which every image failed to load
        q = pd.DataFrame()
    if len(q):
        q = q[~q.image.isin(done_images)]
    q = pd.concat([q, pd.DataFrame(new_qa)], ignore_index=True)
    if len(q.columns):                                    # a file without columns cannot be read back
        q.to_csv(qf, index=False)


def measure_images(name, target, wd: Workdir, surveys=("ps1", "sdss", "ztf"), cfg: Config = Config(), psf_models=("moffat",),
                   keep=False, flush_every=25) -> dict:
    """Measure every downloaded, not yet measured image; write ``<name>_meas_<survey>.csv.gz``.

    ``psf_models``: the first is the main result; others (e.g. ``"gauss"``) are written to
    ``<name>_meas_<survey>_<model>.csv.gz`` for comparison.  Per-image quality numbers (PSF, pass-1 tie)
    go to ``<name>_imgqa_<survey>.csv``.  Image files are deleted after measuring unless ``keep``.
    """
    st = _state(name, wd); cone = pd.read_csv(wd.path(name, "gaia_cone.csv"))
    stars, _, _ = stars_to_measure(cone, target, cfg)
    ra, dec = float(target["ra"]), float(target["dec"])
    near = np.hypot((cone.ra - ra) * np.cos(np.radians(dec)), cone.dec - dec) * 3600 < REF_MAX_DIST_ARCSEC + 120
    cone = cone[near].reset_index(drop=True)
    try:                     # the target is predicted from its own Gaia epoch astrometry (it may lack a five-parameter solution)
        x5 = _x5(name, wd); it = cone.index[cone.source_id == target["source_id"]]
        if len(it) and np.all(np.isfinite(x5)):
            cone["pmra"] = cone.pmra.astype(float); cone["pmdec"] = cone.pmdec.astype(float); cone["parallax"] = cone.parallax.astype(float)
            cone.loc[it, "ra"] = ra + x5[0] / np.cos(np.radians(dec)) / 3.6e6; cone.loc[it, "dec"] = dec + x5[1] / 3.6e6
            cone.loc[it, ["pmra", "pmdec", "parallax"]] = [x5[2], x5[3], x5[4]]
    except Exception:
        pass
    out = {}
    for sv in surveys:
        imgs = st.get(sv, {}).get("images", {}); folder = _img_dir(name, wd, sv)
        todo = [k for k, r in imgs.items() if r["status"] == "ok" and (folder / r["file"]).exists()]
        rows, qa, done, n = {m: [] for m in psf_models}, [], [], 0
        for k in todo:
            r = imgs[k]; t0 = time.time()
            try:
                img, bad, sat, w, mjd, band, meta = load_image(sv, folder / r["file"])
                for model in psf_models:
                    m, info = measure_image(img, bad, w, mjd, cone, stars, sv, model, sat=sat)
                    if len(m):
                        m["exposure"] = r["exposure"]; m["band"] = r.get("band") or band; m["image"] = k
                        rows[model].append(m)
                    if model == psf_models[0]:
                        info0 = info
                        qa.append(dict(image=k, exposure=r["exposure"], band=band, mjd=mjd, seconds=round(time.time() - t0, 1), **meta,
                                       **{kk: v for kk, v in info.items() if np.isscalar(v)}))
                r["status"] = "measured"; r["n_good"] = int(info0.get("n_good", 0))
                if "error" in info0:
                    r["status"] = "unusable"; r["error"] = info0["error"]
            except Exception as e:
                r["status"] = "unusable"; r["error"] = "%s %s" % (type(e).__name__, str(e)[:100])
            done.append(k); n += 1
            if not keep:
                (folder / r["file"]).unlink(missing_ok=True)
            if n % flush_every == 0:
                _flush(name, wd, sv, psf_models, rows, qa, done); _save_state(name, wd, st, sv); rows, qa, done = {m: [] for m in psf_models}, [], []
        if done or not _meas_file(name, wd, sv, psf_models[0], psf_models).exists():
            if done:
                _flush(name, wd, sv, psf_models, rows, qa, done)
        for r in imgs.values():                       # recorded as on disk but gone (an interrupted run): fetch again
            if r["status"] == "ok" and not (folder / r["file"]).exists():
                r["status"] = "todo"
        if sv in st:
            _save_state(name, wd, st, sv)
        out[sv] = dict(measured=n)
    return out


def process_images(name, target, wd: Workdir, surveys=("ps1", "sdss", "ztf"), cfg: Config = Config(), psf_models=("moffat",), keep=False,
                   chunk=40, max_images=None) -> dict:
    """Download and measure in chunks of ``chunk`` images, so that little is on disk at any time."""
    total = 0
    for sv in surveys:
        while True:
            download_images(name, target, wd, (sv,), cfg, max_new=chunk)
            st = _state(name, wd); imgs = st.get(sv, {}).get("images", {})
            ready = sum(r["status"] == "ok" and (_img_dir(name, wd, sv) / r["file"]).exists() for r in imgs.values())
            if not ready:
                break
            total += measure_images(name, target, wd, (sv,), cfg, psf_models, keep)[sv]["measured"]
            if max_images and sum(r["status"] in ("measured", "unusable") for r in imgs.values()) >= max_images:
                break
    st = _state(name, wd)
    return {sv: pd.Series([r["status"] for r in st.get(sv, {}).get("images", {}).values()], dtype=object).value_counts().to_dict() for sv in surveys}


# ================================================================================================ frame tie
TIE = {"ps1": dict(site="ps1", mag_terms=False, match=None), "sdss": dict(site="sdss", mag_terms=False, match=2500.0),
       "ztf": dict(site="ztf", mag_terms=True, match=None)}


def chi2_ratio(meas: pd.DataFrame) -> np.ndarray:
    """chi2 of each measurement over the median chi2 of the stars of the same image within ``CHI2_FLUX_DEX`` in
    flux (1 where fewer than 6 such stars).  Bright stars have larger chi2 from photon noise and PSF mismatch,
    so the comparison is made at fixed flux (not S/N, which a bad fit itself lowers)."""
    out = np.ones(len(meas))
    if not len(meas):
        return out
    pos = {k: i for i, k in enumerate(meas.index)}
    for _, g in meas.groupby("image"):
        ls = np.log10(np.maximum(g.flux.to_numpy(float), 1e-3)); lc = np.log10(np.maximum(g.chi2.to_numpy(float), 1e-6))
        o = np.argsort(ls); ls, lc = ls[o], lc[o]; idx = g.index.to_numpy()[o]
        lo = np.searchsorted(ls, ls - CHI2_FLUX_DEX); hi = np.searchsorted(ls, ls + CHI2_FLUX_DEX, side="right")
        for k in range(len(ls)):
            if hi[k] - lo[k] >= 6:
                out[pos[idx[k]]] = 10 ** (lc[k] - np.median(lc[lo[k]:hi[k]]))
    return out


def chi2_outliers(meas: pd.DataFrame, chi2_max=None) -> np.ndarray:
    """True where ``chi2_ratio`` exceeds ``chi2_max`` (default ``CHI2_EXCESS``)."""
    return chi2_ratio(meas) > (CHI2_EXCESS if chi2_max is None else chi2_max)


def usable(meas: pd.DataFrame, chi2_max=None) -> pd.DataFrame:
    """Measurements without hard flags, with S/N above ``TIE_MIN_SNR`` and ``chi2_ratio`` below ``chi2_max``
    (default ``CHI2_EXCESS``); one per star and exposure (the one farthest from an image edge when a star was
    measured on two overlapping images).  Adds the column ``chi2_rel``."""
    if not len(meas):                                     # a file with a header only reads back without numeric columns
        return meas.assign(chi2_rel=np.nan)
    m = meas[((meas.flag.astype(int) & HARD_FLAGS) == 0) & (meas.snr >= TIE_MIN_SNR) & np.isfinite(meas.ra)].copy()
    m["chi2_rel"] = chi2_ratio(m)
    m = m[m.chi2_rel <= (CHI2_EXCESS if chi2_max is None else chi2_max)]
    return m.sort_values("edge", ascending=False).drop_duplicates(["exposure", "source_id"])


def _tie(meas, target, refs, tgt, x5, cfg, survey, extra=None, chi2_max=None):
    """Frame tie of image positions; returns (epochs, controls, blend controls)."""
    o = TIE[survey]; m = usable(meas, chi2_max)
    if extra is None:
        m = m[m.role != "blendctrl"]; R = refs
    else:
        R = pd.concat([refs, extra[[c for c in extra.columns if c in refs.columns]]], ignore_index=True)
    bset = set(extra.source_id) if extra is not None else set()
    eps, ctrl = [], []
    for key, g in m.groupby("exposure"):
        k = int(key) if survey == "ztf" else str(key)
        # The target's own measurement, by identifier.  Without it (not on the image, or rejected by ``usable``)
        # the exposure gives no epoch: the nearest other star, a neighbour an arcsecond away, must not be taken
        # for the target, as a tie that finds the target by position alone would take it.
        own = np.flatnonzero((g.source_id == target["source_id"]).to_numpy())
        if not len(own):
            continue
        e, c = frames.process_exposure(target, R, tgt, x5, g.ra.to_numpy(float), g.dec.to_numpy(float), float(g.mjd.median()), o["site"],
                                       str(g.band.iloc[0]), k, survey, cfg, mag_terms=o["mag_terms"], match_target_mas=o["match"],
                                       target_index=int(own[0]))
        if e:
            if survey == "ztf":
                e["seeing"] = float(g.fwhm_arcsec.median())
            t = g[g.source_id == target["source_id"]]
            if len(t):                                    # how well the scene model fits the target in this exposure
                e.update(chi2_rel=float(t.chi2_rel.iloc[0]), img_flag=int(t.flag.iloc[0]), fwhm=float(t.fwhm_arcsec.iloc[0]))
            eps.append(e); ctrl += c
    c = pd.DataFrame(ctrl)
    if not len(c):
        return pd.DataFrame(eps), c, c
    look = dict(zip(zip(m.exposure.astype(str), m.source_id), m.chi2_rel))
    c["chi2_rel"] = [look.get((str(k), s), np.nan) for k, s in zip(c.key, c.source_id)]
    isb = c.source_id.isin(bset)
    return pd.DataFrame(eps), c[~isb].reset_index(drop=True), c[isb].reset_index(drop=True)


def tie_ps1_images(meas, target, refs, tgt, x5, cfg: Config = Config()):
    """Pan-STARRS1 warp centroids, one frame per exposure (both sky cells of an exposure together)."""
    e, c, _ = _tie(meas, target, refs, tgt, x5, cfg, "ps1"); return e, c


def tie_sdss_images(meas, target, refs, tgt, x5, cfg: Config = Config()):
    """SDSS frame centroids, one frame per run, camera column and band."""
    e, c, _ = _tie(meas, target, refs, tgt, x5, cfg, "sdss"); return e, c


def tie_ztf_images(meas, target, refs, tgt, x5, cfg: Config = Config()):
    """ZTF science-image centroids, one frame per exposure, with the magnitude terms of ``frames.tie_ztf``."""
    e, c, _ = _tie(meas, target, refs, tgt, x5, cfg, "ztf"); return e, c


# ============================================================================================ blend controls
CATALOG = {"ps1": (frames.tie_ps1, "ps1_det.csv"), "sdss": (frames.tie_sdss, "sdss_cone.csv"), "ztf": (frames.tie_ztf, "ztf_psf.csv.gz")}


def _x5(name, wd):
    from .gaia_epoch import reduce_transits, single_star
    f = wd.path(name, "gaia_transits.csv")
    gt = pd.read_csv(f) if f.exists() else reduce_transits(pd.read_csv(wd.path(name, "epoch.csv")))
    return single_star(gt)


def _annotate(c, bc, source):
    if not len(c):
        return c
    c = c.merge(bc[["source_id", "nb_source_id", "nb_sep", "nb_dmag", "nb_ux", "nb_uy", "nb_has_pm", "dist"]], on="source_id", how="left")
    c["d_par"] = -(c.rx * c.nb_ux + c.ry * c.nb_uy)          # measured minus Gaia, along the direction to the neighbour
    c["d_perp"] = -(-c.rx * c.nb_uy + c.ry * c.nb_ux)
    c.insert(0, "source", source)
    return c


def blend_controls(name, target, wd: Workdir, cfg: Config = Config(), surveys=("ps1", "sdss", "ztf"), model="") -> dict:
    """Tie image and catalogue positions with the blend controls held out; write ``<name>_blendctrl_<survey>.csv``.

    Each row is one blend control in one exposure: ``source`` (image or catalog), the residual of
    ``frames.process_exposure`` (``rx, ry`` = Gaia minus measured), ``d_par`` (measured minus Gaia along the
    direction to the neighbour, positive = pulled towards it) and ``d_perp``.  Returns, per survey and
    source, the number of exposures tied and the scatter of the ordinary control stars.  ``model`` selects
    a comparison measurement file (``meas_<survey>_<model>``).
    """
    cone = pd.read_csv(wd.path(name, "gaia_cone.csv")); refs, tgt = frames.load_refs(cone, target, cfg)
    bc = select_blend_controls(cone, target, cfg); x5 = _x5(name, wd); summary = {}
    for sv in surveys:
        parts, s = [], {}
        mf = wd.path(name, "meas_%s%s.csv.gz" % (sv, "_" + model if model else ""))
        if mf.exists():
            e, c, b = _tie(pd.read_csv(mf), target, refs, tgt, x5, cfg, sv, extra=bc, chi2_max=np.inf)   # cut later, in the report
            parts.append(_annotate(b, bc, "image")); s["image"] = _ctrl_summary(e, c[c.chi2_rel <= CHI2_EXCESS] if len(c) else c)
        tie, need = CATALOG[sv]
        if wd.has(name, need) and not model:
            try:
                R = pd.concat([refs, bc[[k for k in bc.columns if k in refs.columns]]], ignore_index=True)
                e, c = tie(pd.read_csv(wd.path(name, need)), target, R, tgt, x5, cfg)
                isb = c.source_id.isin(set(bc.source_id)) if len(c) else np.zeros(0, bool)
                parts.append(_annotate(c[isb].reset_index(drop=True), bc, "catalog"))
                s["catalog"] = _ctrl_summary(e, c[~isb] if len(c) else c)
            except Exception as ex:
                s["catalog_error"] = "%s %s" % (type(ex).__name__, str(ex)[:80])
        parts = [p for p in parts if len(p)]
        if parts or mf.exists():
            (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()).to_csv(
                wd.path(name, "blendctrl_%s%s.csv" % (sv, "_" + model if model else "")), index=False)
        summary[sv] = s
    return summary


def _ctrl_summary(e, c):
    d = dict(epochs=int(len(e)))
    if len(e):
        d.update(sig_med=float(e.sig.median()), frame_rms_med=float(e.frame_rms.median()), n_ref_med=float(e.n_ref.median()))
    if len(c):
        d.update(n_ctrl=int(len(c)), ctrl_scatter_mas=float(frames.rob(np.concatenate([c.rx, c.ry]))),
                 ctrl_z=float(frames.rob(np.concatenate([c.rx / c.sig, c.ry / c.sig]))))
    return d


def blend_report(name, wd: Workdir, model="", chi2_max=None) -> pd.DataFrame:
    """Per survey and source (image, catalog): the bias of blend controls along the direction to their
    neighbour, overall, by whether the neighbour has a Gaia proper motion (``nb_pm``), and by separation and
    magnitude-difference bin.

    ``mean_par`` is the mean of ``d_par`` over all measurements (mas, positive = towards the neighbour) with
    its standard error ``sem_par`` (robust scatter / sqrt(n)); ``star_mean_par`` the median over stars of
    each star's mean; ``scat_par`` and ``scat_perp`` the robust scatter along and across.  ``scat_par`` of the
    image positions, compared with that of ordinary controls, is the error to give a blended target.
    """
    rows = []
    for sv in ("ps1", "sdss", "ztf"):
        f = wd.path(name, "blendctrl_%s%s.csv" % (sv, "_" + model if model else ""))
        if not f.exists() or f.stat().st_size < 10:
            continue
        t = pd.read_csv(f)
        if "chi2_rel" in t:                               # image measurements: the cut the target gets (catalogue rows have none)
            t = t[~(t.chi2_rel > (CHI2_EXCESS if chi2_max is None else chi2_max))]
        if not len(t):
            continue
        t["sep_bin"] = pd.cut(t.nb_sep, BLEND_SEP_BINS).astype(str); t["dmag_bin"] = pd.cut(t.nb_dmag, BLEND_DMAG_BINS).astype(str)
        t["nb_pm"] = np.where(t.nb_has_pm.astype(bool), "pm", "no_pm")
        for src, a in t.groupby("source"):
            groups = [(("any", "all", "all"), a)] + [((k, "all", "all"), q) for k, q in a.groupby("nb_pm")] + \
                [((k, sb, db), q) for (k, sb, db), q in a.groupby(["nb_pm", "sep_bin", "dmag_bin"])]
            for (pm, sb, db), g in groups:
                if not len(g):
                    continue
                per = g.groupby("source_id").d_par.mean()
                rows.append(dict(survey=sv, source=src, nb_pm=pm, sep_bin=sb, dmag_bin=db, n_star=int(g.source_id.nunique()), n_meas=int(len(g)),
                                 mean_par=float(g.d_par.mean()), sem_par=float(frames.rob(g.d_par) / np.sqrt(len(g))),
                                 star_mean_par=float(per.median()), scat_par=float(frames.rob(g.d_par)), scat_perp=float(frames.rob(g.d_perp)),
                                 mean_perp=float(g.d_perp.mean())))
    return pd.DataFrame(rows)
