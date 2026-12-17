"""Radial velocities of one target: Gaia DR4 RVS transits and public survey spectra.

Two sources of velocities, written to one table per target (``<name>_rv.csv``) for a joint fit of
astrometry and velocities:

``gaia_rvs``  One velocity per RVS transit, measured here from the DR4 epoch spectra with albireo
              (optional dependency: ``pip install longarc[rv]``).  The targets are faint (G_RVS 12.6 to
              14.6), where a single transit barely shows the lines, so each transit is reduced from its
              whole chi-square curve, not from its minimum: L(v) ~ exp(-(chi2(v) - min) / 2) on the
              velocity axis, ``rv`` = mean of L, ``sig`` = its standard deviation.  A transit whose curve
              is flat, or has two minima, then gets a wide ``sig`` by itself.  The curves are kept
              (``<name>_rvcurves.csv.gz``) for an exact fit later.
surveys       Every public per-visit velocity within a few arcsec: LAMOST DR11 LRS and MRS, APOGEE and BOSS
              (SDSS DR19 Milky Way Mapper; DR17 APOGEE as a fallback), SDSS/SEGUE (DR17 SSPP), GALAH DR4,
              RAVE DR6, Gaia-ESO DR5.1.  Each query fails soft.

Velocity scales differ by a few km/s between surveys.  ``ZERO_POINTS`` holds the offset of each survey
relative to the APOGEE / Gaia scale, with a prior width and a reference; the offset is *not* applied to
``rv`` but stored in ``zp``, ``zp_sig`` so a fit can treat it as a prior.  ``ERROR_FLOORS`` are added in
quadrature to ``sig`` by the fit, not here.

A user file ``<name>_rv_user.csv`` (columns ``bjd`` or ``t``, ``rv``, ``sig``, optional ``inst``) is merged
in, so new follow-up spectra enter the same way.

Hosts contacted: gea.esac.esa.int (Gaia archive), vizier.cfa.harvard.edu or vizier.cds.unistra.fr
(VizieR ASU), skyserver.sdss.org (SDSS SQL).
"""
from __future__ import annotations

import io
import json
import math
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

from . import archives
from .workdir import Workdir

C_KMS = 299792.458

# -- Gaia RVS transits ---------------------------------------------------------------------------------------
CURVE_STEP_KMS = 1.0          # velocity axis of the transit curves
CURVE_HALF_RANGE_KMS = 250.0  # about the Gaia mean velocity (or the minimum of the summed curves)
NUISANCE_ORDER = 2            # additive Chebyshev polynomial profiled at every trial velocity
MODE_DCHI2 = 6.0              # a local minimum within this of the best counts as a mode
MODE_PROMINENCE = 1.0         # ... when the curve rises by at least this between it and the next one
# A faint transit's curve can have a narrow spurious minimum far from the star's velocity, whose summary then
# has a small sig: about 1 to 5 per cent of transits at G_RVS 13 to 14.5.  Such a transit is flagged
# "far_from_stack" when its rv lies more than STACK_OUTLIER_KMS from the minimum of the summed curves of all
# transits and more than STACK_OUTLIER_Z of its sig.  60 km/s exceeds twice the semi-amplitude of any orbit
# longer than about 5 years around a 1 Msun star with a companion below 10 Msun, so long-period motion is kept.
STACK_OUTLIER_KMS = 60.0
STACK_OUTLIER_Z = 5.0
# Error scale of the per-transit sig, measured on 6 presumably constant DR4 stars (G_RVS 12.5 to 13.2, RUWE < 1.2,
# 29 to 61 RVS transits, published RV error < 1.5 km/s, rv_chisq_pvalue > 0.2, Teff 4300 to 6500 K; source_id
# 1676237401037181824, 2711311320938434304, 2134306142878435072, 1980182375347432832, 2000741765314067584,
# 2707326725158825600): over the 246 unflagged transits z = (rv - weighted mean) / sig has an rms of 0.97 and a
# robust (1.4826 MAD) width of 0.94, with 0.8% beyond 3; the published valid DR4 epoch velocities of the same
# stars give rms 0.94 on their own errors.  One transit (9.5 sigma, a narrow spurious minimum) is flagged
# far_from_stack; without that flag the rms would be 1.14.  Per star, the weighted mean minus the DR4 mean
# velocity was +0.99, +0.93, +0.29, -0.91, +1.52, +1.26 km/s (errors 0.8 to 1.5): a possible offset of about
# +0.7 km/s of these BOSZ-template velocities relative to DPAC's, hence the 1 km/s prior on the gaia_rvs zp.
# Not tested fainter than G_RVS 13.2, where most targets lie (13.4 to 14.6): there the curves are shallower
# and spurious minima more common, and a fit should allow for outliers or use the curves themselves.
GAIA_RVS_ERROR_SCALE = 1.0
GAIA_RVS_OUTLIER_FRACTION = 0.01   # beyond 3 sigma after the far_from_stack flag, constant stars
LIBRARIES = (  # (name, teff range, logg range, [M/H] range) of the BOSZ 2024 grids cut to the RVS range
    ("bosz2024-cool-rvs", (3200.0, 4000.0), (4.0, 5.5), (-1.0, 0.5)),
    ("bosz2024-fgk-rvs", (4000.0, 7000.0), (3.0, 5.0), (-1.0, 0.5)),
    ("bosz2024-hot-rvs", (7000.0, 10000.0), (3.5, 5.0), (-1.0, 0.5)),
)

# -- surveys -------------------------------------------------------------------------------------------------
VIZIER_ASU = ("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", "https://vizier.cds.unistra.fr/viz-bin/asu-tsv")
SKYSERVER = "https://skyserver.sdss.org/%s/SkyServerWS/SearchTools/SqlSearch"
LAMOST_NIGHT_MID_D = 0.67     # LRS gives only the integer MJD: local midnight at Xinglong is about MJD + 0.67
VIZIER_COLUMNS = {   # columns read from each VizieR table (names as in the VizieR ReadMe)
    "lamost_lrs": ("ObsID", "MJD", "RAJ2000", "DEJ2000", "snrg", "RV", "e_RV", "GaiaDR3"),
    "lamost_lrs_all": ("ObsID", "MJD", "RAJ2000", "DEJ2000", "snrg", "Class", "z", "e_z", "GaiaDR3"),
    "lamost_mrs": ("MObsID", "ObsID", "MJD", "LMJM", "RAJ2000", "DEJ2000", "snr", "RVbr1", "e_RVbr1", "fRVbr",
                   "RVlasp1", "e_RVlasp1", "RVr1", "e_RVr1", "RVb1", "e_RVb1", "GaiaDR3"),
    "galah": ("GALAH", "GaiaDR3", "MJD", "RAJ2000", "DEJ2000", "flagRed", "SNRpxCCD3", "RVcompNr", "RVcomp1",
              "e_RVcomp1"),
    "rave": ("ObsID", "RAJ2000", "DEJ2000", "HRV", "e_HRV", "S/N", "Obs.date", "Obs.st", "Obs.end"),
    "ges": ("CNAME", "RAJ2000", "DEJ2000", "RV", "e_RV", "SNR"),
}
SURVEYS = ("lamost_lrs", "lamost_mrs", "apogee", "boss", "segue", "galah", "rave", "ges")

# inst: (offset in km/s to ADD to the survey velocity to put it on the APOGEE DR17 / Gaia scale, width of the
# prior on that offset, reference).  Only differences between instruments matter to a fit.
ZERO_POINTS = {
    "gaia_rvs": (0.0, 1.0, "Measured here from the DR4 epoch spectra with BOSZ templates, not with the DPAC "
                 "pipeline: its zero point depends on the templates at a few tenths of a km/s (albireo report "
                 "gaia-dr4-rv-quality); on 6 constant stars these velocities ran +0.7 km/s above the DR4 means (see "
                 "GAIA_RVS_ERROR_SCALE); Li, Huang & Dong 2023 (RAA 23, 095016) put Gaia DR3 at -0.01 km/s."),
    "lamost_lrs": (4.6, 3.0, "Li, Huang & Dong 2023 (RAA, arXiv:2307.05291): LAMOST LRS zero point -4.57 km/s "
                   "relative to the APOGEE standards; Anguiano et al. 2018 (A&A 620, A76): APOGEE - LAMOST = "
                   "+4.54 km/s. Varies by release and fibre (3 km/s prior)."),
    "lamost_mrs": (0.0, 0.5, "Li, Huang & Dong 2023: the zero-point-corrected MRS velocities (rv_*1 columns, used "
                   "here) agree with the APOGEE standards with no offset and about 1 km/s scatter."),
    "apogee": (0.0, 0.2, "Reference scale (APOGEE DR17 RV standards, Li, Huang & Dong 2023)."),
    "boss": (0.0, 3.0, "SDSS DR19 documentation: XCSAO velocities agree with APOGEE in zero point (no number "
             "given); some plates drift by several km/s, hence 0 with a 3 km/s prior."),
    "segue": (0.0, 3.0, "SSPP ELODIE velocities; Yanny et al. 2009 (AJ 137, 4377) added a 7.3 km/s correction "
              "to put them on the standard scale, residual not quantified here: 0 with a 3 km/s prior."),
    "galah": (0.0, 0.2, "Li, Huang & Dong 2023: GALAH -0.03 km/s; Zwitter et al. 2021 (MNRAS 508, 4202): "
              "below 30 m/s from Gaia DR2 and APOGEE DR16."),
    "rave": (0.15, 0.35, "Li, Huang & Dong 2023: RAVE DR6 +0.15 km/s (sign: survey - reference); Steinmetz et "
             "al. 2020 (AJ 160, 82): RAVE DR6 - Gaia DR2 = -0.32 km/s."),
    "ges": (0.0, 0.5, "Hourihane et al. 2023 (A&A 676, A129): velocities already put on one scale with "
            "VRAD_OFFSET; residual offset to APOGEE not quantified here: 0 with 0.5 km/s."),
    "user": (0.0, 3.0, "Unknown instrument: 0 with a generous 3 km/s prior."),
}
# inst: error floor in km/s, added in quadrature to sig by the fit (pipeline systematics, jitter of giants)
ERROR_FLOORS = {
    "gaia_rvs": 0.5,    # DR4 per-transit calibration floor is of this order; ours is not calibrated below 0.5
    "lamost_lrs": 4.0,  # Zhang, Yuan & Tian 2026: 4.0 km/s dispersion between LRS repeats before correction
    "lamost_mrs": 1.0,  # Li, Huang & Dong 2023: 1.05 km/s scatter about the standards
    "apogee": 0.3,      # repeat precision ~0.07 km/s; floor absorbs jitter and pipeline differences
    "boss": 3.0,        # SDSS DR19 documentation: plate-to-plate drifts of several km/s
    "segue": 4.0,       # Yanny et al. 2009: about 4 km/s at g ~ 18 including systematics
    "galah": 0.3,       # Zwitter et al. 2021: ~0.1 km/s precision; floor for jitter and systematics
    "rave": 1.0,        # Steinmetz et al. 2020: 68% of RVs within 1.4 km/s, internal errors ~1 km/s
    "ges": 0.5,         # Hourihane et al. 2023: tenths of a km/s from the UVES/GIRAFFE setups
    "user": 0.0,
}

COLUMNS = ["t", "bjd", "rv", "sig", "inst", "zp", "zp_sig", "key", "snr", "flag", "source"]
SURVEY_COLUMNS = ["sep"]      # arcsec from the target position, for survey rows
GAIA_COLUMNS = ["transit_id", "v_mode", "dchi2", "n_modes", "deblended", "z_stack", "rv_pub", "rv_pub_err", "rv_pub_valid",
                "rv_pub_outlier_prob"]


def jyear(bjd):
    """Julian year of a barycentric Julian date (TDB)."""
    return 2000.0 + (np.asarray(bjd, dtype=float) - 2451545.0) / 365.25


def _err(e):
    return "%s %s" % (type(e).__name__, str(e)[:160])


# -- one transit curve ---------------------------------------------------------------------------------------
def summarize_curve(velocity, chi2, mode_dchi2=MODE_DCHI2, prominence=MODE_PROMINENCE) -> dict:
    """Gaussian summary of one chi-square curve by moment matching.

    With L(v) = exp(-(chi2(v) - min) / 2) on the (uniform) axis: ``rv`` its mean, ``sig`` its standard
    deviation, ``v_mode`` the velocity of the minimum, ``dchi2`` the median of the curve above its minimum
    (how strongly the transit shows the lines), ``n_modes`` the local minima within ``mode_dchi2`` of the best
    that are separated from each other by a rise of at least ``prominence``.  A curve that is flat over the
    axis gives ``sig`` near range / sqrt(12); one with two minima gives a ``sig`` that spans both.
    """
    v = np.asarray(velocity, dtype=float); c = np.asarray(chi2, dtype=float)
    ok = np.isfinite(c)
    if ok.sum() < 3:
        return dict(rv=np.nan, sig=np.nan, v_mode=np.nan, dchi2=np.nan, n_modes=0)
    v, c = v[ok], c[ok]
    d = c - c.min()
    w = np.exp(-0.5 * d)
    dv = np.gradient(v)                                   # trapezoid-like weights, also for a non-uniform axis
    p = w * dv / np.sum(w * dv)
    mean = float(np.sum(p * v))
    sig = float(math.sqrt(max(np.sum(p * (v - mean) ** 2), 0.0)))
    return dict(rv=mean, sig=sig, v_mode=float(v[np.argmin(d)]), dchi2=float(np.median(d)),
                n_modes=_count_modes(d, mode_dchi2, prominence))


def _count_modes(d, mode_dchi2, prominence):
    """Local minima of ``d`` below ``mode_dchi2``, each separated from the next by a rise >= ``prominence``."""
    from scipy.signal import find_peaks

    pad = np.concatenate([[-1e9], -d, [-1e9]])          # the ends may be minima too
    peaks, _ = find_peaks(pad, prominence=prominence)
    return int(np.sum(d[peaks - 1] <= mode_dchi2)) if len(peaks) else 1


# -- template ------------------------------------------------------------------------------------------------
def teff_from_bp_rp(bp_rp):
    """Dwarf colour-temperature relation of Mucciarelli, Bellazzini & Massari 2021 (A&A 653, A90), no reddening
    correction: only a fallback when DR4 gives no atmospheric parameters."""
    x = float(np.clip(bp_rp, 0.4, 3.0))
    return 5040.0 / (0.4929 + 0.5092 * x - 0.0353 * x * x)


def choose_template(info: dict, row: dict | None = None) -> dict:
    """The BOSZ library and labels for one star, and where the labels came from.

    In order: the parameters the RVS pipeline used for its own template (``rv_template_teff/logg/fe_h``), the
    DR4 ``gaia_source`` ``teff``, ``logg``, ``mh``, and the colour (Teff from ``bp_rp``, log g 4.5, solar).
    The labels are clipped to the library's grid and the clipping is recorded.
    """
    row = row or {}

    def num(d, k):
        try:
            x = float(d.get(k))
            return x if math.isfinite(x) else None
        except (TypeError, ValueError):
            return None

    teff, logg, mh = (num(info, "rv_template_teff"), num(info, "rv_template_logg"), num(info, "rv_template_fe_h"))
    origin = "rv_template"
    if teff is None:
        teff, logg, mh, origin = num(row, "teff"), num(row, "logg"), num(row, "mh"), "gaia_source"
    if teff is None:
        bp_rp = num(row, "bp_rp")
        if bp_rp is None:
            bp, rp = num(info, "phot_bp_mean_mag"), num(info, "phot_rp_mean_mag")
            bp_rp = bp - rp if bp is not None and rp is not None else 1.0
        teff, logg, mh, origin = teff_from_bp_rp(bp_rp), 4.5, 0.0, "bp_rp"
    logg = 4.5 if logg is None else logg
    mh = 0.0 if mh is None else mh
    want = dict(teff=teff, logg=logg, mh=mh)
    # cool giants are outside the cool grid (log g >= 4): use the FGK grid at its cool edge
    pick = [lib for lib in LIBRARIES if lib[1][0] <= teff < lib[1][1] and lib[2][0] <= logg <= lib[2][1]]
    if not pick:
        pick = [min(LIBRARIES, key=lambda lib: max(lib[1][0] - teff, teff - lib[1][1], 0) / 250.0
                    + max(lib[2][0] - logg, logg - lib[2][1], 0) / 0.5)]
    name, tr, gr, mr = pick[0]
    labels = dict(teff=float(np.clip(teff, *tr)), logg=float(np.clip(logg, *gr)), mh=float(np.clip(mh, *mr)))
    clipped = {k: round(want[k], 3) for k in labels if abs(labels[k] - want[k]) > 1e-6}
    return dict(library=name, labels=labels, origin=origin, requested=want, clipped=clipped)


# -- Gaia RVS ------------------------------------------------------------------------------------------------
def _albireo():
    try:
        import albireo
        from albireo import gaia_dr4
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("Gaia RVS epoch velocities need albireo: pip install longarc[rv]") from e
    return albireo, gaia_dr4


def _published_epochs(gaia_dr4, source_id):
    """DR4 ``rvs_epoch_parameters_single`` of the source, by transit_id (empty when not published)."""
    import csv

    txt = gaia_dr4.datalink_tables([int(source_id)], "EPOCH_PARAMETERS_RVS_SINGLE").get(int(source_id), "")
    if not txt:
        return pd.DataFrame()
    d = pd.DataFrame(list(csv.DictReader(io.StringIO(txt))))
    out = pd.DataFrame(dict(transit_id=d.transit_id.astype("int64"),
                            rv_pub=pd.to_numeric(d.radial_velocity, errors="coerce"),
                            rv_pub_err=pd.to_numeric(d.radial_velocity_error, errors="coerce"),
                            rv_pub_valid=d.rv_validity_flag.astype(str).str.lower().eq("true"),
                            rv_pub_outlier_prob=pd.to_numeric(d.get("rv_outlier_probability"), errors="coerce")))
    return out.drop_duplicates("transit_id")


def _curves(src, gaia_dr4, template, axis, nuisance_order):
    from albireo.forward import PER_EPOCH

    return src.velocity_curves(template, axis, lsf_sigma_v={gaia_dr4.INSTRUMENT: PER_EPOCH},
                               nuisance_order=nuisance_order)


def gaia_rvs_epochs(source_id, gaia_row: dict | None = None, step=CURVE_STEP_KMS, half_range=CURVE_HALF_RANGE_KMS,
                    nuisance_order=NUISANCE_ORDER, curves_out=None) -> tuple[pd.DataFrame, dict]:
    """Per-transit Gaia DR4 RVS velocities of one source, from its epoch spectra.

    ``gaia_row`` holds the source's ``gaiadr4.gaia_source`` values (``radial_velocity``,
    ``radial_velocity_error``, ``teff``, ``logg``, ``mh``, ``bp_rp``); it is queried when not given.  The
    axis is ``step`` km/s wide, ``half_range`` either side of the Gaia mean velocity, or of the minimum of
    the summed curves on a first wide pass when there is none.  Velocities are converted to c z (albireo's
    axis is the relativistic radial velocity; the difference is below 0.1 km/s here).  Returns the rows of
    ``<name>_rv.csv`` for inst ``gaia_rvs`` and an info dict; writes the curves to ``curves_out`` (long
    format: transit_id, bjd, velocity, chi2 above the transit's minimum) when given.
    """
    ab, gaia_dr4 = _albireo()
    from albireo.grids import LogGrid
    from albireo.todcor import Template

    sid = int(source_id)
    if gaia_row is None:
        gaia_row = _gaia_rows([sid]).get(sid, {})
    info = dict(source_id=sid)
    src = ab.fetch_gaia_dr4(sid, double=False)
    info.update({k: src.info.get(k) for k in ("has_epoch_rvs", "grvs_mag", "rv_nb_transits", "rv_template_teff",
                                              "rv_template_logg", "rv_template_fe_h", "rv_assumed_sb2",
                                              "fraction_double_lined", "rv_chisq_pvalue", "rv_amplitude_robust")})
    if not src.info.get("has_epoch_rvs") or src.spectra is None:
        info["gaia_rvs_note"] = "no epoch spectra published"
        return _frame([]), info
    tpl = choose_template(src.info, gaia_row)
    info["template"] = tpl
    lib = ab.fetch_library(tpl["library"], progress=False)
    rv0 = gaia_row.get("radial_velocity")
    rv0 = float(rv0) if rv0 is not None and np.isfinite(float(rv0)) else None
    dataset = src.dataset()
    margin = abs(rv0 or 0.0) + max(half_range, 500.0) + 200.0   # both passes, plus room for the per-epoch LSF
    grid = LogGrid.covering(dataset, 2.0, v_margin_kms=margin, lsf_sigma_kms=30.0)
    template = Template.from_library("star", lib, tpl["labels"], grid=grid, medium="vacuum",
                                     resolving_power=lib.resolving_power)
    if rv0 is None:                                       # first pass: where do the summed curves put the star?
        wide = np.arange(-500.0, 500.01, 5.0)
        c = _curves(src, gaia_dr4, template, wide, nuisance_order)
        s = np.nansum(c.chi2 - np.nanmin(c.chi2, axis=1, keepdims=True), axis=0)
        centre, info["axis_centre_origin"] = float(wide[np.argmin(s)]), "summed curves"
    else:
        centre, info["axis_centre_origin"] = round(rv0), "gaia mean rv"
    axis = np.arange(centre - half_range, centre + half_range + 0.5 * step, step)
    curves = _curves(src, gaia_dr4, template, axis, nuisance_order)
    beta = axis / C_KMS
    vz = C_KMS * (np.sqrt((1.0 + beta) / (1.0 - beta)) - 1.0)   # c z of each trial velocity
    info.update(axis=[float(axis[0]), float(axis[-1]), float(step)], excluded=dict(curves.excluded),
                n_transits_spectra=int(len(src.spectra.transit_id)))
    rows, long = [], []
    flags = curves.flag if curves.flag is not None else np.zeros(len(curves.epoch_id), bool)
    for k, tid in enumerate(curves.epoch_id):
        c = np.asarray(curves.chi2[k], dtype=float)
        s = summarize_curve(vz, c)
        rows.append(dict(bjd=float(curves.bjd[k]), rv=s["rv"], sig=s["sig"], inst="gaia_rvs", key="gaia:%s" % tid,
                         snr=np.nan, flag=curves.status[k] or "", source="gaiadr4.rvs_epoch_spectrum (albireo)",
                         transit_id=int(tid), v_mode=s["v_mode"], dchi2=s["dchi2"], n_modes=s["n_modes"],
                         deblended=bool(flags[k])))
        if np.isfinite(c).any():
            long.append(pd.DataFrame(dict(transit_id=str(tid), bjd=float(curves.bjd[k]), velocity=np.round(vz, 4),
                                          chi2=np.round(c - np.nanmin(c), 4))))
    df = _frame(rows)
    if long:                                              # the star's velocity from all transits together
        summed = pd.concat(long).groupby("velocity").chi2.sum()
        v_stack = float(summed.idxmin()); info["v_stack"] = v_stack
        info["v_stack_dchi2"] = float(summed.median() - summed.min())
        df["z_stack"] = (df.rv - v_stack) / df.sig
        far = (df.flag == "") & ((df.rv - v_stack).abs() > STACK_OUTLIER_KMS) & (df.z_stack.abs() > STACK_OUTLIER_Z)
        df.loc[far, "flag"] = "far_from_stack"; info["n_far_from_stack"] = int(far.sum())
    try:
        pub = _published_epochs(gaia_dr4, sid)
        info["published_epoch_rvs"] = int(len(pub))
        if len(pub):
            df = df.drop(columns=[c for c in pub.columns if c != "transit_id"]).merge(pub, on="transit_id", how="left")
    except Exception as e:
        info["published_epoch_rvs_error"] = _err(e)
    if curves_out is not None and long:
        pd.concat(long, ignore_index=True).to_csv(curves_out, index=False, compression="gzip")
    good = df[(df.flag == "") & np.isfinite(df.sig) & (df.sig > 0)]
    if len(good):
        w = 1.0 / good.sig ** 2
        info.update(n_curves=int(len(good)), median_sig=float(good.sig.median()),
                    wmean_rv=float(np.sum(w * good.rv) / np.sum(w)), wmean_rv_err=float(1.0 / math.sqrt(np.sum(w))),
                    span_yr=float(jyear(good.bjd).max() - jyear(good.bjd).min()))
    return _frame(df), info


# -- Gaia catalogue rows -------------------------------------------------------------------------------------
GAIA_SOURCE_COLUMNS = ("source_id, radial_velocity, radial_velocity_error, rv_nb_transits, grvs_mag, teff, logg, mh, "
                       "bp_rp, ruwe, phot_g_mean_mag")
NSS_TABLES = ("nss_two_body_orbit", "nss_non_linear_spectro", "rvs_two_body_orbit", "vari_rad_vel_statistics")


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _gaia_rows(ids) -> dict:
    d = archives.gaia_tap("SELECT %s FROM gaiadr4.gaia_source WHERE source_id IN (%s)"
                          % (GAIA_SOURCE_COLUMNS, ",".join(str(int(i)) for i in ids)), tries=3)
    return {int(r["source_id"]): {k: _clean(v) for k, v in r.items()} for r in d.to_dict("records")}


def _nss_rows(sid) -> dict:
    out = {}
    for t in NSS_TABLES:
        try:
            d = archives.gaia_tap("SELECT * FROM gaiadr4.%s WHERE source_id = %d" % (t, int(sid)), tries=3)
            out[t] = [{k: _clean(v) for k, v in r.items()} for r in d.to_dict("records")]
        except Exception as e:
            out[t + "_error"] = _err(e)
    return out


# -- survey queries ------------------------------------------------------------------------------------------
def _bjd_from_mjd_utc(mjd, ra, dec, scale="utc"):
    """BJD (TDB) of times given as MJD in UTC (or TAI), for a star at ra, dec (degrees); geocentric."""
    from astropy import units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time

    mjd = np.atleast_1d(np.asarray(mjd, dtype=float))
    out = np.full(mjd.shape, np.nan)
    ok = np.isfinite(mjd)
    if ok.any():
        t = Time(mjd[ok], format="mjd", scale=scale, location=EarthLocation.from_geocentric(0, 0, 0, unit=u.m))
        ltt = t.light_travel_time(SkyCoord(ra * u.deg, dec * u.deg), kind="barycentric")
        out[ok] = (t.tdb + ltt).jd
    return out


def vizier_cone(table, ra, dec, radius_arcsec, columns, timeout=90) -> pd.DataFrame:
    """The given columns of a VizieR table within ``radius_arcsec`` (ASU tab-separated, CfA mirror first)."""
    q = urllib.parse.urlencode({"-source": table, "-c": "%.7f %+.7f" % (ra, dec), "-c.rs": "%.2f" % radius_arcsec,
                                "-out": ",".join(columns), "-out.max": "5000", "-oc.form": "d"})
    last = None
    for url in VIZIER_ASU:
        try:
            txt = archives.http_get(url + "?" + q, timeout=timeout, tries=2, pause=5).decode("utf-8", "replace")
            return _parse_asu(txt)
        except Exception as e:
            last = e
    raise last


def _parse_asu(txt) -> pd.DataFrame:
    lines = [ln for ln in txt.splitlines() if ln and not ln.startswith("#")]
    if not lines:
        return pd.DataFrame()
    header = lines[0].split("\t")
    body = [ln for ln in lines[3:] if ln.strip()]       # header, units, dashes, rows
    d = pd.read_csv(io.StringIO("\n".join(["\t".join(header)] + body)), sep="\t", dtype=str) if body else \
        pd.DataFrame(columns=header)
    return d.apply(lambda s: s.str.strip())


def skyserver(release, sql, timeout=120) -> pd.DataFrame:
    """Anonymous SDSS SkyServer SQL query (``release`` dr17 or dr19) as a DataFrame."""
    u = SKYSERVER % release + "?" + urllib.parse.urlencode(dict(cmd=sql, format="csv"))
    txt = archives.http_get(u, timeout=timeout, tries=3, pause=5).decode("utf-8", "replace")
    if not txt.startswith("#Table"):
        raise IOError("SkyServer answered: " + " ".join(txt[:300].split()))
    return pd.read_csv(io.StringIO(txt.split("\n", 1)[1]), dtype=str)


def _num(d, col):
    if col not in d:
        return np.full(len(d), np.nan)
    return np.array(pd.to_numeric(d[col], errors="coerce"), dtype=float)


def _sep(d, ra, dec, rac="RAJ2000", dec_c="DEJ2000"):
    a, b = _num(d, rac), _num(d, dec_c)
    return 3600.0 * np.hypot((a - ra) * np.cos(np.radians(dec)), b - dec)


def _box(ra, dec, r_deg):
    dra = r_deg / max(math.cos(math.radians(dec)), 1e-3)
    return "ra between %.7f and %.7f and dec between %.7f and %.7f" % (ra - dra, ra + dra, dec - r_deg, dec + r_deg)


def _rows(inst, d, mjd, rv, sig, key, snr, flag, source, ra, dec, sep, scale="utc"):
    if not len(d):
        return []
    bjd = _bjd_from_mjd_utc(mjd, ra, dec, scale=scale)
    zp, zs, _ = ZERO_POINTS[inst]
    return [dict(bjd=bjd[i], rv=rv[i], sig=sig[i], inst=inst, zp=zp, zp_sig=zs, key=key[i], snr=snr[i],
                 flag=flag[i], source=source, sep=sep[i]) for i in range(len(d))]


def _q_lamost_lrs(ra, dec, r):
    d = vizier_cone("V/162/dr11sl", ra, dec, r, VIZIER_COLUMNS["lamost_lrs"])
    out = _rows("lamost_lrs", d, _num(d, "MJD") + LAMOST_NIGHT_MID_D, _num(d, "RV"), _num(d, "e_RV"),
                ["lamost_lrs:%s" % x for x in d.get("ObsID", [])], _num(d, "snrg"),
                ["" if np.isfinite(v) and v > -9000 else "no_rv" for v in _num(d, "RV")], "V/162/dr11sl", ra, dec, _sep(d, ra, dec))
    seen = set(d.get("ObsID", []))
    g = vizier_cone("V/162/dr11l", ra, dec, r, VIZIER_COLUMNS["lamost_lrs_all"])              # spectra outside the AFGK catalogue: c z of the pipeline
    if len(g):
        g = g[~g.ObsID.isin(seen) & g.get("Class", pd.Series("STAR", index=g.index)).fillna("STAR").str.startswith("STAR")]
        z, ez = _num(g, "z"), _num(g, "e_z")
        ok = np.isfinite(z) & (z > -9000) & np.isfinite(ez) & (ez > 0)
        out += _rows("lamost_lrs", g, _num(g, "MJD") + LAMOST_NIGHT_MID_D, C_KMS * z, C_KMS * ez,
                     ["lamost_lrs:%s" % x for x in g.ObsID], _num(g, "snrg"), ["" if o else "no_rv" for o in ok],
                     "V/162/dr11l (c z)", ra, dec, _sep(g, ra, dec))
    return out


def _q_lamost_mrs(ra, dec, r):
    d = vizier_cone("V/162/dr11sm", ra, dec, r, VIZIER_COLUMNS["lamost_mrs"])   # one row per spectrum (night)
    if not len(d):
        return []
    rv, sig, src = _num(d, "RVbr1"), _num(d, "e_RVbr1"), np.array(["RVbr1"] * len(d), dtype=object)
    for alt in ("RVlasp1", "RVr1", "RVb1"):                 # zero-point-corrected values only
        m = ~np.isfinite(rv)
        rv[m], sig[m], src[m] = _num(d, alt)[m], _num(d, "e_" + alt)[m], alt
    fl = _num(d, "fRVbr")
    flag = ["" if np.isfinite(rv[i]) and np.isfinite(sig[i]) else "no_rv" for i in range(len(d))]
    flag = [f or ("frv=%d" % fl[i] if np.isfinite(fl[i]) and fl[i] != 0 else "") for i, f in enumerate(flag)]
    mjd = _num(d, "LMJM") / 1440.0 - 8.0 / 24.0             # local (Beijing, UTC+8) modified Julian minute -> MJD UTC
    mjd = np.where(np.isfinite(mjd), mjd, _num(d, "MJD") + LAMOST_NIGHT_MID_D)   # the parameter table has only MJD
    return _rows("lamost_mrs", d, mjd, rv, sig, ["lamost_mrs:%s" % x for x in d.MObsID], _num(d, "snr"), flag,
                 "V/162/dr11sm", ra, dec, _sep(d, ra, dec))


def _q_apogee(ra, dec, r):
    try:
        d = skyserver("dr19", "select sdss_id, release, telescope, date_obs, mjd, ra, dec, v_rad, e_v_rel, snr, "
                      "spectrum_flags from mwm_apogee_allvisit where " + _box(ra, dec, r / 3600.0))
        source = "SDSS DR19 mwm_apogee_allvisit"
        t = pd.to_datetime(d.date_obs, errors="coerce") if len(d) else pd.Series([], dtype="datetime64[ns]")
        mjd = (t - pd.Timestamp("1858-11-17")).dt.total_seconds().to_numpy(float) / 86400.0 if len(d) else np.array([])
        rv, sig, fl = _num(d, "v_rad"), _num(d, "e_v_rel"), _num(d, "spectrum_flags")
        key = ["apogee:%s:%s:%s:%s" % x for x in zip(d.sdss_id, d.telescope, d.mjd, d.date_obs)] if len(d) else []
    except Exception as e:                                   # DR17 visits as a fallback
        d = skyserver("dr17", "select v.visit_id, cast(v.jd as decimal(18,6)) as jd, s.ra, s.dec, v.vhelio, v.vrelerr, "
                      "v.snr, v.starflag from apogeeVisit v join apogeeStar s on s.apogee_id = v.apogee_id and "
                      "s.telescope = v.telescope where s." + _box(ra, dec, r / 3600.0).replace(" dec ", " s.dec "))
        source = "SDSS DR17 apogeeVisit (DR19 failed: %s)" % _err(e)[:60]
        mjd, rv, sig, fl = _num(d, "jd") - 2400000.5, _num(d, "vhelio"), _num(d, "vrelerr"), _num(d, "starflag")
        key = ["apogee:%s" % x for x in d.get("visit_id", [])]
    bad = 1 | 8 | 16                                         # BAD_PIXELS, VERY_BRIGHT_NEIGHBOR, LOW_SNR (DR17 STARFLAG)
    flag = ["no_rv" if not (np.isfinite(rv[i]) and np.isfinite(sig[i]) and abs(rv[i]) < 9000) else
            ("flags=%d" % fl[i] if np.isfinite(fl[i]) and int(fl[i]) & bad else "") for i in range(len(d))]
    return _rows("apogee", d, mjd, rv, sig, key, _num(d, "snr"), flag, source, ra, dec, _sep(d, ra, dec, "ra", "dec"))


def _q_boss(ra, dec, r):
    d = skyserver("dr19", "select sdss_id, release, telescope, mjd, cast(tai_beg as decimal(20,3)) as tai_beg, "
                  "cast(tai_end as decimal(20,3)) as tai_end, ra, dec, xcsao_v_rad, xcsao_e_v_rad, snr, zwarning_flags "
                  "from mwm_boss_allvisit where " + _box(ra, dec, r / 3600.0))
    mjd = 0.5 * (_num(d, "tai_beg") + _num(d, "tai_end")) / 86400.0
    rv, sig, zw = _num(d, "xcsao_v_rad"), _num(d, "xcsao_e_v_rad"), _num(d, "zwarning_flags")
    flag = ["no_rv" if not (np.isfinite(rv[i]) and np.isfinite(sig[i]) and abs(rv[i]) < 9000) else
            ("zwarning=%d" % zw[i] if np.isfinite(zw[i]) and zw[i] != 0 else "") for i in range(len(d))]
    key = ["boss:%s:%s:%s" % x for x in zip(d.sdss_id, d.mjd, d.tai_beg)] if len(d) else []
    return _rows("boss", d, mjd, rv, sig, key, _num(d, "snr"), flag, "SDSS DR19 mwm_boss_allvisit", ra, dec,
                 _sep(d, ra, dec, "ra", "dec"), scale="tai")


def _q_segue(ra, dec, r):
    d = skyserver("dr17", "select s.specobjid, s.mjd, s.plate, s.fiberid, s.ra, s.dec, x.tai, p.elodiervfinal, "
                  "p.elodiervfinalerr, p.snr, s.zwarning from specObjAll s join sppParams p on p.specobjid = "
                  "s.specobjid join plateX x on x.plateid = s.plateid where s." + _box(ra, dec, r / 3600.0).replace(" dec ", " s.dec "))
    rv, sig = _num(d, "elodiervfinal"), _num(d, "elodiervfinalerr")
    flag = ["no_rv" if not (np.isfinite(rv[i]) and rv[i] > -9000 and sig[i] > 0) else "" for i in range(len(d))]
    return _rows("segue", d, _num(d, "tai") / 86400.0, rv, sig, ["segue:%s" % x for x in d.get("specobjid", [])],
                 _num(d, "snr"), flag, "SDSS DR17 specObjAll + sppParams", ra, dec, _sep(d, ra, dec, "ra", "dec"), scale="tai")


def _q_galah(ra, dec, r):
    d = vizier_cone("J/other/PASA/42.51/allspec", ra, dec, r, VIZIER_COLUMNS["galah"])
    rv, sig, nr, fr = _num(d, "RVcomp1"), _num(d, "e_RVcomp1"), _num(d, "RVcompNr"), _num(d, "flagRed")
    flag = ["no_rv" if not (np.isfinite(rv[i]) and np.isfinite(sig[i])) else
            ("flag_red=%d" % fr[i] if np.isfinite(fr[i]) and fr[i] != 0 else
             ("rv_comp_nr=%d" % nr[i] if np.isfinite(nr[i]) and nr[i] > 1 else "")) for i in range(len(d))]
    return _rows("galah", d, _num(d, "MJD"), rv, sig, ["galah:%s" % x for x in d.get("GALAH", [])], _num(d, "SNRpxCCD3"),
                 flag, "J/other/PASA/42.51/allspec (GALAH DR4)", ra, dec, _sep(d, ra, dec))


def _q_rave(ra, dec, r):
    d = vizier_cone("III/283/ravedr6", ra, dec, r, VIZIER_COLUMNS["rave"])
    if not len(d):
        return []
    mjd = np.full(len(d), np.nan)
    for i, (day, t0, t1) in enumerate(zip(d.get("Obs.date", [""] * len(d)), d.get("Obs.st", [""] * len(d)),
                                          d.get("Obs.end", [""] * len(d)))):
        try:
            base = (pd.Timestamp(str(day).replace(":", "-")) - pd.Timestamp("1858-11-17")).days
            hh = [pd.to_timedelta(str(x)).total_seconds() / 86400.0 for x in (t0, t1)]
            mjd[i] = base + 0.5 * (hh[0] + hh[1] + (1.0 if hh[1] < hh[0] else 0.0))   # UT start and end
        except Exception:
            try:
                mjd[i] = (pd.Timestamp(str(day).replace(":", "-")) - pd.Timestamp("1858-11-17")).days + 0.58
            except Exception:
                pass
    rv, sig = _num(d, "HRV"), _num(d, "e_HRV")
    flag = ["" if np.isfinite(rv[i]) and np.isfinite(sig[i]) and np.isfinite(mjd[i]) else "no_rv" for i in range(len(d))]
    return _rows("rave", d, mjd, rv, sig, ["rave:%s" % x for x in d.get("ObsID", [])], _num(d, "S/N"), flag,
                 "III/283/ravedr6", ra, dec, _sep(d, ra, dec))


def _q_ges(ra, dec, r):
    d = vizier_cone("J/A+A/676/A129/catalog", ra, dec, r, VIZIER_COLUMNS["ges"])   # one combined velocity per star, no epoch
    rv, sig = _num(d, "RV"), _num(d, "e_RV")
    flag = ["no_epoch" for _ in range(len(d))]
    key = ["ges:%s" % x for x in (d.CNAME if "CNAME" in d else d.index.astype(str))]
    return _rows("ges", d, np.full(len(d), np.nan), rv, sig, key, _num(d, "SNR"), flag, "J/A+A/676/A129 (GES DR5.1)",
                 ra, dec, _sep(d, ra, dec))


QUERIES = dict(lamost_lrs=_q_lamost_lrs, lamost_mrs=_q_lamost_mrs, apogee=_q_apogee, boss=_q_boss, segue=_q_segue,
               galah=_q_galah, rave=_q_rave, ges=_q_ges)


def survey_rvs(ra, dec, source_id=None, radius_arcsec=2.0, surveys=SURVEYS) -> pd.DataFrame:
    """Every public per-visit velocity within ``radius_arcsec`` of (ra, dec), one row per spectrum.

    Positions are matched as published (survey epochs 2000 to 2024); a star moving faster than about
    0.1 arcsec/yr may need a larger radius, and the ``sep`` column (arcsec) shows how close each row is.
    Each survey fails soft: ``df.attrs["errors"]`` maps the survey to its error, ``df.attrs["counts"]`` to
    the rows found.  ``source_id`` is recorded only.
    """
    rows, errors, counts = [], {}, {}
    for s in surveys:
        try:
            r = QUERIES[s](float(ra), float(dec), float(radius_arcsec))
            rows += r; counts[s] = len(r)
        except Exception as e:
            errors[s] = _err(e)
    df = _frame(rows)
    df.attrs.update(errors=errors, counts=counts, source_id=source_id)
    return df


# -- table helpers -------------------------------------------------------------------------------------------
def _frame(rows) -> pd.DataFrame:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    for c in COLUMNS + GAIA_COLUMNS + SURVEY_COLUMNS:
        if c not in df:
            df[c] = np.nan if c not in ("inst", "key", "flag", "source") else ""
    df["t"] = jyear(df["bjd"])
    for c in ("zp", "zp_sig"):
        miss = df[c].isna()
        df.loc[miss, c] = [ZERO_POINTS.get(i, ZERO_POINTS["user"])[0 if c == "zp" else 1] for i in df.loc[miss, "inst"]]
    df["flag"] = df["flag"].fillna("").astype(str)
    extra = [c for c in df.columns if c not in COLUMNS + GAIA_COLUMNS + SURVEY_COLUMNS]
    return df[COLUMNS + GAIA_COLUMNS + SURVEY_COLUMNS + extra].reset_index(drop=True)


def read_user_rv(path) -> pd.DataFrame:
    """A user file of velocities: ``bjd`` (or ``t``, Julian year), ``rv``, ``sig`` and optional ``inst``, ``key``."""
    u = pd.read_csv(path)
    if "bjd" not in u:
        if "t" not in u:
            raise ValueError("%s needs a bjd or t column" % path)
        u["bjd"] = 2451545.0 + (u["t"].astype(float) - 2000.0) * 365.25
    for c in ("rv", "sig"):
        if c not in u:
            raise ValueError("%s needs a %s column" % (path, c))
    u["inst"] = u["inst"].astype(str) if "inst" in u else "user"
    if "key" not in u:
        u["key"] = ["user:%d" % i for i in range(len(u))]
    u["flag"] = u["flag"].fillna("").astype(str) if "flag" in u else ""
    u["source"] = Path(path).name
    keep = [c for c in u.columns if c != "t"]
    return _frame(u[keep])


# -- one target ----------------------------------------------------------------------------------------------
def fetch_rv(name, target, wd: Workdir, which=("gaia_rvs", "surveys"), force=False, gaia_row=None) -> dict:
    """Velocities of one target into ``<name>_rv.csv`` and ``<name>_rv.json``; returns the info dict.

    ``which`` selects the Gaia RVS transits and/or the survey queries.  Nothing is done when the json exists
    unless ``force``.  A file ``<name>_rv_user.csv`` is merged in.  The json records what was queried and
    what failed, the template, Gaia's mean velocity, its error and transit count, and any DR4 row of the
    source in ``nss_two_body_orbit``, ``nss_non_linear_spectro``, ``rvs_two_body_orbit`` and
    ``vari_rad_vel_statistics``.  The returned dict also says whether this call wrote the velocities
    (``fetched``; false when the stored json was returned), so that a caller knows if a fit is out of date.
    """
    fj = wd.path(name, "rv.json")
    if fj.exists() and not force:
        return dict(json.loads(fj.read_text()), fetched=False)
    sid, ra, dec = int(target["source_id"]), float(target["ra"]), float(target["dec"])
    info = dict(name=name, source_id=sid, which=list(which), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    parts = []
    if gaia_row is None:
        try:
            gaia_row = _gaia_rows([sid]).get(sid, {})
        except Exception as e:
            info["gaia_source_error"] = _err(e); gaia_row = {}
    info["gaia_source"] = gaia_row
    if "gaia_rvs" in which:
        t0 = time.time()
        try:
            g, gi = gaia_rvs_epochs(sid, gaia_row=gaia_row, curves_out=wd.path(name, "rvcurves.csv.gz"))
            parts.append(g); info["gaia_rvs"] = gi
            if "wmean_rv" in gi and gaia_row.get("radial_velocity") is not None:
                gi["wmean_minus_gaia"] = gi["wmean_rv"] - float(gaia_row["radial_velocity"])
        except Exception as e:
            info["gaia_rvs_error"] = _err(e)
        info["t_gaia_rvs"] = round(time.time() - t0, 1)
        info["nss"] = _nss_rows(sid)
    if "surveys" in which:
        t0 = time.time()
        s = survey_rvs(ra, dec, source_id=sid)
        parts.append(s); info.update(survey_counts=s.attrs.get("counts", {}), survey_errors=s.attrs.get("errors", {}))
        info["t_surveys"] = round(time.time() - t0, 1)
    fu = wd.path(name, "rv_user.csv")
    if fu.exists():
        try:
            u = read_user_rv(fu); parts.append(u); info["user_rows"] = len(u)
        except Exception as e:
            info["user_error"] = _err(e)
    parts = [p for p in parts if len(p)]
    df = _frame(pd.concat(parts, ignore_index=True)) if parts else _frame([])
    df = df.sort_values(["inst", "bjd"], kind="stable").reset_index(drop=True)
    df.to_csv(wd.path(name, "rv.csv"), index=False)
    info["rows"] = df.groupby("inst").size().to_dict() if len(df) else {}
    info["usable"] = df[df.flag == ""].groupby("inst").size().to_dict() if len(df) else {}
    fj.write_text(json.dumps(info, indent=1, default=_clean))
    return dict(info, fetched=True)


def load_rv(name, wd: Workdir):
    """``<name>_rv.csv`` as a DataFrame (flag as text, empty when usable), or None when absent."""
    f = wd.path(name, "rv.csv")
    if not f.exists():
        return None
    d = pd.read_csv(f, dtype={"key": str, "flag": str, "inst": str, "source": str})
    d["flag"] = d["flag"].fillna("")
    return d
