"""Gaia DR4 epoch astrometry: from the archive's per-CCD file to one along-scan offset per transit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .orbit import T_REF

YEAR_NS = 365.25 * 86400e9
BAD_CCD_FLAGS = 0x50


def parse_arr(s):
    """The epoch file stores per-CCD values as '(a, b, ...)'; returns floats, with true/false as 1/0."""
    out = []
    for t in str(s)[1:-1].split(","):
        t = t.strip()
        out.append(np.nan if t in ("NaN", "null", "") else 1.0 if t == "true" else 0.0 if t == "false" else float(t))
    return np.array(out)


def tcb_ns_to_jyear(ns):
    """Gaia on-board time (nanoseconds since J2010.0 TCB) to Julian year."""
    return 2010.0 + np.asarray(ns, float) / YEAR_NS


def mjd_to_jyear(mjd):
    return 2000.0 + (np.asarray(mjd, float) - 51544.5) / 365.25


def reduce_transits(epoch: pd.DataFrame) -> pd.DataFrame:
    """One weighted-mean along-scan offset per transit.

    Transits flagged as multi-peaked or blended are dropped.  Within a transit only astrometric-field CCDs
    used by the Gaia solution, without the processing flags in ``BAD_CCD_FLAGS`` and within 5 sigma of the
    transit median are kept; at least three must remain.  Offsets are in mas relative to the fixed
    (ra0, dec0) of the file; times are barycentric Julian years.
    """
    rows = []
    for r in epoch.itertuples():
        if bool(r.multipeak) or bool(r.blended):
            continue
        al, er = parse_arr(r.centroid_pos_al), parse_arr(r.centroid_pos_error_al)
        used = parse_arr(r.used_by_agis_al) > 0.5
        flg = np.nan_to_num(parse_arr(r.ccd_proc_flags)).astype(np.int64)
        tns, th = parse_arr(r.obs_time_tcb), parse_arr(r.scan_pos_angle)
        ok = used & np.isfinite(al) & np.isfinite(er) & ((flg & BAD_CCD_FLAGS) == 0)
        ok[0] = False                                    # the first entry is the sky mapper, not an astrometric CCD
        if ok.sum() < 3:
            continue
        ok &= np.abs(al - np.median(al[ok])) < 5 * er
        if ok.sum() < 3:
            continue
        w = 1 / er[ok] ** 2
        rows.append(dict(transit_id=r.transit_id, t=float(tcb_ns_to_jyear(np.mean(tns[ok]) + r.obs_time_bary_corr)),
                         theta=float(np.mean(th[ok])), pf_al=r.parallax_factor_al, eta=float(np.sum(w * al[ok]) / w.sum()),
                         sig=float(w.sum() ** -0.5), n_ccd=int(ok.sum()), ra0=r.ra0, dec0=r.dec0, g_mag=r.g_mag))
    return pd.DataFrame(rows)


def single_star(transits: pd.DataFrame, t_ref=T_REF):
    """Five-parameter fit (offsets, proper motion, parallax) to the along-scan offsets of the transits."""
    d = transits
    s, c, dt = np.sin(np.radians(d.theta)), np.cos(np.radians(d.theta)), d.t - t_ref
    M = np.column_stack([s, c, dt * s, dt * c, d.pf_al]); w = 1 / d.sig.to_numpy(float)
    return np.linalg.lstsq(M * w[:, None], d.eta.to_numpy(float) * w, rcond=None)[0]
