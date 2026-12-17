"""Pick targets from the Gaia DR4 non-single-star tables.

Two kinds of solution point at orbits longer than the 5.5 years DR4 covers:

* acceleration solutions with a measured change of acceleration (``nss_acceleration_astro``,
  ``solution_type = 'JerkColour'``).  With acceleration g and its rate of change j, a circular face-on
  orbit has period 2 pi g / j and size g^3 / j^2.  These are proxies, not measurements.
* orbital solutions with long periods (``nss_two_body_orbit``), most of them poorly constrained.

The anonymous archive service stops a synchronous query after 60 s and cuts results at 50,000 rows without
saying so, which is why the acceleration extract is taken in slices of acceleration.
"""
from __future__ import annotations

import io
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .archives import http_get

TAP_ASYNC = "https://gea.esac.esa.int/tap-server/tap/async"
G_MIN = 0.63                                  # mas / yr^2
ACC_EDGES = (0.63, 0.68, 0.75, 0.85, 1.0, None)
ACC_QUERY = (
    "SELECT a.source_id, a.ra, a.dec, a.parallax, a.parallax_error, a.pmra, a.pmdec, a.acceleration_ra, a.acceleration_dec, "
    "a.acceleration_ra_error, a.acceleration_dec_error, a.derivative_acceleration_ra, a.derivative_acceleration_dec, "
    "a.derivative_acceleration_ra_error, a.derivative_acceleration_dec_error, a.significance, a.gof, a.blended, a.flags, "
    "a.efficiency, a.visibility_periods_used, g.phot_g_mean_mag, g.bp_rp, g.b, g.ipd_frac_multi_peak, g.ruwe AS ruwe_single "
    "FROM gaiadr4.nss_acceleration_astro AS a JOIN gaiadr4.gaia_source AS g ON a.source_id = g.source_id "
    "WHERE a.solution_type = 'JerkColour' AND SQRT(a.acceleration_ra*a.acceleration_ra + a.acceleration_dec*a.acceleration_dec) >= %s%s")
ORB_QUERY = (
    "SELECT o.source_id, o.solution_type, o.subtype, o.ra, o.dec, o.parallax, o.parallax_error, o.period, o.period_error, "
    "o.eccentricity, o.eccentricity_error, o.semi_major_axis, o.semi_major_axis_error, o.significance, o.flags, o.inclination, "
    "o.gof, g.phot_g_mean_mag, g.bp_rp, g.b, g.ipd_frac_multi_peak, g.ruwe AS ruwe_single "
    "FROM gaiadr4.nss_two_body_orbit AS o JOIN gaiadr4.gaia_source AS g ON o.source_id = g.source_id "
    "WHERE o.period > 1500 AND o.semi_major_axis >= 5")


def acceleration_queries(edges=ACC_EDGES):
    """The acceleration extract as one query per slice of acceleration."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        upper = "" if hi is None else (" AND SQRT(a.acceleration_ra*a.acceleration_ra + a.acceleration_dec*a.acceleration_dec) < %s" % hi)
        out.append(ACC_QUERY % (lo, upper))
    return out


def gaia_tap_async(adql, poll=5, timeout=1800) -> pd.DataFrame:
    """Asynchronous ADQL query: for extracts too slow for the 60-second synchronous service."""
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "PHASE": "RUN", "QUERY": adql}).encode()
    with urllib.request.urlopen(urllib.request.Request(TAP_ASYNC, data=data, headers={"User-Agent": "longarc"}), timeout=120) as r:
        job = r.geturl()                                  # the service redirects to the job's address
    t0 = time.time()
    while True:
        phase = http_get(job + "/phase", timeout=60).decode().strip()
        if phase == "COMPLETED":
            break
        if phase in ("ERROR", "ABORTED"):
            raise RuntimeError("Gaia archive job ended as %s: %s" % (phase, job))
        if time.time() - t0 > timeout:
            raise TimeoutError("Gaia archive job still %s after %d s: %s" % (phase, timeout, job))
        time.sleep(poll)
    return pd.read_csv(io.BytesIO(http_get(job + "/results/result", timeout=600)))


def fetch_catalogue(verbose=print):
    """Both extracts from the archive: (acceleration, orbit) DataFrames.  Several minutes."""
    parts = []
    for q in acceleration_queries():
        d = gaia_tap_async(q); parts.append(d); verbose("acceleration slice: %d rows" % len(d))
        if len(d) >= 50000:
            raise RuntimeError("an acceleration slice hit the 50,000-row cap; use narrower slices")
    orb = gaia_tap_async(ORB_QUERY); verbose("orbit rows: %d" % len(orb))
    return pd.concat(parts, ignore_index=True).drop_duplicates("source_id"), orb


def add_acceleration_proxies(acc: pd.DataFrame) -> pd.DataFrame:
    """Acceleration g, its rate j, their signal-to-noise, and the period, size and mass-function proxies."""
    a = acc.copy()
    a["g"] = np.hypot(a.acceleration_ra, a.acceleration_dec)
    a["j"] = np.hypot(a.derivative_acceleration_ra, a.derivative_acceleration_dec)
    a["sg"] = np.hypot(a.acceleration_ra * a.acceleration_ra_error, a.acceleration_dec * a.acceleration_dec_error) / a.g
    a["sj"] = np.hypot(a.derivative_acceleration_ra * a.derivative_acceleration_ra_error,
                       a.derivative_acceleration_dec * a.derivative_acceleration_dec_error) / a.j
    a["snr_g"], a["snr_j"] = a.g / a.sg, a.j / a.sj
    a["plx_snr"] = a.parallax / a.parallax_error
    a["proxy_period_yr"] = 2 * np.pi * a.g / a.j
    a["proxy_a0_mas"] = a.g ** 3 / a.j ** 2
    a["proxy_fm"] = (a.g / a.parallax) ** 3 * (a.g / a.j) ** 4 / (4 * np.pi ** 2)
    # fm scales as g^7 j^-4 parallax^-3: first-order error on ln(fm), two sigma down
    a["proxy_fm_lower"] = a.proxy_fm * np.exp(-2 * np.sqrt(49 / a.snr_g ** 2 + 16 / a.snr_j ** 2 + 9 / a.plx_snr ** 2))
    return a


def add_orbit_mass_function(orb: pd.DataFrame) -> pd.DataFrame:
    o = orb.copy()
    o["plx_snr"] = o.parallax / o.parallax_error
    o["proxy_period_yr"] = o.period / 365.25
    o["proxy_a0_mas"] = o.semi_major_axis
    o["proxy_fm"] = (o.semi_major_axis / o.parallax) ** 3 / o.proxy_period_yr ** 2
    return o


def select_targets(acc: pd.DataFrame, orb: pd.DataFrame, g_range=(13.5, 19.5), dec_min=-30.0, plx_snr_min=5.0,
                   jerk_snr_min=3.0, acc_fm_lower_min=1.7, acc_a0_min=10.0, acc_period_yr=(8.0, 40.0), orb_fm_min=1.0) -> pd.DataFrame:
    """Black-hole-compatible targets: orbit solutions first, then acceleration solutions by decreasing lower limit.

    Defaults are the cuts of the December 2026 search: G 13.5 to 19.5, Dec above -30 deg, parallax over error
    at least 5; acceleration solutions with jerk signal-to-noise at least 3, proxy period 8 to 40 yr, proxy size
    at least 10 mas and two-sigma lower mass function at least 1.7 Msun; orbit solutions with mass function at
    least 1 Msun.
    """
    a = add_acceleration_proxies(acc)
    base = a.phot_g_mean_mag.between(*g_range) & (a.dec > dec_min) & (a.parallax > 0) & (a.plx_snr >= plx_snr_min)
    a = a[base & (a.snr_j >= jerk_snr_min) & (a.proxy_fm_lower >= acc_fm_lower_min) & (a.proxy_a0_mas >= acc_a0_min)
          & a.proxy_period_yr.between(*acc_period_yr)].sort_values("proxy_fm_lower", ascending=False)
    o = add_orbit_mass_function(orb)
    o = o[o.phot_g_mean_mag.between(*g_range) & (o.dec > dec_min) & (o.parallax > 0) & (o.plx_snr >= plx_snr_min)]
    o = o.sort_values("proxy_fm", ascending=False).drop_duplicates("source_id")
    o = o[o.proxy_fm >= orb_fm_min]
    keep = ["source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp", "parallax", "parallax_error", "b", "ipd_frac_multi_peak",
            "ruwe_single", "proxy_period_yr", "proxy_a0_mas", "proxy_fm"]
    t = pd.concat([o[keep + ["solution_type"]].assign(cls="orb", cat_period_err_yr=o.period_error / 365.25),
                   a[keep + ["proxy_fm_lower", "snr_j"]].assign(cls="acc", solution_type="acceleration", acc_mas_yr2=a.g)],
                  ignore_index=True).drop_duplicates("source_id").reset_index(drop=True)
    t = t.rename(columns={"phot_g_mean_mag": "g", "b": "gal_b", "snr_j": "jerk_snr"})
    t.insert(0, "name", "s" + t.source_id.astype(str)); t.insert(0, "rank", np.arange(1, len(t) + 1))
    return t
