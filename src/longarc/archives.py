"""Downloads for one target: Gaia DR4 epoch astrometry and reference stars, SDSS, Pan-STARRS1 and ZTF.

Hosts contacted (all public, no account needed):
  gea.esac.esa.int          Gaia archive: TAP queries and epoch astrometry
  catalogs.mast.stsci.edu   Pan-STARRS1 DR2 single-epoch detections
  irsa.ipac.caltech.edu     ZTF exposure lists and PSF-fit source catalogues
"""
from __future__ import annotations

import io
import json
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .config import Config
from .workdir import Workdir

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_DATA = "https://gea.esac.esa.int/data-server/data?RETRIEVAL_TYPE=EPOCH_ASTROMETRY&ID=%d&RELEASE=Gaia+DR4&FORMAT=CSV"
PS1_DET = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/detection.csv?ra=%.6f&dec=%.6f&radius=%.4f&psfFlux.gte=%g&pagesize=50000&page=%d"
ZTF_SEARCH = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci?POS=%.6f,%.6f&ct=csv&COLUMNS=field,ccdid,qid,filtercode,obsjd,filefracday,seeing,airmass,maglimit,infobits"
ZTF_PSFCAT = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/%s/%s/%s/ztf_%s_%06d_%s_c%02d_o_q%d_psfcat.fits"
CONE_COLUMNS = ("source_id, ra, dec, ra_error, dec_error, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, "
                "phot_g_mean_mag, bp_rp, ruwe, ipd_frac_multi_peak, tentative_parallax_bias")
SDSS_COLUMNS = "objid, ra, dec, raerr, decerr, mjd, run, camcol, field, type, clean, psfmag_g, psfmag_r, psfmag_i, psfmagerr_r, nobserve, ndetect, flags"
PS1_KEEP = ["objID", "detectID", "filterID", "imageID", "obsTime", "ra", "dec", "raErr", "decErr", "psfFlux", "psfQfPerfect",
            "infoFlag", "infoFlag2", "infoFlag3", "airMass"]
TAP_ROW_CAP = 50000        # anonymous synchronous queries are silently cut at this many rows (and at 60 s)


THROTTLE_CODES = (429, 500, 502, 503, 504)   # "slow down" answers: wait longer each time before asking again
_irsa_slots = threading.BoundedSemaphore(6)   # open connections to IRSA's file server, over all threads of this process


def set_irsa_connections(n):
    """Cap on simultaneous downloads from IRSA's file server in this process (default 6).

    IRSA answers 503 to a client that opens too many connections; those exposures are then lost for the
    target unless they are fetched again (``topup_ztf``).  Keep the cap times the number of processes low.
    """
    global _irsa_slots
    _irsa_slots = threading.BoundedSemaphore(max(1, int(n)))


def http_get(url, timeout=90, tries=3, data=None, pause=3, busy_pause=None, slots=None):
    """GET (or POST when ``data`` is given) with retries.

    A missing file (404) is not asked for again.  When the answer is "busy" (429, 5xx) the wait doubles on
    each try: from ``busy_pause`` seconds up to 30 s when that is given, else from twice ``pause`` up to two
    minutes; a ``Retry-After`` header is honoured.  ``slots`` is a semaphore held only while a request is
    open, never while waiting.
    """
    last = None
    for k in range(tries):
        try:
            if slots is not None:
                slots.acquire()
            try:
                req = urllib.request.Request(url, data=data, headers={"User-Agent": "longarc"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return r.read()
            finally:
                if slots is not None:
                    slots.release()
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 404:
                break
            wait = pause
            if e.code in THROTTLE_CODES:
                ra = e.headers.get("Retry-After") if e.headers else None
                if ra and ra.isdigit():
                    wait = float(ra)
                elif busy_pause is not None:
                    wait = min(30.0, busy_pause * 2.0 ** k)
                else:
                    wait = min(120.0, pause * 2.0 ** (k + 1))
                wait *= 0.7 + 0.6 * random.random()
            if k < tries - 1:
                time.sleep(wait)
        except Exception as e:  # network errors of any other kind: wait and try again
            last = e
            if k < tries - 1:
                time.sleep(pause)
    raise last


def gaia_tap(adql, timeout=75, tries=2) -> pd.DataFrame:
    """Synchronous ADQL query against the Gaia archive, as a DataFrame."""
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}).encode()
    return pd.read_csv(io.BytesIO(http_get(GAIA_TAP, timeout=timeout, tries=tries, data=data)))


def gaia_by_ids(columns, table, ids, chunk=90) -> pd.DataFrame:
    ids = [str(i) for i in ids]
    parts = [gaia_tap("SELECT %s FROM %s WHERE source_id IN (%s)" % (columns, table, ",".join(ids[i:i + chunk])), tries=3)
             for i in range(0, len(ids), chunk)]
    return pd.concat(parts, ignore_index=True)


def get_epoch(source_id, out, tries=4):
    """Gaia DR4 epoch astrometry of one source, saved as CSV (skipped when the file is already there).

    Under load the archive sometimes answers with an empty body and no error; that is retried, and an
    empty file is never left behind.
    """
    if out.exists() and out.stat().st_size > 1000:
        return
    for k in range(tries):
        b = http_get(GAIA_DATA % int(source_id), timeout=180, tries=2, pause=8)
        if len(b) > 1000:
            out.write_bytes(b)
            return
        time.sleep(10 * (k + 1))
    raise IOError("the Gaia archive returned no epoch astrometry for %d" % int(source_id))


def _err(e):
    return "%s %s" % (type(e).__name__, str(e)[:200])


def download_target(name, target, wd: Workdir, cfg: Config = Config()) -> dict:
    """Fetch everything one target needs.  Safe to call again: a finished target returns at once.

    Writes ``<name>_dl.json`` when the Gaia part succeeded; otherwise ``<name>_dl_failed.json`` with an
    attempt count.  Survey failures are recorded but do not stop the target.
    """
    done = wd.path(name, "dl.json")
    if done.exists():
        return json.loads(done.read_text())
    ra, dec, sid = float(target["ra"]), float(target["dec"]), int(target["source_id"])
    info = dict(name=name); t0 = time.time(); r_ps1 = cfg.ps1_radius_deg; core = True
    try:
        get_epoch(sid, wd.path(name, "epoch.csv"))
    except Exception as e:
        info["epoch_error"] = _err(e); core = False
    try:
        q = "SELECT " + CONE_COLUMNS + " FROM gaiadr4.gaia_source WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', %.6f, %.6f, %.4f))%s"
        R = cfg.cone_radius_deg                           # in crowded fields the cone is cut so the row cap is not hit
        for rc, cut in ((R, ""), (R, " AND phot_g_mean_mag < 20.0"), (0.65 * R, " AND phot_g_mean_mag < 20.0"), (0.44 * R, " AND phot_g_mean_mag < 19.6")):
            d = gaia_tap(q % (ra, dec, rc, cut), tries=3)
            if len(d) < TAP_ROW_CAP - 1000 and (d.source_id == sid).any():
                break
        if not (d.source_id == sid).any():
            raise ValueError("target not in its own cone")
        info.update(cone_radius=round(rc, 4), cone_cut=cut.replace(" AND ", ""), gaia_cone=len(d))
        d.to_csv(wd.path(name, "gaia_cone.csv"), index=False)
        n20 = int((d.phot_g_mean_mag < 20.2).sum()) * (R / rc) ** 2
        r_ps1 = float(np.clip(R * np.sqrt(cfg.ps1_target_rows / (60.0 * max(n20, 1))), cfg.ps1_min_radius_deg, cfg.ps1_radius_deg))
    except Exception as e:
        info["cone_error"] = _err(e); core = False
    try:
        s = gaia_tap("SELECT " + SDSS_COLUMNS + " FROM external.sdssdr13_photoprimary WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
                     "CIRCLE('ICRS', %.6f, %.6f, %.4f))" % (ra, dec, cfg.sdss_radius_deg), tries=2)
        s.to_csv(wd.path(name, "sdss_cone.csv"), index=False); info["sdss_cone"] = len(s)
    except Exception as e:
        info["sdss_error"] = _err(e)
    info["t_gaia"] = round(time.time() - t0, 1); t0 = time.time(); info["ps1_radius"] = round(r_ps1, 4)
    try:
        parts, page = [], 1
        while True:
            p = pd.read_csv(io.BytesIO(http_get(PS1_DET % (ra, dec, r_ps1, cfg.ps1_min_flux_jy, page), timeout=300, tries=3)))
            parts.append(p[[c for c in PS1_KEEP if c in p.columns]])
            if len(p) < 50000 or page >= cfg.ps1_max_pages:
                break
            page += 1
        p = pd.concat(parts, ignore_index=True); p.to_csv(wd.path(name, "ps1_det.csv"), index=False)
        info.update(ps1_rows=len(p), ps1_pages=page)
    except Exception as e:
        info["ps1_error"] = _err(e)
    info["t_ps1"] = round(time.time() - t0, 1); t0 = time.time()
    if "ztf" in cfg.surveys:
        try:
            info.update(_download_ztf(name, ra, dec, wd, cfg))
        except Exception as e:
            info["ztf_error"] = _err(e)
    else:
        info["ztf_skipped"] = True                        # ``topup_ztf`` adds the exposures later
    info["t_ztf"] = round(time.time() - t0, 1)
    if core:
        done.write_text(json.dumps(info))
    else:
        ff = wd.path(name, "dl_failed.json")
        info["attempts"] = (json.loads(ff.read_text()).get("attempts", 0) if ff.exists() else 0) + 1
        ff.write_text(json.dumps(info))
    return info


def _ztf_selection(name, ra, dec, wd, cfg):
    """The exposure list of the field that covers the target best, and the exposures picked from it."""
    meta = wd.path(name, "ztf_sci_meta.csv")
    if not (meta.exists() and meta.stat().st_size > 200):
        meta.write_bytes(http_get(ZTF_SEARCH % (ra, dec), timeout=240, tries=3))
    m = pd.read_csv(meta); m.columns = [c.strip() for c in m.columns]
    if not len(m):
        return m, m
    m["filtercode"] = m.filtercode.astype(str).str.strip()
    main = m.field.value_counts().idxmax()               # one field only, so the frame geometry stays the same
    s = m[(m.field == main) & (m.infobits == 0) & (m.seeing < cfg.ztf_max_seeing)].copy()
    s["bin"] = ((s.obsjd - s.obsjd.min()) // 30).astype(int)
    s = s.sort_values(["bin", "seeing"]); s["rank"] = s.groupby("bin").cumcount()
    return m, s.sort_values(["rank", "bin"]).head(cfg.ztf_per_target).sort_values("obsjd")


def _fetch_ztf(rows, ra, dec, cfg):
    """Read the PSF-fit catalogues of the given exposures; keep the sources near the target.

    Returns the tables, the bytes read, and how many files were missing (404) or refused after all tries.
    """
    from astropy.io import fits

    def fetch(r):
        f = "%014d" % int(r.filefracday)
        url = ZTF_PSFCAT % (f[:4], f[4:8], f[8:], f, int(r.field), r.filtercode, int(r.ccdid), int(r.qid))
        try:
            b = http_get(url, timeout=90, tries=cfg.ztf_tries, pause=4, busy_pause=1.0, slots=_irsa_slots)
        except urllib.error.HTTPError as e:
            return None, 0, ("missing" if e.code == 404 else "refused")
        except Exception:
            return None, 0, "refused"
        try:
            with fits.open(io.BytesIO(b)) as h:
                t = h[1].data; a = np.array(t["ra"], dtype=float); d = np.array(t["dec"], dtype=float)
                k = np.hypot((a - ra) * np.cos(np.radians(dec)), d - dec) < cfg.ztf_cone_deg
                out = pd.DataFrame(dict(ra=a[k], dec=d[k], snr=np.array(t["snr"][k], dtype=float),
                                        sharp=np.array(t["sharp"][k], dtype=float), flags=np.array(t["flags"][k], dtype=np.int64)))
            for c in ("filefracday", "filtercode", "obsjd", "airmass", "seeing"):
                out[c] = getattr(r, c)
            return out, len(b), "read"
        except Exception:
            return None, 0, "unreadable"

    parts, nb, count = [], 0, dict(read=0, missing=0, refused=0, unreadable=0)
    with ThreadPoolExecutor(max_workers=cfg.ztf_threads) as ex:
        for d, n, what in ex.map(fetch, list(rows.itertuples())):
            count[what] += 1
            if d is not None:
                parts.append(d); nb += n
    return parts, nb, count


def _download_ztf(name, ra, dec, wd, cfg):
    m, sel = _ztf_selection(name, ra, dec, wd, cfg)
    info = dict(ztf_listed=len(m))
    if not len(m):
        return info
    parts, nb, count = _fetch_ztf(sel, ra, dec, cfg)
    info.update(ztf_selected=len(sel), ztf_read=len(parts), ztf_mb=round(nb / 1e6, 1), ztf_missing=count["missing"],
                ztf_refused=count["refused"] + count["unreadable"])
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(wd.path(name, "ztf_psf.csv.gz"), index=False, compression="gzip")
    return info


def topup_ztf(name, target, wd: Workdir, cfg: Config = Config(), min_gap=0.03) -> dict:
    """Fetch again the ZTF exposures that an earlier download asked for and did not get.

    A server that is refusing requests costs a target a random part of its exposures.  This reads the
    same selection again, fetches only the exposures that are absent from ``<name>_ztf_psf.csv.gz``, and
    rewrites that file and ``<name>_dl.json``.  Nothing is done when less than ``min_gap`` of the selection
    is absent.  Returns ``dict(added=..., before=..., selected=...)``; ``added > 0`` means the target
    should be prepared and scanned again.
    """
    done = wd.path(name, "dl.json")
    if not done.exists():
        return dict(added=0, before=0, selected=0, note="not downloaded yet")
    info = json.loads(done.read_text()); ra, dec = float(target["ra"]), float(target["dec"])
    m, sel = _ztf_selection(name, ra, dec, wd, cfg)
    out = wd.path(name, "ztf_psf.csv.gz")
    have = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["filefracday"])
    got = set(have.filefracday.astype("int64")) if len(have) else set()
    todo = sel[~sel.filefracday.astype("int64").isin(got)] if len(sel) else sel
    res = dict(added=0, before=len(got), selected=len(sel))
    if not len(sel) or len(todo) < max(1, min_gap * len(sel)):
        return res
    parts, nb, count = _fetch_ztf(todo, ra, dec, cfg)
    res.update(added=len(parts), missing=count["missing"], refused=count["refused"] + count["unreadable"])
    if parts:
        new = pd.concat(([have] if len(have) else []) + parts, ignore_index=True).sort_values("obsjd", kind="stable")
        new.to_csv(out, index=False, compression="gzip")
        info.update(ztf_selected=len(sel), ztf_read=int(new.filefracday.nunique()), ztf_mb=round(info.get("ztf_mb", 0) + nb / 1e6, 1),
                    ztf_missing=count["missing"], ztf_refused=count["refused"] + count["unreadable"], ztf_topup=len(parts))
        done.write_text(json.dumps(info))
    return res


# -- optional extra data sets ------------------------------------------------------------------------------
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
DATALAB_TAP = "https://datalab.noirlab.edu/tap/sync"
_CONE = "1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', %.6f, %.6f, %.4f))"
EXTRA_QUERIES = {   # name: (file suffix, service, ADQL with the cone left open)
    "ptf": ("ptf_src.csv.gz", IRSA_TAP, "SELECT ra, dec, obsmjd, pid, ccdid, fid, flags, mag_auto, fwhm_image FROM ptf_sources "
            "WHERE CONTAINS(POINT('J2000', ra, dec), CIRCLE('J2000', %.6f, %.6f, %.4f)) = 1"),
    "tmass": ("tmass.csv", GAIA_TAP, "SELECT tmass_oid, ra, dec, err_maj, err_min, j_m, ph_qual, j_date FROM gaiadr1.tmass_original_valid WHERE " + _CONE),
    "urat1": ("urat1.csv", GAIA_TAP, "SELECT urat1_oid, ra, dec, ra_error, dec_error, epoch, f_mag FROM gaiadr1.urat1_original_valid WHERE " + _CONE),
    "ucac4": ("ucac4.csv", GAIA_TAP, "SELECT ucac4_oid, ra, dec, ra_error_mean_epoch, dec_error_mean_epoch, pmra, pmde, mean_epoch_ra, mean_epoch_dec, magm, "
              "n_epochs FROM gaiadr1.ucac4_original_valid WHERE " + _CONE),
    "nsc": ("nsc_meas.csv.gz", DATALAB_TAP, None),        # refused a cone in December 2026: ``nsc_cone`` asks for a box
}
NSC_COLUMNS = "measid, exposure, ccdnum, filter, mjd, ra, dec, raerr, decerr, mag_auto, fwhm, flags"
NSC_ROWS = 100000          # measurements taken from one field at most; where it holds more, the cone shrinks


def tap_csv(url, adql, timeout=240, tries=2, maxrec=None) -> pd.DataFrame:
    """Synchronous TAP query returning CSV; raises when the service answers with an error document instead.

    Astro Data Lab also tells in such a document, and not by an HTTP error, that too many are using it.  The query is
    then sent again after 5, 10 and 20 s.  ``maxrec`` asks for up to so many rows where a service returns fewer by default.
    """
    data = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    data = urllib.parse.urlencode(dict(data, MAXREC=maxrec) if maxrec else data).encode()
    for wait in (5.0, 10.0, 20.0, None):
        b = http_get(url, timeout=timeout, tries=tries, data=data)
        if b.lstrip()[:5] not in (b"<?xml", b"<VOTA", b"<html", b"<!DOC"):
            return pd.read_csv(io.BytesIO(b))
        if b"too many clients" not in b:
            why = re.search(rb'value="ERROR"\s*>(.*?)</INFO', b, re.S); text = (why.group(1) if why else b).decode(errors="replace")
            raise IOError("the service refused the query: " + " ".join(re.sub(r"<!\[CDATA\[|\]\]>|<[^>]*>", " ", text).split())[:300])
        if wait:
            time.sleep(wait)
    raise IOError("the service is busy (too many clients)")


def nsc_cone(ra, dec, radius_deg):
    """Measurements of the NOIRLab Source Catalog DR2 within ``radius_deg`` of a position: ``(table, radius used)``.

    The service takes a box in right ascension and declination; the circle is cut out of it here.  Where the box holds more
    than ``NSC_ROWS`` measurements a smaller radius is tried, down to about a fifth.
    """
    a, d = np.radians(ra), np.radians(dec)
    for r in np.radians(radius_deg) * np.array([1.0, 0.7, 0.5, 0.33, 0.22]):
        box = "dec BETWEEN %.7f AND %.7f" % (np.degrees(d - r), np.degrees(d + r))
        if abs(d) + r < np.pi / 2:                        # else a pole is inside, and with it every right ascension
            w = np.arcsin(np.sin(r) / np.cos(d)); lo, hi = np.degrees(a - w) % 360.0, np.degrees(a + w) % 360.0
            box += (" AND ra BETWEEN %.7f AND %.7f" if lo < hi else " AND (ra >= %.7f OR ra <= %.7f)") % (lo, hi)      # the second across 0 h
        t = tap_csv(DATALAB_TAP, "SELECT TOP %d %s FROM nsc_dr2.meas WHERE %s" % (NSC_ROWS + 1, NSC_COLUMNS, box), maxrec=NSC_ROWS + 1)
        if len(t) <= NSC_ROWS:
            x, y = np.radians(t.ra.to_numpy(float)) - a, np.radians(t.dec.to_numpy(float))
            t = t[np.sin((y - d) / 2) ** 2 + np.cos(d) * np.cos(y) * np.sin(x / 2) ** 2 <= np.sin(r / 2) ** 2]
            return t.reset_index(drop=True), float(np.degrees(r))
    raise IOError("more than %d measurements within %.1f arcmin" % (NSC_ROWS, 60 * np.degrees(r)))


def missing_extras(name, wd: Workdir, cfg: Config = Config()) -> list:
    """The optional surveys asked for that are not downloaded.  Where a survey has no data for a star, its file exists and is empty."""
    return [k for k in cfg.extra_surveys if k in EXTRA_QUERIES and not wd.has(name, EXTRA_QUERIES[k][0])]


def download_extras(name, target, wd: Workdir, cfg: Config = Config(), which=None) -> dict:
    """Catalogue cones for the optional surveys in ``which`` (default: ``cfg.extra_surveys``).

    ptf    PTF and iPTF epoch source catalogue, 2009 to 2015 where public (IRSA)
    tmass  2MASS point sources, 1997 to 2001; urat1  URAT1 mean positions, 2012 to 2015;
    ucac4  UCAC4 mean positions, about 1998 to 2004 (all three from the copies in the Gaia archive)
    nsc    NOIRLab Source Catalog DR2 single-exposure measurements from DECam, Mosaic-3 and 90Prime (Astro Data Lab)

    A failure is recorded in ``<name>_dlx.json`` and does not stop the others; the next call asks again for what is missing.
    """
    ra, dec = float(target["ra"]), float(target["dec"])
    f = wd.path(name, "dlx.json"); info = json.loads(f.read_text()) if f.exists() else dict(name=name)
    for k in (which or cfg.extra_surveys):
        suffix, url, adql = EXTRA_QUERIES[k]; out = wd.path(name, suffix)
        if out.exists():
            continue
        t0 = time.time(); info.pop(k + "_error", None)
        try:
            if k == "nsc":
                d, r = nsc_cone(ra, dec, cfg.ps1_radius_deg); info["nsc_radius"] = round(r, 4)
            else:
                d = tap_csv(url, adql % (ra, dec, cfg.ps1_radius_deg))
            d.to_csv(out, index=False); info[k + "_rows"] = len(d)
        except Exception as e:
            info[k + "_error"] = _err(e)
        info["t_" + k] = round(time.time() - t0, 1)
    f.write_text(json.dumps(info))
    return info
