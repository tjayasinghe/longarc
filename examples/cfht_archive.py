"""Discover, rank and optionally measure one public CFHT MegaPrime r-band night."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from longarc import Config, Workdir, frames, imaging, load_targets
from longarc.archive_plan import _archive_one
from longarc.archives import http_get, tap_csv
from longarc.gaia_epoch import mjd_to_jyear

CADC = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca"


def discover(ra, dec, sigma):
    """Find calibrated r images. Each UTC night is a single candidate, regardless of exposure count."""
    query = f"""SELECT TOP 2000 a.uri AS uri, p.time_bounds_lower AS start_mjd,
        p.time_bounds_upper AS end_mjd, p.energy_bandpassName AS band
        FROM caom2.Observation AS o JOIN caom2.Plane AS p ON o.obsID=p.obsID
        JOIN caom2.Artifact AS a ON a.planeID=p.planeID
        WHERE a.productType='science' AND o.collection='CFHT' AND o.instrument_name='MegaPrime'
        AND INTERSECTS(p.position_bounds, CIRCLE('ICRS',{float(ra):.7f},{float(dec):.7f},0.001))=1
        AND p.calibrationLevel=2 AND p.dataProductType='image'"""
    data = tap_csv(CADC + "/argus/sync", query, timeout=90)
    data.columns = data.columns.str.lower()
    if len(data) >= 2000:
        raise ValueError("TAP result may be truncated")
    data = data[data.band.str.startswith("r.", na=False)].drop_duplicates("uri").sort_values("start_mjd")
    if data.empty:
        raise ValueError("no calibrated MegaPrime r-band images in this cone")
    mid = (data.start_mjd + data.end_mjd) / 2
    rows = []
    for night, group in data.groupby(np.floor(mid).astype(int)):
        rows.append(dict(id=f"cfht-{night}", t=mjd_to_jyear(mid.loc[group.index].mean()),
                         sig=sigma, cost=len(group), uris="|".join(group.uri)))
    return pd.DataFrame(rows)


def cutout(folder, uri, ra, dec):
    """Small sky cutout only. Verify a complete FITS stream before caching."""
    match = re.fullmatch(r"cadc:CFHT/([0-9]+p)\.fits\.fz", uri)
    if not match:
        raise ValueError(f"unsupported CFHT artifact {uri}")
    filename = folder / f"{match[1]}_230.fits"
    if not filename.exists():
        url = f"{CADC}/caom2ops/sync?id={uri}&CIRCLE={ra:.5f}+{dec:.6f}+0.064"
        b = http_get(url, timeout=120, tries=2)
        if not b.startswith(b"SIMPLE") or len(b) % 2880:
            raise ValueError("invalid or incomplete FITS cutout")
        filename.write_bytes(b)
    return filename


def plate(design, reference, calibrators):
    """Robust two-coordinate fit. No target or check star participates in clipping."""
    use = calibrators.copy()
    for _ in range(5):
        if use.sum() < 3 * design.shape[1]:
            raise ValueError("too few usable frame references")
        coef, _, rank, _ = np.linalg.lstsq(design[use], reference[use], rcond=None)
        if rank != design.shape[1]:
            raise ValueError("singular frame solution")
        predicted = design @ coef
        residual = predicted - reference
        scatter = frames.rob(residual[use])
        use &= (np.abs(residual) <= max(3 * scatter, .1)).all(axis=1)
    return predicted, residual, use


def calibrate(meas, refs, target, mjd):
    """Fit the distortion in detector coordinates, validate against held-out stars."""
    ref = refs.copy()
    ref["east"], ref["north"] = frames.predict(ref, mjd_to_jyear(mjd), target["ra"], target["dec"])
    good = meas[(meas.flag == 0) & (meas.snr >= 20)]
    table = good.merge(ref[["source_id", "east", "north"]], on="source_id", how="left")
    usable_target = np.flatnonzero(table.role == "target")
    if len(usable_target) != 1:
        target_rows = meas.loc[meas.role == "target"]
        if target_rows.empty:
            raise ValueError("target centroid unavailable")
        flags = target_rows.flag.astype(int).tolist()
        snr = target_rows.snr.round(2).tolist()
        saturated = any(flag & imaging.FLAG_SAT for flag in flags)
        raise ValueError(f"expected one usable target centroid (flag={flags}, "
                         f"S/N={snr}, saturated={saturated})")
    star = usable_target[0]
    xy = table[["x", "y"]].to_numpy()
    u, v = ((xy - xy[star]) / 1000).T
    design = np.column_stack([np.ones(len(u)), u, v, u*u, u*v, v*v])
    reference = table[["east", "north"]].to_numpy()
    train = (table.role == "ref").to_numpy()
    check = (table.role == "control").to_numpy()
    if check.sum() < 8:
        raise ValueError("too few independent check stars")
    qa = dict(n_control=int(check.sum()))
    for k, method in ((3, "affine"), (6, "quadratic")):
        pos, residual, used = plate(design[:, :k], reference, train)
        qa[method] = float(np.median(np.linalg.norm(residual[check], axis=1)) / np.sqrt(2*np.log(2)))
    if qa["quadratic"] >= qa["affine"]:
        raise ValueError("quadratic distortion correction did not improve held-out stars")
    return dict(**qa, n_ref=int(used.sum()), x=pos[star, 0], y=pos[star, 1],
                centroid=float(table.sig_mas.iloc[star]), mjd=mjd)


def measure(filename, target, cone, stars, refs):
    with fits.open(filename, memmap=False) as hdus:
        for h in hdus[1:]:
            if h.data is None or h.data.ndim != 2:
                continue
            w = imaging._wcs(h.header)
            x, y = w.all_world2pix(target["ra"], target["dec"], 0)
            ny, nx = h.data.shape
            if not (30 < x < nx-30 and 30 < y < ny-30):
                continue
            head = h.header
            if head["AIRMASS"] > 1.15 or not head["FILTER"].startswith("r."):
                raise ValueError(f"requires airmass <= 1.15 and r filter "
                                 f"(airmass={head['AIRMASS']}, filter={head['FILTER']})")
            mjd = head["MJD-OBS"] + head["EXPTIME"] / 172800
            bad = ~np.isfinite(h.data) | (h.data <= 0)
            m, info = imaging.measure_image(h.data, bad, w, mjd, cone, stars, "cfht",
                                            sat=h.data >= .98 * head["SATURATE"], fwhm_guess=.8)
            if m.empty:
                raise ValueError(info)
            return dict(file=filename.name, airmass=head["AIRMASS"], fwhm=info["fwhm_arcsec"],
                        **calibrate(m, refs, target, mjd))
    raise ValueError(f"{filename}: target not on a usable detector")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("targets")
    ap.add_argument("name")
    ap.add_argument("--workdir", default="work")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sigma", type=float, default=5., help="planning error per night in mas")
    ap.add_argument("--measure-top", action="store_true")
    args = ap.parse_args()
    name = args.name
    wd, target = Workdir(args.workdir), load_targets(args.targets)[name]
    folder = Path(args.outdir)
    folder.mkdir(parents=True, exist_ok=True)
    epochs = discover(target["ra"], target["dec"], args.sigma)
    ranked, _ = _archive_one(name, target, wd, Config(), epochs, pd.DataFrame())
    ranked.to_csv(folder / "ranking.csv", index=False)
    print(ranked.to_string(index=False))
    if not args.measure_top:
        return
    cone = pd.read_csv(wd.path(name, "gaia_cone.csv"))
    stars, refs, _ = imaging.stars_to_measure(cone, target)
    top = ranked.iloc[0]
    images = wd.root / f"{name}_cfht"
    images.mkdir(exist_ok=True)
    results = []
    for uri in top.uris.split("|"):
        filename = cutout(images, uri, target["ra"], target["dec"])
        results.append(measure(filename, target, cone, stars, refs))
    qa = pd.DataFrame(results)
    qa.to_csv(folder / "frames.csv", index=False)
    print(qa.to_string(index=False))
    # Retain the single-exposure error, the inter-frame scatter if larger,
    # and an independent 3.5 mas allowance for the survey calibration.
    scatter = max(qa.quadratic.median(), qa.centroid.median(),
                  qa[["x", "y"]].std(ddof=0).max())
    epochs.loc[epochs.id == top.id, "sig"] = np.hypot(scatter, 3.5)
    epochs.insert(0, "name", name)
    epochs.to_csv(folder / "epochs.csv", index=False)
    pd.DataFrame([dict(name=name, id=top.id, x=qa.x.mean(), y=qa.y.mean())]).to_csv(
        folder / "positions.csv", index=False)


if __name__ == "__main__":
    main()
