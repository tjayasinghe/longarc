"""Fetch NSC DR2 single-exposure measurements for the December 2026 candidates."""
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from math import asin, cos, degrees, radians, sin
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "examples" / "dec2026_candidates.csv"
OUT = ROOT / "work" / "expanded"
INVENTORY = ROOT / "docs" / "tables" / "expanded" / "nsc_inventory.csv"
TAP = "https://datalab.noirlab.edu/tap/sync"
COLUMNS = "measid exposure ccdnum filter mjd ra dec raerr decerr mag_auto fwhm flags".split()
RADII_ARCMIN = (4, 3, 2, 1.5, 1)
LIMIT = 100_001


def query(ra, dec, radius_arcmin):
    radius = radius_arcmin / 60
    half_width = degrees(asin(sin(radians(radius)) / cos(radians(dec))))
    ra_low, ra_high = ra - half_width, ra + half_width
    if ra_low < 0 or ra_high >= 360:
        ra_clause = f"(ra >= {ra_low % 360:.9f} OR ra <= {ra_high % 360:.9f})"
    else:
        ra_clause = f"ra BETWEEN {ra_low:.9f} AND {ra_high:.9f}"
    adql = (
        f"SELECT TOP {LIMIT} {', '.join(COLUMNS)} FROM nsc_dr2.meas "
        f"WHERE dec BETWEEN {dec - radius:.9f} AND {dec + radius:.9f} AND {ra_clause}"
    )
    params = dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", MAXREC=LIMIT, QUERY=adql)
    for attempt in range(3):
        try:
            response = requests.get(TAP, params=params, timeout=100)
            response.raise_for_status()
            payload = response.content.decode("utf-8-sig")
            if payload.splitlines()[0].strip().split(",") != COLUMNS:
                raise ValueError(f"Unexpected TAP response: {' '.join(payload[:600].split())}")
            return pd.read_csv(StringIO(payload))
        except (requests.RequestException, ValueError, IndexError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def fetch(row, radii=RADII_ARCMIN):
    path = OUT / f"{row.name}_nsc_meas.csv.gz"
    record = dict(name=row.name, source_id=row.source_id, ra=row.ra, dec=row.dec)
    try:
        for radius in radii:
            data = query(row.ra, row.dec, radius)
            if len(data) < LIMIT:
                break
        else:
            raise ValueError(f"Exceeded {LIMIT - 1:,} rows at {radii[-1]} arcmin")

        # The TAP query returns a bounding rectangle. Apply the circular cut locally.
        dra = np.radians(data.ra - row.ra)
        ddec = np.radians(data.dec - row.dec)
        hav = (
            np.sin(ddec / 2) ** 2
            + cos(radians(row.dec)) * np.cos(np.radians(data.dec)) * np.sin(dra / 2) ** 2
        )
        data = data[hav <= sin(radians(radius / 60) / 2) ** 2]
        temporary = path.with_suffix(".tmp")
        data.to_csv(temporary, index=False, compression="gzip")
        temporary.replace(path)
        epochs = data[["exposure", "ccdnum"]].drop_duplicates()
        record.update(
            status="ok" if len(data) else "empty", radius_arcmin=radius, rows=len(data),
            exposures=data.exposure.nunique(), exposure_ccds=len(epochs),
            mjd_min=data.mjd.min(), mjd_max=data.mjd.max(), error="",
        )
    except (requests.RequestException, ValueError, OSError, IndexError) as exc:
        record.update(status="error", radius_arcmin=radius, error=str(exc))
    print(row.name, record["status"], record.get("rows", record["error"]), flush=True)
    return record


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    INVENTORY.parent.mkdir(parents=True, exist_ok=True)
    targets = pd.read_csv(INPUT, dtype={"source_id": str}).itertuples(index=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        inventory = pd.DataFrame(pool.map(fetch, targets))
    inventory.to_csv(INVENTORY, index=False)
    return int(inventory.status.eq("error").any())


if __name__ == "__main__":
    raise SystemExit(main())
