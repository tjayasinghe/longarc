"""Fetch 2MASS, UCAC4 and URAT1 cone catalogues for dec2026 candidates."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from longarc.archives import EXTRA_QUERIES, tap_csv
from longarc.config import Config

INPUT = ROOT / "examples" / "dec2026_candidates.csv"
OUT = ROOT / "work" / "expanded"
SURVEYS = ("tmass", "ucac4", "urat1")

def fetch(row, survey):
    name = row.name
    suffix, url, adql = EXTRA_QUERIES[survey]
    out = OUT / f"{name}_{suffix}"
    if out.exists() and out.stat().st_size:
        return name, survey, "cached", len(pd.read_csv(out))
    d = tap_csv(url, adql % (float(row.ra), float(row.dec), Config().ps1_radius_deg), tries=3)
    tmp = out.with_suffix(".tmp")
    d.to_csv(tmp, index=False)
    tmp.replace(out)
    return name, survey, "downloaded", len(d)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    targets = pd.read_csv(INPUT, dtype={"source_id": str}).set_index("name")
    failed = False
    jobs = [(row, survey) for _, row in targets.iterrows() for survey in SURVEYS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fetch, row, survey) for row, survey in jobs]
        for f in as_completed(futures):
            try:
                print(*f.result(), flush=True)
            except Exception as e:
                failed = True
                print("ERROR", repr(e), flush=True)
    records = []
    for name, row in targets.iterrows():
        rec = {"name": name, "source_id": row.source_id}
        for sv in SURVEYS:
            p = OUT / f"{name}_{sv}.csv"
            if p.exists():
                d = pd.read_csv(p)
                rec[sv + "_rows"] = len(d); rec[sv + "_columns"] = ",".join(d.columns)
            else:
                rec[sv + "_rows"] = -1; rec[sv + "_columns"] = "FAILED"
        records.append(rec)
    (ROOT / "docs" / "tables" / "expanded").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(ROOT / "docs" / "tables" / "expanded" / "early_inventory.csv", index=False)
    return int(failed)

if __name__ == "__main__":
    raise SystemExit(main())
