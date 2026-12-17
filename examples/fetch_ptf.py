"""Fetch PTF source measurements for the shortlist, most ambiguous stars first."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from longarc.archives import EXTRA_QUERIES, tap_csv
from longarc import load_targets

ROOT = Path("work/expanded")
OUT = Path("docs/tables/expanded")


def fetch(item):
    name, target = item
    suffix, url, query = EXTRA_QUERIES["ptf"]
    dest = ROOT / f"{name}_{suffix}"
    info = dict(name=name)
    try:
        if dest.exists():
            data = pd.read_csv(dest)
        else:
            data = tap_csv(url, query % (target["ra"], target["dec"], .075), timeout=140, tries=2)
            data.columns = data.columns.str.strip().str.lower()
            if not {"pid", "obsmjd", "ra", "dec", "fid", "flags"} <= set(data):
                raise ValueError(str(data.head(1))[:160])
            tmp = dest.with_suffix(".tmp")
            data.to_csv(tmp, index=False, compression="gzip")
            tmp.replace(dest)
        info.update(status="ok" if len(data) else "empty", rows=len(data), images=data.pid.nunique(),
                    first=data.obsmjd.min(), last=data.obsmjd.max())
    except Exception as error:
        info.update(status="error", detail=str(error)[:200])
    print(info, flush=True)
    return info


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    targets = load_targets("examples/dec2026_candidates.csv")
    shortlist = pd.read_csv("docs/tables/results.csv")
    order = shortlist.sort_values(["class_final", "g"], key=lambda c: c.map(
        {"possible": 0, "unresolved": 1, "candidate": 2, "ordinary": 3}) if c.name == "class_final" else c)
    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(fetch, [(name, targets[name]) for name in order.name]))
    pd.DataFrame(records).to_csv(OUT / "ptf_inventory.csv", index=False)
    raise SystemExit(int(any(r["status"] == "error" for r in records)))
