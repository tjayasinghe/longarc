"""Repeat the joint scans for changed classes, varying the surveys and search resolution."""
import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from tempfile import TemporaryDirectory

import pandas as pd

from expanded_search import BASE, LIST, NEW, OUT, Workdir, load_targets, settings, run_target


def check(job):
    name, target, omit, resolution = job
    wd = Workdir(NEW)
    config = json.loads(wd.path(name, "expanded.json").read_text())
    extras = [sv for sv in config["extra"] if omit not in ("all", sv)]
    cfg = settings(config["images"], extras)
    if resolution in ("dense", "wide"):
        cfg = replace(cfg, n_period=100, n_tau=48, n_cloud=10000)
    if resolution == "wide":
        cfg = replace(cfg, p_max_d=50000.)
    with TemporaryDirectory(dir=NEW) as root:
        dest = Workdir(root)
        for f in NEW.glob(name + "_*"):
            if f.name.startswith(name + "_ground_") or f.name[len(name)+1:] in (
                    "prep.json", "gaia_transits.csv", "rv.csv", "rv.json", "rvcurves.csv.gz"):
                shutil.copyfile(f, dest.root / f.name)
        result = run_target(name, target, dest, cfg)
    if result["errors"]:
        raise RuntimeError(result["errors"])
    s = result.get("rv", result["joint"])
    row = dict(name=name, omitted=omit, p_max_d=cfg.p_max_d, n_period=cfg.n_period, n_tau=cfg.n_tau, n_cloud=cfg.n_cloud,
               velocities="rv" in result, classification=result["class_final"], best_fm=s["best"]["fm"],
               fm_lo=s["fm_lo"], fm_hi=s["fm_hi"], P_d=s["best"]["P_d"], e=s["best"]["e"],
               open=s["open"], dropped=s["dropped"])
    print(name, omit, cfg.n_period, row["classification"], row["best_fm"], flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    jobs = []
    for name, target in load_targets(LIST).items():
        if args.only and name not in args.only:
            continue
        if not args.only:
            old, new = (json.loads(Workdir(d).path(name, "result.json").read_text()) for d in (BASE, NEW))
            if old["class_final"] == new["class_final"]:
                continue
        extra = json.loads(Workdir(NEW).path(name, "expanded.json").read_text())["extra"]
        jobs.extend((name, target, omit, grid) for grid in ("wide", "dense") for omit in ("all", "none"))
        jobs.extend((name, target, omit, "default") for omit in ("all", "none", *extra))
    if jobs:
        with ProcessPoolExecutor(args.jobs) as pool:
            pd.DataFrame(pool.map(check, jobs)).to_csv(OUT / "sensitivity.csv", index=False)
