"""Repeat the December search with real supplemental astrometry in a separate work directory."""
from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from longarc import Config, OrbitModel, Workdir, load_targets
from longarc.adaptive import rank_epochs
from longarc.archive_plan import append_positions
from longarc.pipeline import SETTINGS_0_2_0, SURVEYS, load_data, prepare, run_target, summarize, vet_target

BASE = Path("work")
NEW = BASE / "expanded"
OUT = Path("docs/tables/expanded")
LIST = "examples/dec2026_candidates.csv"
CATALOGUES = ("ptf", "nsc", "ucac4", "tmass", "urat1")


def settings(images=(), extra=()):
    cfg = Config(**SETTINGS_0_2_0)                        # those of the December runs, whose positions and weights are kept
    return replace(cfg, image_surveys=tuple(images), extra_surveys=tuple(extra),
                   offset_default=cfg.offset_default + (("ptf", 3.5), ("nsc", 3.5)),
                   season_floor_default=cfg.season_floor_default + (("nsc", 2.),))


def verify_scan(name, target, wd, cfg, result):
    """Check reduced positions, clipping, weights, and allowed solutions against the saved scan."""
    fit, prep = result["joint"], result["prep"]
    g, q = load_data(name, target, wd, cfg, use=("gaia", *result["surveys"]),
                     scale=prep["scale"], floor=prep["floor"], offset=prep["offset"],
                     drop=fit["dropped_keys"], inflate=fit["inflation"])
    model = OrbitModel(g, q)
    b = fit["best"]
    allowed = pd.read_csv(wd.path(name, "allowed.csv"))
    if model.n != fit["n_values"] or result["source_id"] != target["source_id"]:
        raise ValueError(f"{name}: scan identity or count mismatch")
    np.testing.assert_allclose([model.chi2(b["P_d"] / 365.25, b["e"], b["tau"]), allowed.chi2.min()],
                               b["chi2"], rtol=0, atol=1e-4)
    return model, allowed, g.ra0.iloc[0], g.dec0.iloc[0]


def stage(name, target):
    """Tie only new surveys. Keep all original positions, weights, and velocity inputs."""
    old, wd = Workdir(BASE), Workdir(NEW)
    result = json.loads(old.path(name, "result.json").read_text())
    if int(result["source_id"]) != int(target["source_id"]):
        raise ValueError(f"source mismatch: {name}")
    prior = result["prep"]
    images = tuple(k for k, v in result["joint"]["positions"].items() if v == "images")
    model, allowed, ra0, dec0 = verify_scan(name, target, old, settings(images), result)
    missing = [sv for sv in CATALOGUES if not wd.has(name, SURVEYS[sv][1])]
    if missing:
        raise FileNotFoundError(f"{name}: fetch the missing surveys first: {missing}")
    for suffix in ("epoch.csv", "gaia_cone.csv", "rv.csv", "rv.json", "rvcurves.csv.gz"):
        if old.has(name, suffix):
            shutil.copyfile(old.path(name, suffix), wd.path(name, suffix))
    for f in BASE.glob(name + "_ground_*.csv"):
        shutil.copyfile(f, NEW / f.name)
    special = replace(settings(), surveys=CATALOGUES)
    more = prepare(name, target, wd, special, force=True)
    for key in ("epochs", "scale", "floor", "offset", "sigma", "zscatter", "offset_stars", "floor_cells"):
        prior.setdefault(key, {}).update(more.get(key, {}))
    prior.update({k: v for k, v in more.items() if k.startswith("span_")})
    prior["errors"] = list(prior.get("errors", [])) + more["errors"]
    if more["errors"]:
        raise RuntimeError((name, more["errors"]))
    additions = [sv for sv in CATALOGUES if more["epochs"].get(sv)]
    cfht = pd.read_csv(OUT / "cfht_positions.csv")
    points = cfht[cfht.name == name]
    if len(points):
        data = append_positions(None, points, target["ra"], target["dec"])
        data["survey"] = "cfht"
        data.to_csv(wd.path(name, "ground_cfht.csv"), index=False)
        prior["epochs"]["cfht"] = len(data)
        prior["sigma"]["cfht"] = float(data.sig.median())
        additions.append("cfht")
    cfg = settings(images, additions)
    prior.pop("settings", None)                           # those of the original surveys alone do not describe what was put together here
    wd.path(name, "prep.json").write_text(json.dumps(prior))
    _, add = load_data(name, target, wd, cfg, use=tuple(additions), scale=prior["scale"],
                       floor=prior["floor"], offset=prior["offset"])
    ranked = pd.DataFrame()
    if add is not None:
        options = add[["survey", "key", "t", "sig"]].copy()
        options["no_parallax"] = add["no_parallax"].fillna(0) if "no_parallax" in add else 0
        options["sig"] = np.hypot(add.sig, add.off)
        ranked = rank_epochs(model, allowed, options, ra0, dec0)
        ranked.insert(0, "name", name)
        ranked.to_csv(wd.path(name, "priority.csv"), index=False)
    active = [sv for sv in additions if len(ranked) and sv in set(ranked.survey)]
    wd.path(name, "expanded.json").write_text(json.dumps(dict(images=images, extra=active)))
    rows = []
    for sv in (*CATALOGUES, "cfht"):
        usable = ranked[ranked.survey == sv] if len(ranked) else ranked
        row = dict(name=name, survey=sv, tied=prior["epochs"].get(sv, 0), usable=len(usable),
                   scale=prior["scale"].get(sv, 1.), offset=prior["offset"].get(sv, 0.),
                   floor=prior["floor"].get(sv, 0.))
        if len(usable):
            row.update(earliest=usable.t.min(), latest=usable.t.max(), best_t=usable.t.iloc[0],
                       best_sigma=usable.sig.iloc[0], score=usable.score.iloc[0], method=usable.method.iloc[0])
        rows.append(row)
    print(name, {r['survey']: r['usable'] for r in rows}, flush=True)
    return rows


def compute(job):
    mode, name, target = job
    wd = Workdir(NEW)
    if mode == "stage":
        return stage(name, target)
    cfg = settings(**json.loads(wd.path(name, "expanded.json").read_text()))
    if mode == "vet":
        row = vet_target(name, target, wd, cfg)
        print(name, row["flags"], flush=True)
        return row
    result = run_target(name, target, wd, cfg, refit=True)
    if result["errors"]:
        raise RuntimeError((name, result["errors"]))
    end = result.get("rv", result["joint"])
    print(name, result["class_final"], end["fm_lo"], end["fm_hi"], flush=True)


def report(targets):
    wd = Workdir(NEW)
    summary = summarize(targets, wd)
    if not summary.status.eq("ok").all() or len(summary) != len(targets):
        raise ValueError("Missing or failed expanded fits")
    coverage = pd.read_csv(OUT / "coverage.csv")
    expected = pd.MultiIndex.from_product([list(targets), (*CATALOGUES, "cfht")])
    if not coverage.set_index(["name", "survey"]).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected one coverage row for each target and survey")
    comparisons = []
    for name in targets:
        old = json.loads(Workdir(BASE).path(name, "result.json").read_text())
        new = json.loads(wd.path(name, "result.json").read_text())
        cfg = settings(**json.loads(wd.path(name, "expanded.json").read_text()))
        if new["prep"] != json.loads(wd.path(name, "prep.json").read_text()):
            raise ValueError(f"{name}: staged data changed, refit before reporting")
        verify_scan(name, targets[name], wd, cfg, new)
        if ("rv" in old) != ("rv" in new):
            raise ValueError(f"{name}: velocity availability changed")
        row = dict(name=name, velocities="rv" in new)
        for prefix, r in (("old", old), ("new", new)):
            f = r.get("rv", r["joint"])
            row.update({prefix+"_"+k: v for k, v in dict(cls=r["class_final"], fm=f["best"]["fm"], fm_lo=f["fm_lo"],
                        fm_hi=f["fm_hi"], P_d=f["best"]["P_d"], e=f["best"]["e"], open=f["open"],
                        excluded=f["fm_hi"] < 1, P_lo=f["P_lo"], P_hi=f["P_hi"]).items()})
        mask = coverage.name == name
        for i, sv in coverage.loc[mask, "survey"].items():
            coverage.loc[i, "used"] = new["joint"]["ground"].get(sv, 0)
        extra = coverage[mask & (coverage.used > 0)].sort_values("score", ascending=False)
        row.update(added=int(extra.used.sum()), surveys=" ".join(extra.survey),
                   high_e_open=row["new_open"] and row["new_e"] >= .9)
        comparisons.append(row)
    coverage["used"] = coverage.used.astype(int)
    if (coverage.used > coverage.usable).any() or (coverage.usable > coverage.tied).any():
        raise ValueError("Inconsistent coverage counts")
    coverage["rank"] = coverage.groupby("name").score.rank(method="first", ascending=False).astype("Int64")
    priorities = coverage.assign(retained=coverage.used.gt(0), first=coverage["rank"].eq(1)).groupby("survey").agg(
        fields_retained=("retained", "sum"), tied=("tied", "sum"), usable=("usable", "sum"),
        used=("used", "sum"), ranked_first=("first", "sum"), median_best_sigma=("best_sigma", "median"))
    priorities.sort_values("ranked_first", ascending=False).to_csv(OUT / "surveys.csv")
    summary.to_csv(OUT / "results.csv", index=False)
    coverage.to_csv(OUT / "coverage.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stage", "fit", "vet", "report"])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    targets = load_targets(LIST)
    names = args.only or list(targets)
    OUT.mkdir(exist_ok=True, parents=True)
    if args.mode != "report":
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(compute, [(args.mode, n, targets[n]) for n in names]))
        if args.mode in ("vet", "stage"):
            table = "vetting" if args.mode == "vet" else "coverage"
            data = pd.DataFrame(rows if args.mode == "vet" else [item for group in rows for item in group])
            path = OUT / (table + ".csv")
            if args.only and path.exists():
                previous = pd.read_csv(path)
                data = pd.concat([previous[~previous.name.isin(names)], data], ignore_index=True)
            data.to_csv(path, index=False)
    if args.mode == "report" or (args.mode == "fit" and not args.only):
        report(targets)
