"""Command line: ``longarc <command> --help``."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .config import Config
from .workdir import Workdir, load_targets, shard


def _common(p, targets=True):
    if targets:
        p.add_argument("targets", help="target list (CSV with source_id, ra, dec; or JSON)")
    p.add_argument("--workdir", "-w", default="work", help="folder for downloads and results (default: work)")
    p.add_argument("--shard", default=None, metavar="i/n", help="do only the i-th of n disjoint shares of the list")
    p.add_argument("--jobs", "-j", type=int, default=1, help="targets handled at the same time")
    p.add_argument("--extra", nargs="*", default=[], choices=["ptf", "tmass", "urat1", "ucac4", "nsc"], help="optional surveys to add to the fit")
    p.add_argument("--gp", action="store_true", help="remove a smooth turbulence field from each exposure (Gaussian process)")
    p.add_argument("--irsa-connections", type=int, default=None, metavar="N",
                   help="ZTF catalogue downloads open at once, over all targets (default 6; IRSA refuses a client that opens too many)")


def _config(a):
    from dataclasses import replace
    cfg = replace(Config(), extra_surveys=tuple(getattr(a, "extra", []) or ()), frame_model="gp" if getattr(a, "gp", False) else "linear")
    if getattr(a, "irsa_connections", None):
        cfg = replace(cfg, irsa_connections=a.irsa_connections)
    return cfg


def cmd_catalog(a):
    from .catalog import fetch_catalogue
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    acc, orb = fetch_catalogue()
    acc.to_csv(out / "acc.csv", index=False); orb.to_csv(out / "orb.csv", index=False)
    print("wrote %d acceleration and %d orbit rows to %s" % (len(acc), len(orb), out))


def cmd_select(a):
    from .catalog import select_targets
    t = select_targets(pd.read_csv(a.acc), pd.read_csv(a.orb))
    t.to_csv(a.out, index=False)
    print("%d targets (%s) written to %s" % (len(t), t.cls.value_counts().to_dict(), a.out))


def cmd_download(a):
    from .archives import download_extras, download_target, set_irsa_connections
    targets, wd, cfg = load_targets(a.targets), Workdir(a.workdir), _config(a)
    set_irsa_connections(cfg.irsa_connections)
    names = [n for n in shard(list(targets), a.shard) if not wd.has(n, "dl.json") or (cfg.extra_surveys and not wd.has(n, "dlx.json"))]
    print("%d targets to download" % len(names))

    def both(n):
        info = download_target(n, targets[n], wd, cfg)
        if cfg.extra_surveys:
            info.update({k: v for k, v in download_extras(n, targets[n], wd, cfg).items() if k != "name"})
        return info

    with ThreadPoolExecutor(max_workers=max(a.jobs, 1)) as ex:
        futs = {ex.submit(both, n): n for n in names}
        for k, f in enumerate(as_completed(futs), 1):
            info = f.result(); bad = {key: v for key, v in info.items() if key.endswith("error")}
            print("%d/%d %s cone %s ps1 %s ztf %s of %s%s %s" % (
                k, len(names), info["name"], info.get("gaia_cone"), info.get("ps1_rows"), info.get("ztf_read"), info.get("ztf_selected"),
                " (%d refused by the server: run 'longarc topup' later)" % info["ztf_refused"] if info.get("ztf_refused") else "", bad or ""), flush=True)


def cmd_topup(a):
    """Fetch ZTF exposures that an earlier download lost, and mark the changed targets to be done again."""
    from .archives import set_irsa_connections, topup_ztf
    targets, wd, cfg = load_targets(a.targets), Workdir(a.workdir), _config(a)
    set_irsa_connections(cfg.irsa_connections)
    names = [n for n in shard(list(targets), a.shard) if wd.has(n, "dl.json")]

    def one(n):
        return n, topup_ztf(n, targets[n], wd, cfg, min_gap=a.min_gap)

    changed = 0
    with ThreadPoolExecutor(max_workers=max(a.jobs, 1)) as ex:
        for n, r in ex.map(one, names):
            if r.get("added", 0) > 0:
                changed += 1
                for what in ("prep.json", "result.json"):        # stale now: the next 'run --no-download' redoes this target
                    wd.path(n, what).unlink(missing_ok=True)
                print("%s: %d exposures added to %d (of %d picked; %d still refused, %d not on the server)" % (
                    n, r["added"], r["before"], r["selected"], r.get("refused", 0), r.get("missing", 0)), flush=True)
    print("%d of %d targets gained exposures; run 'longarc run ... --no-download' to redo them" % (changed, len(names)))


def cmd_run(a):
    from .pipeline import run_many
    run_many(load_targets(a.targets), Workdir(a.workdir), _config(a), jobs=a.jobs, shard_spec=a.shard,
             do_download=not a.no_download, force=a.force, verbose=lambda s: print(s, flush=True))


def cmd_summarize(a):
    from .pipeline import summarize
    t = summarize(load_targets(a.targets), Workdir(a.workdir))
    t.to_csv(a.out, index=False)
    print("%d rows written to %s; classes: %s" % (len(t), a.out, t.get("class_scan", pd.Series(dtype=str)).value_counts().to_dict()))


def cmd_inject(a):
    from .pipeline import injection_row, setup_single
    targets, wd, cfg = load_targets(a.targets), Workdir(a.workdir), Config()
    fields = [n for n in shard(list(targets), a.shard) if wd.has(n, "dl.json")][:a.fields]
    rows = []
    for k, field in enumerate(fields):
        s = setup_single(field, targets[field], wd, cfg)
        if s is None:
            print("%s: no matched single star" % field); continue
        name, single = s
        cases = [(None, None)] + [(m, p) for m in a.masses for p in a.periods]
        for i, (m2, p) in enumerate(cases):
            try:
                rows.append(dict(field=field, **injection_row(name, single, wd, cfg, m2=m2, period_yr=p, seed=1000 * k + i)))
            except Exception as ex:
                print("%s %s %s: %s" % (name, m2, p, ex))
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print("%d/%d %s done" % (k + 1, len(fields), name), flush=True)


def cmd_vet(a):
    from .pipeline import vet_target
    targets, wd, cfg = load_targets(a.targets), Workdir(a.workdir), Config()
    rows = []
    for n in shard(list(targets), a.shard):
        f = wd.path(n, "result.json")
        if f.exists() and json.loads(f.read_text()).get("class_scan") in a.classes:
            rows.append(vet_target(n, targets[n], wd, cfg)); print("%s: %s" % (n, rows[-1]["flags"] or "no flags"), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("%d targets vetted, written to %s" % (len(rows), a.out))


def cmd_mcmc(a):
    from .mcmc import run_mcmc
    from .pipeline import load_data, prepare
    targets, wd, cfg = load_targets(a.targets), Workdir(a.workdir), Config()
    p = prepare(a.name, targets[a.name], wd, cfg)
    res = wd.path(a.name, "result.json")
    drop = json.loads(res.read_text()).get("joint", {}).get("dropped_keys") if res.exists() else None
    gaia, ground = load_data(a.name, targets[a.name], wd, cfg, scale=p.get("scale"), drop=drop)
    s = run_mcmc(gaia, ground, cfg, n_steps=a.steps)
    s.to_csv(wd.path(a.name, "samples.csv"), index=False)
    print(s[["P_d", "e", "a0", "incl", "parallax", "fm"]].describe(percentiles=[0.16, 0.5, 0.84]).loc[["16%", "50%", "84%"]].to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="longarc", description="Long-arc astrometric orbits from Gaia DR4 epoch astrometry and survey positions.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("catalog", help="extract long-period solutions from the Gaia DR4 binary-star tables")
    p.add_argument("--out", default="catalogue"); p.set_defaults(func=cmd_catalog)
    p = sub.add_parser("select", help="pick black-hole-compatible targets from the extracts")
    p.add_argument("--acc", required=True); p.add_argument("--orb", required=True); p.add_argument("--out", default="targets.csv")
    p.set_defaults(func=cmd_select)
    p = sub.add_parser("download", help="fetch Gaia, SDSS, Pan-STARRS1 and ZTF data for each target")
    _common(p); p.set_defaults(func=cmd_download)
    p = sub.add_parser("topup", help="fetch again the ZTF exposures that a busy server refused, and mark those targets to be redone")
    _common(p); p.add_argument("--min-gap", type=float, default=0.03, help="smallest missing share of a target's exposures worth fetching (default 0.03)")
    p.set_defaults(func=cmd_topup)
    p = sub.add_parser("run", help="download if needed, tie the frames and scan each target")
    _common(p); p.add_argument("--no-download", action="store_true"); p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("summarize", help="collect the results into one table")
    p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--out", default="results.csv")
    p.set_defaults(func=cmd_summarize)
    p = sub.add_parser("inject", help="recovery test: add black-hole orbits to single stars near downloaded targets")
    _common(p); p.add_argument("--fields", type=int, default=20); p.add_argument("--out", default="injection_tests.csv")
    p.add_argument("--masses", type=float, nargs="+", default=[5.0, 10.0]); p.add_argument("--periods", type=float, nargs="+", default=[10.0, 20.0, 30.0])
    p.set_defaults(func=cmd_inject)
    p = sub.add_parser("vet", help="repeat the scan without each survey and list warning flags, for the classes given")
    p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--shard", default=None, metavar="i/n")
    p.add_argument("--classes", nargs="+", default=["candidate", "possible"]); p.add_argument("--out", default="vetting.csv")
    p.set_defaults(func=cmd_vet)
    p = sub.add_parser("mcmc", help="posterior samples for one target whose period is closed")
    p.add_argument("name"); p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--steps", type=int, default=3000)
    p.set_defaults(func=cmd_mcmc)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
