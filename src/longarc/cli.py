"""Command line: ``longarc <command> --help``."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .config import Config
from .workdir import InputError, Workdir, load_targets, pick, read_csv, shard, write_csv


def _common(p, extra=True, downloads=True, fits=True, inject=False):
    """Options of the commands that prepare targets: which surveys (``extra``), how to download and how to fit, each only where it is used."""
    p.add_argument("targets", help="target list (CSV with source_id, ra, dec; or JSON)")
    p.add_argument("--workdir", "-w", default="work", help="folder for downloads and results (default: work)")
    p.add_argument("--shard", default=None, metavar="i/n", help="do only the i-th of n disjoint shares of the list")
    p.add_argument("--jobs", "-j", type=int, default=1, help="targets handled at the same time")
    if extra:
        p.add_argument("--extra", nargs="*", default=[], choices=["ptf", "tmass", "urat1", "ucac4", "nsc"],
                       help="optional surveys to add to the fit" if fits else "optional surveys to download as well")
    if downloads:
        p.add_argument("--irsa-connections", type=int, default=None, metavar="N",
                       help="ZTF catalogue downloads open at once, over all targets (default 6; IRSA refuses a client that opens too many)")
    if fits:
        p.add_argument("--gp", action="store_true", help="remove a smooth turbulence field from each exposure (Gaussian process)")
        _fit_options(p, inject)


def _fit_options(p, inject=False, stored=False):
    """Options of a fit.  The commands that start from a ``stored`` fit take its settings and change only what is given here."""
    if stored:
        p = p.add_argument_group("settings", "The surveys and settings are those of the stored fit; these options change them.")
    p.add_argument("--images", nargs="*", default=None, choices=["ps1", "sdss", "ztf"], metavar="SURVEY",
                   help="use positions measured on the images for these surveys where 'longarc images' has made them (ps1 sdss ztf)"
                        + ("; without a name: catalogue positions" if stored else ""))
    if not inject:
        p.add_argument("--no-rv", action="store_true", help="leave radial velocities out of the fit even where 'longarc rv' has fetched them")
    p.add_argument("--no-season-floor", action="store_true", help="do not add the error shared by the exposures of a season")


def _config(a, cfg=None):
    """The settings ``cfg`` (default: the default ones) with the options given on the command line in their place."""
    given = lambda k: getattr(a, k, None)
    new = {}
    if given("extra"):
        new["extra_surveys"] = tuple(a.extra)
    if given("images") is not None:                       # an empty list asks for catalogue positions
        new["image_surveys"] = tuple(a.images)
    if given("gp"):
        new["frame_model"] = "gp"
    if given("no_rv"):
        new["use_rv"] = False
    if given("no_season_floor"):
        new["season_floor"] = False
    if given("irsa_connections"):
        new["irsa_connections"] = a.irsa_connections
    return replace(cfg or Config(), **new)


def cmd_catalog(a):
    from .catalog import fetch_catalogue
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    acc, orb = fetch_catalogue()
    acc.to_csv(out / "acc.csv", index=False); orb.to_csv(out / "orb.csv", index=False)
    print("wrote %d acceleration and %d orbit rows to %s" % (len(acc), len(orb), out))


def cmd_select(a):
    from .catalog import select_targets
    acc, orb = read_csv(a.acc), read_csv(a.orb)
    for f, t, k in ((a.acc, acc, "acceleration_ra"), (a.orb, orb, "period")):
        if k not in t:
            raise InputError("%s has no column %s: --acc and --orb take the files acc.csv and orb.csv of 'longarc catalog'" % (f, k))
    t = select_targets(acc, orb); write_csv(t, a.out)
    print("%d targets (%s) written to %s" % (len(t), t.cls.value_counts().to_dict(), a.out))


def cmd_download(a):
    from .archives import download_extras, download_target, missing_extras, set_irsa_connections
    targets, wd, cfg = load_targets(a.targets), Workdir(a.workdir), _config(a)
    set_irsa_connections(cfg.irsa_connections)
    names = [n for n in shard(list(targets), a.shard) if not wd.has(n, "dl.json") or missing_extras(n, wd, cfg)]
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
    targets = pick(load_targets(a.targets), a.only, a.targets)
    run_many(targets, Workdir(a.workdir), _config(a), jobs=a.jobs, shard_spec=a.shard,
             do_download=not a.no_download, force=a.force, verbose=lambda s: print(s, flush=True))


def cmd_rv(a):
    """Fetch radial velocities: Gaia DR4 RVS transits (through albireo) and public survey spectra."""
    from .rvdata import fetch_rv
    targets, wd = load_targets(a.targets), Workdir(a.workdir)
    for n in shard(list(targets), a.shard):
        try:
            info = fetch_rv(n, targets[n], wd, which=tuple(a.which), force=a.force)
            for what in ("result.json",):                # the fit must be redone with the velocities
                if a.force or info.get("fetched", True):
                    wd.path(n, what).unlink(missing_ok=True)
            print("%s: %s" % (n, {k: v for k, v in info.items() if k.startswith("n_") or k.endswith("error")}), flush=True)
        except Exception as ex:
            print("%s: failed: %s %s" % (n, type(ex).__name__, str(ex)[:200]), flush=True)


def cmd_images(a):
    """Download survey images and measure positions on them with every neighbour fitted at the same time."""
    from . import imaging
    targets = load_targets(a.targets); only = pick(targets, a.only, a.targets); wd = Workdir(a.workdir)
    for n in [k for k in shard(list(targets), a.shard) if k in only]:
        if not wd.has(n, "dl.json"):
            print("%s: not downloaded yet (run 'longarc download' first)" % n); continue
        try:
            # in chunks: download some, measure them, delete them; safe to stop and start again
            m = imaging.process_images(n, targets[n], wd, surveys=tuple(a.surveys), keep=a.keep)
            for what in ("prep.json", "result.json"):         # marks the target to be redone by 'longarc run'
                wd.path(n, what).unlink(missing_ok=True)
            print("%s: %s" % (n, m), flush=True)
        except Exception as ex:
            print("%s: failed: %s %s" % (n, type(ex).__name__, str(ex)[:200]), flush=True)


def cmd_forecast(a):
    from .forecast import forecast_table
    t = forecast_table(load_targets(a.targets), Workdir(a.workdir), _config(a), now=a.now, sig_new=a.sigma); write_csv(t, a.out)
    print("%d rows written to %s" % (len(t), a.out))


def cmd_plot(a):
    from .pipeline import stored_config
    from .plots import plot_target
    targets = pick(load_targets(a.targets), a.only, a.targets); wd = Workdir(a.workdir); drawn = 0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for n in targets:
        r = json.loads(wd.path(n, "result.json").read_text()) if wd.has(n, "result.json") else {}
        if r.get("joint"):
            f = plot_target(n, targets[n], wd, _config(a, stored_config(r)), out / ("orbit_%s.png" % n)); print(f, flush=True); drawn += 1
    if drawn < len(targets):
        print("%d of %d targets drawn; the others have no finished fit in %s" % (drawn, len(targets), wd.root))


def cmd_skyplot(a):
    from .pipeline import finished_result, stored_config
    from .skyplot import plot_sky
    if a.orbits < 0:
        raise InputError("--orbits must be 0 or more")
    if not 50 <= a.dpi <= 1200:
        raise InputError("--dpi must be between 50 and 1200")
    targets = pick(load_targets(a.targets), a.only, a.targets); wd = Workdir(a.workdir); drawn = 0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for n in targets:
        r = finished_result(wd, n)
        if r and r.get("joint"):
            s = plot_sky(n, targets[n], wd, _config(a, stored_config(r)), out / ("sky_%s.png" % n), a.title, a.orbits, a.dpi); drawn += 1; lost = len(s["left_out"])
            print("%s%s" % (s["out"], " (%d of %d survey means are outside the right panel or too uncertain for it)" % (lost, lost + len(s["shown"])) if lost else ""), flush=True)
    if drawn < len(targets):
        print("%d of %d targets drawn; the others have no finished fit in %s" % (drawn, len(targets), wd.root))


def cmd_summarize(a):
    from .pipeline import summarize
    t = summarize(load_targets(a.targets), Workdir(a.workdir)); write_csv(t, a.out)
    print("%d rows written to %s; classes: %s" % (len(t), a.out, t.get("class_scan", pd.Series(dtype=str)).value_counts().to_dict()))


def _inject_field(job):
    """Every injection into the control star of one field: ``(name of the star or None, rows, messages)``."""
    from .inject import injection_seed, inclination_cosine
    from .pipeline import SURVEYS, injection_row, setup_single
    field, target, cfg, a = job
    wd = Workdir(a.workdir); rows = []
    absent = [sv for sv in cfg.extra_surveys if not wd.has(field, SURVEYS[sv][1])]
    notes = ["%s: no %s data; 'longarc download --extra' fetches them" % (field, " or ".join(absent))] if absent else []
    s = setup_single(field, target, wd, cfg)
    if s is None:
        return None, rows, notes + ["%s: no matched single star" % field]
    name, single = s
    cases = [(None, None)] + [(m, p) for m in a.masses for p in a.periods]
    sid = single["source_id"]
    for m2, p in cases:
        for trial in range(a.trials if m2 is not None else 1):
            sd = injection_seed(sid, m2, p, trial, a.seed)
            ci = inclination_cosine(sid, m2, p, trial, a.trials, a.seed) if m2 is not None else None
            for plan in a.rv:
                try:
                    row = injection_row(name, single, wd, cfg, m2=m2, period_yr=p, seed=sd,
                                        trial=trial, trials=a.trials, cosi=ci,
                                        rv=None if plan == "none" else plan, sig_gaia=a.rv_sigma)
                    rows.append(dict(field=field, **row))
                except Exception as ex:
                    notes.append(f"{name} {m2} {p} {plan} trial {trial}: {ex}")
    return name, rows, notes


def cmd_inject(a):
    targets, wd, cfg = load_targets(a.targets), Workdir(a.workdir), _config(a)
    if a.trials < 1:
        raise InputError("--trials must be at least 1")
    fields = [n for n in shard(list(targets), a.shard) if wd.has(n, "dl.json")][:a.fields]
    if not fields:
        print("no target of %s is downloaded to %s: 'longarc download' or 'longarc run' comes first" % (a.targets, wd.root))
    work = [(field, targets[field], cfg, a) for field in fields]
    rows = []
    with ProcessPoolExecutor(a.jobs) if a.jobs > 1 else nullcontext() as pool:
        # in the order of the list whatever the number of jobs, so that the table does not depend on it
        for k, (name, new, notes) in enumerate((pool.map if pool else map)(_inject_field, work), 1):
            rows += new
            for note in notes:
                print(note, flush=True)
            if name is not None:
                write_csv(pd.DataFrame(rows), a.out)
                print("%d/%d %s done" % (k, len(fields), name), flush=True)


def cmd_vet(a):
    from .pipeline import stored_config, vet_target
    targets, wd = load_targets(a.targets), Workdir(a.workdir)
    rows = []
    for n in shard(list(targets), a.shard):
        f = wd.path(n, "result.json")
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        if r.get("class_scan") in a.classes or r.get("class_final") in a.classes:
            rows.append(vet_target(n, targets[n], wd, _config(a, stored_config(r)))); print("%s: %s" % (n, rows[-1]["flags"] or "no flags"), flush=True)
    write_csv(pd.DataFrame(rows), a.out)
    print("%d targets vetted, written to %s" % (len(rows), a.out))


def cmd_mcmc(a):
    from .mcmc import run_mcmc
    from .pipeline import finished_result, load_data, load_fitted, load_rv_table, prepare, rv_as_fitted, stored_config
    target, wd = pick(load_targets(a.targets), [a.name], a.targets)[a.name], Workdir(a.workdir)
    result = finished_result(wd, a.name) or {}
    if not result and not wd.has(a.name, "epoch.csv") and not wd.has(a.name, "prep.json"):
        raise InputError("%s has no finished fit and no data in %s: 'longarc run' comes first" % (a.name, wd.root))
    if result:                                            # the positions as the scan left them: without its outliers, with its raised errors
        cfg = _config(a, stored_config(result)); gaia, ground = load_fitted(a.name, target, wd, result, cfg)
    else:
        cfg = _config(a); p = prepare(a.name, target, wd, cfg)
        gaia, ground = load_data(a.name, target, wd, cfg, scale=p.get("scale"), floor=p.get("floor"), offset=p.get("offset"))
    rv = rv_as_fitted(load_rv_table(a.name, wd, cfg), result)   # the same for the velocities
    s = run_mcmc(gaia, ground, cfg, n_steps=a.steps, rv=rv)
    s.to_csv(wd.path(a.name, "samples_rv.csv" if rv is not None else "samples.csv"), index=False)
    used = {} if ground is None else ground.survey.value_counts().to_dict()
    print("in the fit: %d Gaia transits, positions from %s, %d velocities" % (
        len(gaia), ", ".join("%s (%d)" % kv for kv in used.items()) or "no survey", 0 if rv is None else len(rv)))
    print(s[["P_d", "e", "a0", "incl", "parallax", "fm", "K"]].describe(percentiles=[0.16, 0.5, 0.84]).loc[["16%", "50%", "84%"]].to_string())


def main(argv=None):
    from . import __version__
    from .archive_plan import add_parser as add_archive_parser
    ap = argparse.ArgumentParser(prog="longarc", description="Long-arc astrometric orbits from Gaia DR4 epoch astrometry and survey positions.")
    ap.add_argument("--version", action="version", version="longarc " + __version__)
    sub = ap.add_subparsers(dest="command", required=True)
    add_archive_parser(sub)
    p = sub.add_parser("catalog", help="extract long-period solutions from the Gaia DR4 binary-star tables")
    p.add_argument("--out", default="catalogue"); p.set_defaults(func=cmd_catalog)
    p = sub.add_parser("select", help="pick black-hole-compatible targets from the extracts")
    p.add_argument("--acc", required=True); p.add_argument("--orb", required=True); p.add_argument("--out", default="targets.csv")
    p.set_defaults(func=cmd_select)
    p = sub.add_parser("download", help="fetch Gaia, SDSS, Pan-STARRS1 and ZTF data for each target")
    _common(p, fits=False); p.set_defaults(func=cmd_download)
    p = sub.add_parser("topup", help="fetch again the ZTF exposures that a busy server refused, and mark those targets to be redone")
    _common(p, extra=False, fits=False); p.add_argument("--min-gap", type=float, default=0.03, help="smallest missing share of a target's exposures worth fetching (default 0.03)")
    p.set_defaults(func=cmd_topup)
    p = sub.add_parser("run", help="download if needed, tie the frames and scan each target")
    _common(p); p.add_argument("--no-download", action="store_true"); p.add_argument("--force", action="store_true")
    p.add_argument("--only", nargs="*", default=[], metavar="NAME", help="restrict to these targets (default: all)")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("rv", help="fetch radial velocities: Gaia DR4 RVS transits and public survey spectra (needs albireo for Gaia)")
    p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--shard", default=None, metavar="i/n")
    p.add_argument("--which", nargs="+", default=["gaia_rvs", "surveys"], choices=["gaia_rvs", "surveys"]); p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_rv)
    p = sub.add_parser("images", help="download survey images and measure positions on them (neighbours fitted at the same time)")
    p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--shard", default=None, metavar="i/n")
    p.add_argument("--surveys", nargs="+", default=["ps1", "sdss"], choices=["ps1", "sdss", "ztf"])
    p.add_argument("--only", nargs="*", default=[], metavar="NAME", help="restrict to these targets (default: all)")
    p.add_argument("--keep", action="store_true", help="keep the image files after measuring (default: delete them)")
    p.set_defaults(func=cmd_images)
    p = sub.add_parser("forecast", help="velocity change each allowed orbit predicts: what one or two new spectra would decide")
    p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--out", default="forecast.csv")
    p.add_argument("--now", type=float, default=None, help="Julian year of the planned spectrum (default: today)")
    p.add_argument("--sigma", type=float, default=1.0, help="error of one new spectrum in km/s (default 1)"); p.set_defaults(func=cmd_forecast)
    p = sub.add_parser("plot", help="orbit figure per target: positions, period scan and velocities (needs matplotlib)")
    p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--out", default="figures")
    p.add_argument("--only", nargs="*", default=[], metavar="NAME"); _fit_options(p, stored=True); p.set_defaults(func=cmd_plot)
    p = sub.add_parser("skyplot", help="picture of the orbit on the sky per target: the path over the years, and the orbit without proper motion and parallax (needs matplotlib)")
    p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--out", default="figures")
    p.add_argument("--only", nargs="*", default=[], metavar="NAME", help="restrict to these targets (default: all)")
    p.add_argument("--orbits", type=int, default=260, metavar="N", help="number of other orbits drawn from those the data allow (default 260; 0: none)")
    p.add_argument("--title", action="store_true", help="write name, period and mass function above the picture")
    p.add_argument("--dpi", type=int, default=200, help="resolution (default 200: 2100 pixels wide)"); _fit_options(p, stored=True); p.set_defaults(func=cmd_skyplot)
    p = sub.add_parser("summarize", help="collect the results into one table")
    p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--out", default="results.csv")
    p.set_defaults(func=cmd_summarize)
    p = sub.add_parser("inject", help="recovery test: add black-hole orbits to single stars near downloaded targets")
    _common(p, downloads=False, inject=True); p.add_argument("--fields", type=int, default=20); p.add_argument("--out", default="injection_tests.csv")
    p.add_argument("--seed", type=int, default=0, help="master seed, independent of field and shard order")
    p.add_argument("--trials", type=int, default=1, help="inclination strata per star, mass and period")
    p.add_argument("--masses", type=float, nargs="+", default=[5.0, 10.0]); p.add_argument("--periods", type=float, nargs="+", default=[10.0, 20.0, 30.0])
    p.add_argument("--rv", nargs="+", default=["none"], choices=["none", "gaia", "followup"],
                   help="velocity sets to inject into as well: Gaia RVS transits alone, or with three new spectra (default: none)")
    p.add_argument("--rv-sigma", type=float, default=15.0, help="error of one injected Gaia RVS transit in km/s (default 15)")
    p.set_defaults(func=cmd_inject)
    p = sub.add_parser("vet", help="repeat the scan without each survey and list warning flags, for the classes given")
    p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--shard", default=None, metavar="i/n")
    p.add_argument("--classes", nargs="+", default=["candidate", "possible"]); p.add_argument("--out", default="vetting.csv")
    _fit_options(p, stored=True); p.set_defaults(func=cmd_vet)
    p = sub.add_parser("mcmc", help="posterior samples for one target whose period is closed")
    p.add_argument("name"); p.add_argument("targets"); p.add_argument("--workdir", "-w", default="work"); p.add_argument("--steps", type=int, default=3000)
    _fit_options(p, stored=True); p.set_defaults(func=cmd_mcmc)
    a = ap.parse_args(argv)
    try:
        a.func(a)
    except (InputError, OSError) as ex:                   # wrong input, or a file or a server out of reach: the message says enough
        ap.exit(2 if isinstance(ex, InputError) else 1, "longarc %s: %s\n" % (a.command, " ".join(str(ex).split()) or type(ex).__name__))


if __name__ == "__main__":
    sys.exit(main())
