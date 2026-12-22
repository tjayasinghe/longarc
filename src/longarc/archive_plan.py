"""Rank archival astrometry epochs and assess independently measured positions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .workdir import InputError, Workdir, load_targets, pick, read_csv, write_csv


def _validate_positions(positions):
    required = {"id", "t", "sig", "x", "y"}
    if not required <= set(positions):
        raise InputError("positions require columns: " + ", ".join(sorted(required)))
    p = positions.copy()
    for c in ("t", "sig", "x", "y"):
        p[c] = pd.to_numeric(p[c], errors="raise")
    if p[list(required)].isna().any().any() or not np.isfinite(p[["t", "sig", "x", "y"]].to_numpy(float)).all():
        raise InputError("position values must be finite and complete")
    if (p.sig <= 0).any():
        raise InputError("position sigmas must be positive")
    p["id"] = p.id.astype(str).str.strip()
    if p.id.duplicated().any() or p.id.eq("").any():
        raise InputError("position IDs must be unique and nonempty")
    return p


def append_positions(ground, positions, ra, dec):
    """Append measured east/north offsets, preserving the given measurements verbatim.

    Inputs are relative to the Gaia reference position at the Gaia reference epoch; callers
    must not subtract proper motion or parallax.  ``ground`` is left untouched.
    """
    from .frames import par_factors
    p = _validate_positions(positions)
    survey = "archive_position"
    if ground is not None and len(ground) and survey in set(ground.survey):
        if set(p.id) & set(ground.loc[ground.survey == survey, "key"].astype(str)):
            raise InputError("duplicate archival measurement")
    pa, pd_ = par_factors(float(ra), float(dec), p.t.to_numpy(float))
    rows = pd.DataFrame({"key": p.id, "t": p.t, "sig": p.sig, "x": p.x, "y": p.y,
                         "survey": survey, "band": "other", "off": 0.0, "zx": 0.0, "zy": 0.0,
                         "pa": pa, "pd": pd_})
    return pd.concat([ground, rows], ignore_index=True, sort=False)


def _summary(name, before, fit, measured, dropped, cfg):
    from .periodscan import classify

    row = dict(name=name, supplied=len(measured),
               rejected="|".join(k for k in dropped if k.startswith("archive_position:")),
               dropped="|".join(dropped))
    row["used"] = len(measured) - sum(k.startswith("archive_position:") for k in dropped)
    for prefix, result in (("before_", before), ("after_", fit.summary())):
        row[prefix + "class"] = classify(result, cfg)
        row[prefix + "P_d"] = result["best"]["P_d"]
        row[prefix + "fm"] = result["best"]["fm"]
        row[prefix + "e"] = result["best"]["e"]
        row[prefix + "high_e_open"] = result["open"] and result["best"]["e"] >= 0.9
        for key in ("P_lo", "P_hi", "fm_lo", "fm_hi", "open", "dchi2_orbit"):
            row[prefix + key] = result[key]
    return row


def _replay(ranked, model, allowed, gaia, ground, ra, dec, cfg, trials, finalists):
    """Stress-test the shortlist with full scans, using the same mock stars and deviates at every date."""
    from .adaptive import _predict
    from .frames import par_factors
    from .periodscan import classify, scan_with_clipping

    heavy = allowed.fm >= cfg.fm_candidate
    if ranked.empty or not heavy.any() or heavy.all():
        return ranked
    short = ranked.head(finalists)
    t = short.t.to_numpy(float)
    factors = par_factors(ra, dec, t)
    rng = np.random.default_rng(86147)
    for family, subset in (("heavy", allowed[heavy]), ("light", allowed[~heavy])):
        wins = np.zeros(len(short))
        # Model points are stress cases, not draws from an orbit posterior.
        for index in rng.integers(len(subset), size=trials):
            mean, _ = _predict(model, subset.iloc[index], t, *factors)
            noise = rng.standard_normal(2)
            for k, epoch in enumerate(short.itertuples()):
                x, y = mean[k] + float(epoch.sig) * noise
                mock = pd.DataFrame([dict(id=epoch.id, t=epoch.t, sig=epoch.sig, x=x, y=y)])
                augmented = append_positions(ground, mock, ra, dec)
                fit, dropped, _ = scan_with_clipping(gaia, augmented, cfg)
                if f"archive_position:{epoch.id}" not in dropped:
                    wins[k] += (classify(fit, cfg) == "candidate" if family == "heavy"
                                else fit.fm_hi < cfg.fm_candidate)
        ranked.loc[short.index, "recovered_" + family] = wins / trials
    ranked["replay_score"] = ranked[["recovered_heavy", "recovered_light"]].min(axis=1) / ranked.cost.astype(float)
    return ranked.sort_values("replay_score", ascending=False, kind="stable")


def _archive_one(name, target, wd, cfg, epochs, measurements, trials=0, finalists=2):
    """Recover the cached astrometry, optionally refit, then rank unused epochs.

    The settings are those of the saved fit; ``cfg`` serves for a result from before they were stored.
    """
    from .adaptive import rank_epochs
    from .orbit import OrbitModel
    from .periodscan import apply_inflation, leave_out, scan_with_clipping
    from .pipeline import finished_result, load_data, stored_config

    res = finished_result(wd, name)
    if res is None:
        raise InputError(f"{name} has no finished fit in {wd.root}: 'longarc run' comes first")
    cfg = stored_config(res, cfg)
    if int(res["source_id"]) != int(target["source_id"]):
        raise InputError(f"{name}: source ID differs from the saved result")
    prep, fit = res["prep"], res["joint"]
    images = [sv for sv, kind in fit.get("positions", {}).items() if kind == "images"]
    # A target with fewer than five tied epochs was scanned on Gaia alone (``run_target``) and its fit lists no
    # ground data; loading those few epochs here would not be the saved scan.
    use = ("gaia", *res["surveys"]) if fit.get("ground") else ("gaia",)
    kwargs = dict(use=use, scale=prep.get("scale"), floor=prep.get("floor"),
                  offset=prep.get("offset"), images=images)
    gaia, ground = load_data(name, target, wd, cfg, **kwargs)
    ra, dec = float(gaia.ra0.iloc[0]), float(gaia.dec0.iloc[0])
    model = OrbitModel(*apply_inflation(*(leave_out(d, fit.get("dropped_keys")) for d in (gaia, ground)), fit.get("inflation")))
    best = fit["best"]
    chi = model.chi2(best["P_d"] / 365.25, best["e"], best["tau"])
    allowed = pd.read_csv(wd.path(name, "allowed.csv"))
    if (model.n != fit["n_values"] or not np.isclose(chi, best["chi2"], rtol=0, atol=1e-4)
            or not np.isclose(allowed.chi2.min(), best["chi2"], rtol=0, atol=1e-4)):
        raise InputError(f"{name}: cached data, weights or allowed solutions differ from the saved scan")
    summary = None
    raw_ground = ground
    if len(measurements):
        unknown = set(measurements.id) - set(epochs.id)
        if unknown:
            raise InputError(f"{name}: unknown measurement IDs {sorted(unknown)}")
        measured = measurements.merge(epochs[["id", "t", "sig"]], on="id", validate="one_to_one")
        raw_ground = append_positions(ground, measured, ra, dec)
        # Recompute the error checks from the raw tables. Reusing the old
        # inflation or the old clip mask would double-count the first fit.
        refit, dropped, kept = scan_with_clipping(gaia, raw_ground, cfg)
        model = OrbitModel(*apply_inflation(leave_out(gaia, dropped), kept, refit.inflation))
        allowed = refit.allowed
        summary = _summary(name, fit, refit, measured, dropped, cfg)
        epochs = epochs.loc[~epochs.id.isin(measured.id)]
    ranked = rank_epochs(model, allowed, epochs, ra, dec, fm_cut=cfg.fm_candidate)
    if trials:
        ranked = _replay(ranked, model, allowed, gaia, raw_ground, ra, dec, cfg, trials, finalists)
    ranked.insert(0, "name", name)
    ranked.insert(1, "rank", np.arange(1, len(ranked) + 1))
    return ranked, summary


def add_parser(sub):
    p = sub.add_parser("archive", help="rank independent archival positions using the astrometric scan")
    p.add_argument("targets")
    p.add_argument("--workdir", "-w", default="work")
    p.add_argument("--epochs", required=True, help="CSV with id,t,sig and optionally name,cost")
    p.add_argument("--out", default="ranked.csv", help="ranked unmeasured epochs by target")
    p.add_argument("--only", nargs="+", metavar="NAME")
    p.add_argument("--measurements", help="CSV with name,id,x,y, east and north offsets in mas")
    p.add_argument("--refit-out", help="before and after comparisons for targets with measurements")
    p.add_argument("--replays", type=int, default=0, help="full simulated refits per family per finalist (slow)")
    p.add_argument("--finalists", type=int, default=2, help="number of top epochs to replay")
    p.set_defaults(func=run)


def _read_table(path, columns):
    d = read_csv(path, dtype={"name": str, "id": str}, keep_default_na=False)
    if not len(d) or not set(columns) <= set(d):
        raise InputError(f"{path}: expected at least one row and the columns {', '.join(columns)}")
    for key in [c for c in (*columns, "cost") if c in d and c not in ("name", "id")]:
        d[key] = pd.to_numeric(d[key], errors="coerce")
        if not np.isfinite(d[key]).all() or key in ("sig", "cost") and (d[key] <= 0).any():
            raise InputError(f"{path}: {key} must be a {'positive ' if key in ('sig', 'cost') else ''}number in every row")
    keys = ["name", "id"] if "name" in d else ["id"]
    for key in keys:
        d[key] = d[key].str.strip()
        if d[key].eq("").any():
            raise InputError(f"{path}: blank {key}")
    if d.duplicated(keys).any():
        raise InputError(f"{path}: duplicate IDs for the same target")
    return d


def run(a):
    from pathlib import Path

    from .config import Config

    if bool(a.measurements) != bool(a.refit_out):
        raise InputError("use --measurements and --refit-out together")
    if a.replays < 0 or a.finalists < 1:
        raise InputError("replays must be nonnegative and finalists positive")
    paths = [Path(v).resolve() for v in (a.targets, a.epochs, a.measurements, a.out, a.refit_out) if v]
    if len(paths) != len(set(paths)):
        raise InputError("inputs and output paths must be distinct")
    targets = load_targets(a.targets)
    epochs = _read_table(a.epochs, ["id", "t", "sig"])
    names = a.only or (list(epochs.name.unique()) if "name" in epochs else list(targets))
    pick(targets, names, a.targets)
    if not names or len(set(names)) != len(names):
        raise InputError("select distinct targets present in the target list")
    measurements = pd.DataFrame(columns=["name", "id", "x", "y"])
    if a.measurements:
        measurements = _read_table(a.measurements, list(measurements))[list(measurements)]
        pick(targets, list(measurements.name), a.targets)
        if not a.only and not set(measurements.name) <= set(names):
            raise InputError("target missing from epoch metadata")
    parts, summaries, wd = [], [], Workdir(a.workdir)
    for name in names:
        opt = epochs if "name" not in epochs else epochs.loc[epochs.name == name].drop(columns="name")
        if not len(opt):
            raise InputError(f"{name}: no epoch metadata")
        obs = measurements.loc[measurements.name == name]
        ranked, summary = _archive_one(name, targets[name], wd, Config(), opt, obs, a.replays, a.finalists)
        parts.append(ranked)
        if summary is not None:
            summaries.append(summary)
    if a.refit_out:
        if not summaries:
            raise InputError("no measurements for the selected targets")
        write_csv(pd.DataFrame(summaries), a.refit_out)
    write_csv(pd.concat(parts, ignore_index=True), a.out)
