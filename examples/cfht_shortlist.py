"""Discover and measure archival CFHT astrometry for the December shortlist."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from os import sep
from pathlib import Path

import numpy as np
import pandas as pd

from cfht_archive import cutout, discover, measure
from longarc import Config, Workdir, imaging, load_targets
from longarc.archive_plan import _archive_one
from longarc.gaia_epoch import mjd_to_jyear

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "work/expanded/cfht"
TARGETS = ROOT / "examples/dec2026_candidates.csv"
OUTPUT = ROOT / "docs/tables/expanded"
BH27 = ROOT / "docs/tables/cfht_bh27"
NO_IMAGES = "no calibrated MegaPrime r-band images in this cone"
EPOCH_COLUMNS = ["id", "t", "sig", "cost", "uris"]
POSITION_COLUMNS = ["name", "id", "t", "sig", "x", "y"]
FRAME_COLUMNS = ["name", "id", "uri", "status", "detail", "file", "airmass", "fwhm",
                 "n_control", "affine", "quadratic", "n_ref", "x", "y", "centroid", "mjd"]


def discover_target(item):
    name, target = item
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "discovery.csv"
    if path.exists():
        return name, pd.read_csv(path), ""
    try:
        epochs = discover(target["ra"], target["dec"], sigma=5.)
    except ValueError as exc:
        if str(exc) != NO_IMAGES:
            return name, pd.DataFrame(columns=EPOCH_COLUMNS), str(exc)
        epochs = pd.DataFrame(columns=EPOCH_COLUMNS)
    except Exception as exc:
        return name, pd.DataFrame(columns=EPOCH_COLUMNS), str(exc)
    epochs.to_csv(path, index=False)
    print(f"{name}: {len(epochs)} r-band nights", flush=True)
    return name, epochs, ""


def discover_all(targets):
    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(discover_target, targets.items()))


def measure_target(entry, target, work):
    name, epochs, error = entry
    if error or epochs.empty:
        return [dict(name=name, status="discovery_error" if error else "no_r_images",
                     detail=error)], [], []

    if name == "bh27":
        ranked = pd.read_csv(BH27 / "ranking.csv")
        position = pd.read_csv(BH27 / "positions.csv").merge(
            pd.read_csv(BH27 / "epochs.csv")[["id", "t", "sig"]], on="id", validate="one_to_one"
        ).iloc[0].to_dict()
        night = ranked.loc[ranked.id == position["id"]].iloc[0]
        uris = {uri.split("/")[-1].split(".")[0]: uri for uri in night.uris.split("|")}
        frames = [
            dict(name=name, id=night.id, uri=uris[row["file"].split("_")[0]], status="accepted", **row)
            for row in pd.read_csv(BH27 / "frames.csv").to_dict("records")
        ]
        inventory = epochs.merge(ranked[["id", "rank", "score", "method"]], on="id", how="left")
        inventory.insert(0, "name", name)
        inventory["status"] = np.where(inventory.id == night.id, "reused", "untried")
        return inventory.to_dict("records"), frames, [position]

    try:
        ranked, _ = _archive_one(name, target, work, Config(), epochs, pd.DataFrame())
    except (OSError, KeyError, ValueError) as exc:
        inventory = epochs.assign(name=name, status="ranking_error", detail=str(exc))
        return inventory.to_dict("records"), [], []

    try:
        cone = pd.read_csv(work.path(name, "gaia_cone.csv"))
        stars, refs, _ = imaging.stars_to_measure(cone, target)
    except (OSError, KeyError, ValueError) as exc:
        inventory = ranked.assign(status="reference_error", detail=str(exc))
        return inventory.to_dict("records"), [], []

    folder = CACHE / name
    inventory, frames, positions = [], [], []
    for night in ranked.to_dict("records"):
        inventory.append(night)
        accepted = []
        for uri in night["uris"].split("|"):
            frame = dict(name=name, id=night["id"], uri=uri)
            try:
                filename = cutout(folder, uri, target["ra"], target["dec"])
                frame.update(measure(filename, target, cone, stars, refs))
            except Exception as exc:
                detail = str(exc).replace(f"{folder}{sep}", "")
                frame.update(status="rejected", detail=f"{type(exc).__name__}: {detail}")
            else:
                frame["status"] = "accepted"
                accepted.append(frame)
            frames.append(frame)
        night["status"] = "measured" if accepted else "all_attempted_frames_rejected"
        if accepted and not positions:
            qa = pd.DataFrame(accepted)
            scatter = max(qa.quadratic.median(), qa.centroid.median(),
                          qa[["x", "y"]].std(ddof=0).max())
            positions.append(dict(name=name, id=night["id"], t=mjd_to_jyear(qa.mjd.mean()),
                                  sig=np.hypot(scatter, 3.5), x=qa.x.mean(), y=qa.y.mean()))
    print(f"{name}: {len(positions)} positions from {len(frames)} attempted images", flush=True)
    return inventory, frames, positions


def main():
    targets = load_targets(TARGETS)
    work = Workdir(ROOT / "work")
    entries = discover_all(targets)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda entry: measure_target(entry, targets[entry[0]], work), entries))
    inventory, frames, positions = (
        [row for rows in group for row in rows] for group in zip(*results)
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inventory).reindex(columns=[
        "name", "rank", *EPOCH_COLUMNS, "score", "method", "n_heavy", "n_light", "status", "detail"
    ]).to_csv(OUTPUT / "cfht_inventory.csv", index=False)
    pd.DataFrame(frames, columns=FRAME_COLUMNS).to_csv(OUTPUT / "cfht_frames.csv", index=False)
    pd.DataFrame(positions, columns=POSITION_COLUMNS).to_csv(OUTPUT / "cfht_positions.csv", index=False)


if __name__ == "__main__":
    main()
