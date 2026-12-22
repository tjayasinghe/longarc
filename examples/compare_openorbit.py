"""The 45 black hole candidates of the OpenOrbit paper (arXiv:2612.30798, Tables 2 and 3) fitted by longarc to the same Gaia data.

    python examples/compare_openorbit.py --workdir work_openorbit --jobs 4

downloads the Gaia DR4 epoch astrometry of each star (about 12 MB in all), fits it with the default settings, and writes the
table and the figure of docs/orbit_fit_comparison.md.  The paper's values are in openorbit_candidates.csv, where ``velocities``
says what else the paper fitted: 0 nothing, 1 Gaia's transit velocities, which are downloaded and fitted here too, 2 velocities
that its authors measured in Gaia's spectra.  The last are not listed there, so those three stars are fitted without them.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from longarc import Config, Workdir, classify, scan_with_clipping
from longarc.archives import GAIA_DATA, gaia_by_ids, get_epoch, http_get
from longarc.gaia_epoch import reduce_transits
from longarc.joint import prepare_rv
from longarc.periodscan import apply_inflation, leave_out
from longarc.pipeline import load_data, scan_rv

HERE = Path(__file__).resolve().parent
QUANTITIES = dict(P="P_d", e="e", parallax="parallax", fm="fm")      # name in the tables, name in the scan (days, mas, solar masses)
GROUPS = {0: "Gaia's transits only, in both", 1: "Gaia's transits and transit velocities, in both",
          2: "With velocities from spectra in the paper, Gaia's transits only in longarc"}


def download(stars, wd: Workdir):
    """The transits of each star, its transit velocities where the paper used them, and the archive's estimate of its parallax's zero point."""
    for r in stars.itertuples():
        get_epoch(r.source_id, wd.path(r.name, "epoch.csv")); f = wd.path(r.name, "epoch_rv.csv")
        if r.velocities == 1 and not f.exists():
            b = http_get(GAIA_DATA.replace("EPOCH_ASTROMETRY", "EPOCH_PARAMETERS_RVS_SINGLE") % r.source_id, timeout=180)
            if len(b) < 500:                              # under load the archive sometimes sends nothing, and no error
                raise IOError("the Gaia archive returned no transit velocities for %s; run this again" % r.name)
            f.write_bytes(b)
    f = wd.root / "zero_points.csv"
    if not f.exists() or not set(stars.source_id) <= set(pd.read_csv(f).source_id):
        gaia_by_ids("source_id, tentative_parallax_bias", "gaiadr4.gaia_source", stars.source_id).to_csv(f, index=False)
    return stars.merge(pd.read_csv(f), on="source_id", how="left")


def velocities(f):
    """Gaia's published transit velocities as the fit takes them: those that the archive calls valid, times in Julian years."""
    d = pd.read_csv(f); d = d[d.rv_validity_flag.astype(str).str.lower() == "true"]
    return prepare_rv(pd.DataFrame(dict(t=2010 + d.obs_time_rv / 365.25, rv=d.radial_velocity, sig=d.radial_velocity_error, inst="gaia",
                                        key=d.transit_id.astype(str))))


def fit(job):
    star, root = job; wd = Workdir(root); name = star["name"]; cfg = Config()
    transits = reduce_transits(pd.read_csv(wd.path(name, "epoch.csv"))).assign(parallax_bias=star["tentative_parallax_bias"])
    transits.to_csv(wd.path(name, "gaia_transits.csv"), index=False)
    gaia, _ = load_data(name, star, wd, cfg, use=("gaia",)); s, dropped, _ = scan_with_clipping(gaia, None, cfg)
    raised, rv, info = s.inflation, None, dict(jitter=0.0)
    if star["velocities"] == 1:                           # the steps of the pipeline: the same transits, now with the velocities
        gaia_used, _ = apply_inflation(leave_out(gaia, dropped), None, raised)
        s, _, rv, info = scan_rv(gaia_used, None, velocities(wd.path(name, "epoch_rv.csv")), cfg, positions=s)
    row = dict(name=name, source_id=star["source_id"], g=star["g"], paper_velocities=star["velocities"], transits=len(gaia), left_out=len(dropped),
               errors_raised=round(raised.get("gaia", 1.0), 3), velocities=0 if rv is None else len(rv), velocity_jitter=round(info["jitter"], 3),
               longarc_class=classify(s, cfg))
    for k, col in QUANTITIES.items():
        v, plus, minus = (float(star[k + x]) for x in ("", "_plus", "_minus")); lo, mid, hi = s.posterior[col][1:4]
        row.update({"paper_" + k: v, "paper_%s_lo" % k: v - minus, "paper_%s_hi" % k: v + plus, "longarc_" + k: mid, "longarc_%s_lo" % k: lo, "longarc_%s_hi" % k: hi})
    return dict(row, allowed_P_lo=s.P_lo, allowed_P_hi=s.P_hi, allowed_fm_lo=s.fm_lo, allowed_fm_hi=s.fm_hi)


def compare(d):
    """Print how far the two differ, in units of the wider of their two 68% intervals (halved), and how wide longarc's are."""
    half = lambda who, k: (d["%s_%s_hi" % (who, k)] - d["%s_%s_lo" % (who, k)]) / 2
    inside = lambda k: (d["allowed_%s_lo" % k] <= d["paper_" + k]) & (d["paper_" + k] <= d["allowed_%s_hi" % k])
    print("%d stars; the paper's value lies in longarc's allowed range for %d periods and %d mass functions; classes: %s"
          % (len(d), inside("P").sum(), inside("fm").sum(), d.longarc_class.value_counts().to_dict()))
    for group, label in GROUPS.items():
        m = d.paper_velocities == group; print("%d stars: %s" % (m.sum(), label))
        for k in QUANTITIES if m.any() else ():
            z = ((d["longarc_" + k] - d["paper_" + k]).abs() / np.maximum(half("longarc", k), half("paper", k)))[m]
            print("  %-8s difference: median %.2f, largest %.2f (%s); width of longarc's interval over the paper's: median %.2f, %.2f to %.2f"
                  % (k, z.median(), z.max(), d.name[z.idxmax()], *np.percentile((half("longarc", k) / half("paper", k))[m], [50, 0, 100])))
    for label, col, least in (("transits left out", "left_out", 0), ("errors of the transits raised", "errors_raised", 1),
                              ("scatter added to the velocities, km/s", "velocity_jitter", 0)):
        print("%s: %s" % (label, d[d[col] > least].set_index("name")[col].to_dict()))


def draw(d, out):
    """Mass functions side by side: the paper's value and longarc's median, each with its 68% interval."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from longarc.plots import BLUE, GRID, INK, MUTED, ORANGE

    fig, ax = plt.subplots(figsize=(7.2, 9.9)); y, ticks, names = 0.0, [], []
    for group, head in GROUPS.items():
        if not (d.paper_velocities == group).any():
            continue
        y -= 0.5; ax.text(0.0, y, head, transform=ax.get_yaxis_transform(), fontsize=8.5, color=INK, weight="bold", va="center"); y -= 1.1
        for r in d[d.paper_velocities == group].sort_values("paper_fm").to_dict("records"):
            for who, dy, c, label in (("paper", 0.19, BLUE, "OpenOrbit paper"), ("longarc", -0.19, ORANGE, "longarc")):
                ax.plot([r[who + "_fm_lo"], r[who + "_fm_hi"]], [y + dy] * 2, color=c, lw=1.2, solid_capstyle="round")
                ax.plot(r[who + "_fm"], y + dy, "o", ms=5, mfc=c, mec="white", mew=0.9, label=label if not ticks else None)
            ticks.append(y); names.append(r["name"]); y -= 1.0
    ax.set_yticks(ticks, names); ax.set_ylim(y + 0.3, 0.2); ax.set_xscale("log"); ax.set_xlim(2, 400)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"]); ax.minorticks_off()
    ax.set_xlabel("Mass function (solar masses), with 68% interval", color=INK, fontsize=9); ax.tick_params(length=0, labelsize=8, colors=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2, frameon=False, fontsize=9, handletextpad=0.2, columnspacing=1.6)
    fig.tight_layout(); fig.savefig(out, dpi=150, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workdir", default="work_openorbit", help="folder for the downloads (default: work_openorbit)")
    p.add_argument("--out", default="orbit_fit_comparison", help="the table and the figure are written to this name with .csv and .png")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--only", nargs="+", help="names of some of the stars")
    a = p.parse_args(); wd = Workdir(a.workdir); stars = pd.read_csv(HERE / "openorbit_candidates.csv")
    stars = download(stars[stars.name.isin(a.only)] if a.only else stars, wd)
    with ProcessPoolExecutor(a.jobs) as pool:
        d = pd.DataFrame(pool.map(fit, [(s, wd.root) for s in stars.to_dict("records")]))
    d.to_csv(a.out + ".csv", index=False, float_format="%.6g", lineterminator="\n"); compare(d); draw(d, a.out + ".png")
