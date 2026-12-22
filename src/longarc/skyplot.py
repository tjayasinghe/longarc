"""The orbit on the sky in one picture: the path of the star over the years, and enlarged the orbit that is left when
proper motion and parallax are taken out.

``longarc skyplot`` draws it for stored fits.  From Python there are two steps, so that a fit made elsewhere can be drawn
too: ``sky_orbit`` turns the tables and the linear terms of a fit into a ``SkyOrbit`` (or fill one yourself), and
``draw_sky`` draws that.  Needs matplotlib (``pip install longarc[plots]``).

What the right panel shows.  Every position is the best orbit at that time plus the mean residual of a group of
measurements, so a point off the line is off by what the data say.  How well the line itself is known is shown by the
other orbits that the data allow, not by the errors of the points.  Gaia measures along one direction at a time: its
transits are grouped such that each group fixes both coordinates.  Surveys are averaged by observing season.  Where the
period is too short for that, both are averaged over stretches of the orbit instead, all cycles together.  The errors
are those of the fit, with what the exposures of a season share, but without the uncertainty of the refraction terms and
of the offset of a whole survey.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .frames import par_factors, season_index
from .orbit import T_REF, TWO_PI, OrbitModel, kepler_E, orbit_offsets
from .plots import LABELS, fitted_model
from .search import COLUMNS, explore, search, surface, with_limits
from .workdir import Workdir

# The colours of the surveys differ for colour-blind eyes too; the three greys are surveys with a single position, told apart by shape.
BACK, INK, SOFT, LINE, YEAR = "#070a14", "#f4f1ea", "#aab2c5", "#fff4dc", "#ffe2a8"
COLOURS = {"gaia": "#cf9010", "ztf": "#3f8cf0", "ps1": "#d9489a", "ptf": "#45cf9d", "sdss": "#d9c4fc", "nsc": "#a8542a", "urat1": "#8f98ab",
           "ucac4": "#8f98ab", "tmass": "#8f98ab"}
SHAPES = {"gaia": "o", "ztf": "o", "ps1": "s", "ptf": "^", "sdss": "D", "nsc": "p", "urat1": "v", "ucac4": "X", "tmass": "P"}
FONTS = ("Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans")
SEASONS_FROM = 3.0          # yr; for shorter periods a season covers too much of the orbit, and the surveys are averaged by phase
PHASE_BINS = 8
ORBIT = ("A", "B", "F", "G")


@dataclass
class SkyOrbit:
    """What the picture shows: lengths in mas, times in Julian years, east and north counted from the barycentre.

    ``points``: one row per group of measurements, with ``survey``, ``t``, ``n`` (how many), ``x`` and ``y`` (proper motion and
    parallax taken out), the covariance ``cxx``, ``cyy``, ``cxy`` and a ``label`` ("" for none).
    ``transits``: Gaia's transits, with ``t``, ``theta`` (scan position angle, deg), ``res`` (residual along the scan) and ``sig``.
    ``exposures``: the single survey positions, with ``survey``, ``t``, ``x`` and ``y`` as in ``points``.
    ``others``: other orbits that the data allow, one per row, with ``P_d``, ``e``, ``tau``, the constants ``A``, ``B``, ``F``, ``G`` and the terms
    ``dra0``, ``ddec0``, ``pmra``, ``pmdec``, as ``longarc mcmc`` writes them.
    """

    period_yr: float
    e: float
    tau: float                 # (time of periastron - 2017.5) / period
    terms: dict                # A, B, F, G, parallax, pmra, pmdec, dra0, ddec0
    ra: float
    dec: float
    points: pd.DataFrame
    transits: pd.DataFrame = None
    exposures: pd.DataFrame = None
    others: pd.DataFrame = field(default=None, repr=False)

    def at(self, t):
        """East and north offset from the barycentre."""
        return orbit_offsets(t, self.period_yr, self.e, self.tau, *(self.terms[k] for k in ORBIT))

    def carried(self, t):
        """What proper motion and parallax add to that since 2017.5."""
        t = np.atleast_1d(np.asarray(t, float)); pa, pd_ = par_factors(self.ra, self.dec, t); x = self.terms
        return x["pmra"] * (t - T_REF) + x["parallax"] * pa, x["pmdec"] * (t - T_REF) + x["parallax"] * pd_

    @property
    def periastron(self) -> float:
        """The passage of periastron closest to the middle of Gaia's transits."""
        mid = self.transits.t.mean() if self.transits is not None and len(self.transits) else T_REF; t = T_REF + self.tau * self.period_yr
        return float(t + np.round((mid - t) / self.period_yr) * self.period_yr)

    @property
    def repeated(self) -> bool:
        """Whether Gaia saw the orbit more than once."""
        return self.transits is not None and len(self.transits) > 1 and self.period_yr < 0.8 * np.ptp(self.transits.t)


# -- from a fit to what is shown ----------------------------------------------------------------------------

def _times(period_yr, e, tau, first, last, n=700):
    """Times from ``first`` to ``last`` that are spaced evenly in eccentric anomaly, so that a curve through them is smooth at periastron too."""
    def anomaly(t):
        turns = (t - T_REF) / period_yr - tau; return TWO_PI * np.floor(turns) + kepler_E(TWO_PI * np.array([turns % 1.0]), e)[0]
    E = np.linspace(anomaly(first), anomaly(last), n)
    return T_REF + period_yr * (tau + (E - e * np.sin(E)) / TWO_PI)


def _travelled(sky: SkyOrbit, t):
    """How far along the orbit the star is at times ``t``, in turns: length of the path, not time."""
    grid = _times(sky.period_yr, sky.e, 0.0, T_REF, T_REF + sky.period_yr, 1500); phase = (grid - T_REF) / sky.period_yr
    x, y = orbit_offsets(grid, sky.period_yr, sky.e, 0.0, *(sky.terms[k] for k in ORBIT)); s = np.append(0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y))))
    turns = (np.asarray(t, float) - T_REF) / sky.period_yr - sky.tau
    return np.floor(turns) + np.interp(turns % 1.0, phase, s / s[-1])


def group_transits(at, theta, sig, along, largest, longest=0.125):
    """Numbers the groups of Gaia's transits: as many as possible, each of which fixes both coordinates to better than ``largest`` mas.

    ``at`` orders the transits (time or phase) and ``along`` is their place on the orbit in turns: no group is longer than ``longest``.
    Solved exactly, by dynamic programming.
    """
    o = np.argsort(at, kind="stable"); at, along = np.asarray(at, float)[o], np.asarray(along, float)[o]; n = len(o)
    s, c, w = np.sin(np.radians(theta))[o], np.cos(np.radians(theta))[o], np.asarray(sig, float)[o] ** -2.0
    H = np.vstack([np.zeros(3), np.cumsum(np.column_stack([s * s * w, s * c * w, c * c * w]), axis=0)])
    best, before = np.append(0.0, np.full(n, -np.inf)), np.zeros(n + 1, int)
    for j in range(1, n + 1):
        if j < n and at[j] - at[j - 1] < 1e-9:              # one transit is not told from another at the same place
            continue
        a, b, d = (H[j] - H[:j]).T; worst = 0.5 * (a + d) - np.hypot(0.5 * (a - d), b)       # the smaller eigenvalue of the information
        v = best[:j] + np.where(worst > largest ** -2.0, 1.0, -20.0) - np.where(along[j - 1] - along[:j] > longest, 5.0, 0.0) - 0.3 * (along[j - 1] - along[:j])
        before[j] = np.argmax(v); best[j] = v[before[j]]
    label = np.zeros(n, int); j, k = n, 0
    while j:
        label[o[before[j]:j]] = k; j = before[j]; k += 1
    return k - 1 - label


def sky_orbit(gaia, ground, period_yr, e, tau, terms, ra, dec, others=None) -> SkyOrbit:
    """The picture of one fit: the tables of ``OrbitModel`` and the linear terms that ``OrbitModel.fit`` gives for them."""
    sky = SkyOrbit(float(period_yr), float(e), float(tau), dict(terms), ra, dec, None, others=others); x = sky.terms; points = []
    if gaia is not None and len(gaia):
        t, sig, th = (gaia[k].to_numpy(float) for k in ("t", "sig", "theta")); s, c = np.sin(np.radians(th)), np.cos(np.radians(th)); oe, on = sky.at(t)
        res = gaia.eta.to_numpy(float) - x["parallax"] * gaia.pf_al.to_numpy(float) - s * (x["dra0"] + x["pmra"] * (t - T_REF) + oe) - c * (x["ddec0"] + x["pmdec"] * (t - T_REF) + on)
        sky.transits = pd.DataFrame(dict(t=t, theta=th, res=res, sig=sig)); points += _gaia_points(sky)
    if ground is not None and len(ground):
        g = ground; t = g.t.to_numpy(float); oe, on = sky.at(t); sv = g.survey.astype(str).to_numpy(); kappa = np.array([x.get("kappa_" + str(b), 0.0) for b in g.band])
        rx, ry = (g[v].to_numpy(float) - x[v0] - x[pm] * (t - T_REF) - x["parallax"] * g[p].to_numpy(float) - kappa * g[z].to_numpy(float)
                  - np.array([x.get(off + k, 0.0) for k in sv]) - o
                  for v, v0, pm, p, z, off, o in (("x", "dra0", "pmra", "pa", "zx", "off_x_", oe), ("y", "ddec0", "pmdec", "pd", "zy", "off_y_", on)))
        sky.exposures = pd.DataFrame(dict(survey=sv, t=t, x=oe + rx, y=on + ry)); points += _survey_points(sky, sv, t, rx, ry, g.sig.to_numpy(float))
    sky.points = pd.DataFrame(points, columns=["survey", "label", "t", "n", "x", "y", "cxx", "cyy", "cxy"])
    return sky


def _gaia_points(sky):
    g = sky.transits; t, sig = g.t.to_numpy(float), g.sig.to_numpy(float); s, c = np.sin(np.radians(g.theta.to_numpy(float))), np.cos(np.radians(g.theta.to_numpy(float)))
    at, along = t, _travelled(sky, t)
    if sky.repeated:                                       # by phase, from one apastron to the next, whatever the cycle
        at = (((t - T_REF) / sky.period_yr - sky.tau + 0.5) % 1.0 - 0.5) * sky.period_yr + sky.periastron; along = _travelled(sky, at)
    size = max(np.ptp(v) for v in sky.at(_times(sky.period_yr, sky.e, sky.tau, sky.periastron, sky.periastron + sky.period_yr)))
    usual = float(np.median(sig)); largest = np.clip(0.1 * size, usual * np.sqrt(12.0 / len(t)), 1.16 * usual)      # room for six groups at least
    label, w, r, out = group_transits(at, g.theta, sig, along, largest), sig ** -2.0, g.res.to_numpy(float), []
    for k in range(label.max() + 1):
        m = label == k; H = np.array([[np.sum(s[m] ** 2 * w[m]), np.sum(s[m] * c[m] * w[m])], [np.sum(s[m] * c[m] * w[m]), np.sum(c[m] ** 2 * w[m])]])
        if np.linalg.cond(H) > 1e4:                       # all along one direction: no position
            continue
        C = np.linalg.inv(H); d = C @ [np.sum(s[m] * w[m] * r[m]), np.sum(c[m] * w[m] * r[m])]; tm = np.average(at[m], weights=w[m]); oe, on = sky.at([tm])
        out.append(("gaia", "", tm, int(m.sum()), oe[0] + d[0], on[0] + d[1], C[0, 0], C[1, 1], C[0, 1]))
    return out


def _survey_points(sky, survey, t, rx, ry, sig):
    by_year = sky.period_yr >= SEASONS_FROM; w, out = sig ** -2.0, []
    phase = ((t - T_REF) / sky.period_yr - sky.tau) % 1.0; cell = season_index(t, sky.ra) if by_year else np.floor(phase * PHASE_BINS).astype(int)
    for (sv, _), i in pd.Series(np.arange(len(t))).groupby([survey, cell]):
        i = i.to_numpy(); W = w[i].sum(); tm = np.average(t[i] if by_year else sky.periastron + sky.period_yr * phase[i], weights=w[i]); oe, on = sky.at([tm])
        out.append([sv, "%d" % np.floor(tm) if by_year else "", tm, len(i), oe[0] + np.sum(w[i] * rx[i]) / W, on[0] + np.sum(w[i] * ry[i]) / W, 1 / W, 1 / W, 0.0])
    names = [tuple(p[:2]) for p in out]
    for p in out:                                         # two seasons of a survey can have their means in one year
        p[1] = "%.1f" % p[2] if p[1] and names.count(tuple(p[:2])) > 1 else p[1]
    return out


def other_orbits(mod: OrbitModel, cfg: Config = Config(), n=260, start=None, limits=None, seed=0) -> pd.DataFrame:
    """``n`` orbits drawn from those the data allow, under the prior of the scan, with every linear term drawn as well.

    ``start`` is the table of the scan (``scan.csv``) and ``limits`` its shortest and longest period in days; without them the
    minima are looked for again.
    """
    sf, rng = surface(mod), np.random.default_rng(seed)
    if limits is None:
        cfg = with_limits(cfg, mod); limits = cfg.p_min_d, cfg.p_max_d
    if start is None or not set(COLUMNS) <= set(start):
        start = search(sf, *limits, cfg.e_max)
    rows = start[COLUMNS].to_numpy(float); rows = rows[np.isfinite(rows).all(axis=1)]; rows = rows[np.argsort(rows[:, 0])]
    c = np.pad(rows[:, 3], 1, constant_values=np.inf); low = rows[(c[1:-1] <= c[:-2]) & (c[1:-1] <= c[2:])]      # the dips of the scan
    s = explore(sf, rows, low, *limits, cfg.e_max, seed=seed)
    P, e, tau = s.rows[rng.choice(len(s.rows), size=n, p=s.weight), :3].T
    return pd.DataFrame([dict(P_d=p, e=a, tau=b, **mod.draw_linear(p / 365.25, a, b, rng)) for p, a, b in zip(P, e, tau)])


# -- the picture --------------------------------------------------------------------------------------------

def _span(sky):
    """The first and last time to show: those of the measurements, or without a table of them those of the points and a whole period."""
    seen = [v.t.to_numpy(float) for v in (sky.transits, sky.exposures) if v is not None and len(v)]
    seen = np.concatenate(seen or [sky.points.t.to_numpy(float), T_REF + sky.period_yr * np.array([-0.5, 0.5])])
    return seen.min(), seen.max()


class _Labels:
    """Finds room for text in a panel: a label goes where it hides least of what is drawn there, or is left out."""

    def __init__(self, ax, renderer):
        self.ax, self.renderer, self.pt = ax, renderer, ax.figure.dpi / 72.0; f = ax.get_window_extent(); self.frame = np.array([f.x0, f.y0, f.x1, f.y1])
        self.dots, self.weight, self.boxes, self.named = np.empty((0, 2)), np.empty(0), [], np.empty((0, 2))

    def pixels(self, x, y):
        return self.ax.transData.transform(np.column_stack([np.atleast_1d(x), np.atleast_1d(y)]))

    def avoid(self, x, y, weight=1.0):
        p = self.pixels(x, y); self.dots = np.vstack([self.dots, p]); self.weight = np.append(self.weight, np.full(len(p), float(weight)))

    def avoid_symbols(self, x, y, weight=2.0, radius=4.5):
        """As ``avoid``, for symbols of that radius in points: a label must not touch their edge either."""
        p = self.pixels(x, y) if np.size(x) else np.empty((0, 2)); r = radius * self.pt
        for d in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)):
            self.dots = np.vstack([self.dots, p + d]); self.weight = np.append(self.weight, np.full(len(p), float(weight)))

    def avoid_line(self, x, y, weight=1.0):
        """As ``avoid``, for a curve: its cost does not depend on how finely it is given."""
        p = self.pixels(x, y); s = np.append(0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))); at = np.arange(0.0, s[-1] + 1e-9, 3.0 * self.pt)
        self.avoid(*self.ax.transData.inverted().transform(np.column_stack([np.interp(at, s, q) for q in p.T])).T, weight)

    def put(self, text, x, y, size, color, reach=(7, 20), limit=5.0, towards=None, line=False, own=False, zorder=9, **style):
        """Writes ``text`` near (x, y), between ``reach`` points from it.  Returns whether there was room: a place that costs at most ``limit``."""
        t = self.ax.text(x, y, text, fontsize=size, color=color, ha="center", va="center", zorder=zorder, **style); b = t.get_window_extent(self.renderer)
        half = np.array([b.width, b.height]) / 2 + 1.5 * self.pt; a, r = (v.ravel() for v in np.meshgrid(np.arange(24) * TWO_PI / 24, np.linspace(*reach, 6)))
        u = np.column_stack([np.cos(a), np.sin(a)]); here = self.pixels(x, y)[0]; mid = here + u * (r[:, None] * self.pt + np.abs(u) @ half[:, None])
        cost = (0.03 if line else 0.06) * (r - reach[0]) + np.where(((mid - half < self.frame[:2]) | (mid + half > self.frame[2:])).any(axis=1), 1e6, 0.0)
        if len(self.dots):
            cost += (np.abs(self.dots[None] - mid[:, None]) < half).all(axis=2) @ self.weight
        for m, h in self.boxes:
            cost += 40.0 * (np.abs(mid - m) < half + h).all(axis=1)
        if own:                                           # closer to its own symbol than to any other that has a name
            other = self.named[np.hypot(*(self.named - here).T) > 1.0]; far = np.hypot(*np.maximum(np.abs(other[None] - mid[:, None]) - half, 0.0).transpose(2, 0, 1))
            cost += 2.5 * (far < 1.15 * r[:, None] * self.pt).any(axis=1)
        if towards is not None:                           # a direction in the data's coordinates
            v = self.pixels(x + towards[0], y + towards[1])[0] - here; cost += 1.2 * (1.0 - u @ (v / max(np.hypot(*v), 1e-9)))
        if line:                                          # the line that ties the label to its place should not cross another label
            q = here + u[:, None] * (r[:, None, None] * self.pt * np.linspace(0.15, 1.0, 12)[None, :, None])
            for m, h in self.boxes:
                cost += 6.0 * (np.abs(q - m) < h).all(axis=2).any(axis=1)
            if len(self.dots):
                cost += 0.25 * ((np.abs(self.dots[None, None] - q[:, :, None]) < 2.0 * self.pt).all(axis=3) @ np.minimum(self.weight, 4.0)).sum(axis=1)
        k = int(np.argmin(cost))
        if cost[k] > limit:
            t.remove(); return False
        back = self.ax.transData.inverted().transform; t.set_position(back(mid[k])); self.boxes.append((mid[k], half))
        if line:
            edge = mid[k] - u[k] * np.min(half / np.maximum(np.abs(u[k]), 1e-9)); p = back(np.array([here + u[k] * min(5.0, 0.3 * r[k]) * self.pt, edge]))
            self.ax.plot(*p.T, color=SOFT, lw=0.8, zorder=zorder - 1); self.avoid_line(*p.T)
        return True


def _round_down(v):
    """The largest of 1, 2, 5, 10, 20, ... that is not above ``v``."""
    p = 10.0 ** np.floor(np.log10(v)); return max(k * p for k in (1, 2, 5) if k * p <= v * (1 + 1e-9))


def _view(sky, curve):
    """Centre and half width of the enlarged panel.  It holds the orbit, or where the data cover little of it the part they
    cover, and the survey points that are not far from it."""
    p, extent = sky.points, lambda q: float(max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))); xy = p[["x", "y"]].to_numpy(float); gaia = (p.survey == "gaia").to_numpy()
    first, last = _span(sky)
    if last - first < sky.period_yr:
        arc = np.column_stack(sky.at(_times(sky.period_yr, sky.e, sky.tau, first, last))); arc = np.vstack([arc, xy[gaia]])
        curve = arc if extent(np.vstack([curve, xy[gaia]])) > 3.0 * extent(arc) else np.vstack([curve, xy[gaia]])
    else:
        curve = np.vstack([curve, xy[gaia]])
    mid = (curve.min(axis=0) + curve.max(axis=0)) / 2; half = 0.56 * extent(curve); need = np.abs(xy - mid).max(axis=1)
    near = need[~gaia & (need < 1.65 * half) & (np.sqrt(p.cxx.to_numpy(float)) < 2.5 * half)]
    return mid, max(1.2 * half, 1.06 * near.max() if len(near) else 0.0)


def draw_sky(sky: SkyOrbit, out, title=None, dpi=200) -> dict:
    """Draws the picture and saves it as ``out``.

    Left: every position and the path of the best orbit, with the means of the seasons as large symbols.  Right: the square of the left
    panel enlarged, proper motion and parallax taken out.  Bright line: the best orbit; faint lines: ``sky.others``; short bars: Gaia's
    transits, one error either way along the scan; glows and circles: one-sigma errors; thin lines: from a survey's mean to where the orbit has
    the star at that time.  Returns which survey means are in the right panel (``shown``) and which are not, because they lie outside or their
    error is wider than the panel (``left_out``), as rows of ``sky.points``.
    """
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import fontManager
    here = {f.name for f in fontManager.ttflist}
    with matplotlib.rc_context({"font.family": next(f for f in FONTS if f in here), "font.size": 11, "text.color": INK, "axes.edgecolor": "#273047",
                                "axes.labelcolor": SOFT, "axes.labelsize": 11.5, "axes.linewidth": 0.8, "xtick.color": "#39435c", "ytick.color": "#39435c",
                                "xtick.labelcolor": SOFT, "ytick.labelcolor": SOFT, "xtick.direction": "in", "ytick.direction": "in", "axes.unicode_minus": True}):
        entries = _key(sky); rows = 1 if sum(len(h.get_label()) + 5 for h in entries) < 112 else 2
        top = 0.42 * bool(title) + 0.27 * (rows - 1); W, H, size, low = 10.5, 6.42 + top, 5.5, 0.5
        fig = Figure(figsize=(W, H), facecolor=BACK, dpi=dpi); FigureCanvasAgg(fig)
        right = fig.add_axes([(W - size - 0.2) / W, low / H, size / W, size / H], facecolor=BACK); left = fig.add_axes([0.62 / W, low / H, 3.48 / W, size / H], facecolor=BACK)
        curve = np.column_stack(sky.at(_times(sky.period_yr, sky.e, sky.tau, sky.periastron - sky.period_yr / 2, sky.periastron + sky.period_yr / 2, 1500)))
        mid, half = _view(sky, curve); shown = _draw_orbit(right, sky, curve, mid, half); _draw_path(left, right, sky, mid, half)
        for ax in (left, right):
            unit = "mas"
            if max(map(abs, (*ax.get_xlim(), *ax.get_ylim()))) > 1500.0:
                unit = "arcsec"
                for axis in (ax.xaxis, ax.yaxis):
                    axis.set_major_formatter(lambda v, _: ("%g" % (v / 1000)).replace("-", "\u2212"))
            ax.set_xlabel("Δα cos δ (%s)" % unit); ax.set_ylabel("Δδ (%s)" % unit, labelpad=-2); ax.tick_params(length=5, top=True, right=True)
        if entries:
            fig.legend(handles=entries, loc="center right", bbox_to_anchor=(1 - 0.05 / W, 1 - (top + 0.21 - 0.135 * (rows - 1)) / H), ncol=-(-len(entries) // rows),
                       frameon=False, fontsize=11.5, handletextpad=0.2, columnspacing=1.15, labelcolor=INK)
        if title:
            t = fig.text(0.62 / W, 1 - 0.27 / H, title, fontsize=13, va="center"); wide = t.get_window_extent().width / dpi
            t.set_fontsize(13 * min(1.0, (W - 0.82) / wide))
        fig.savefig(out, dpi=dpi, facecolor=BACK)
    survey = sky.points.survey != "gaia"
    return dict(shown=sky.points[survey & shown], left_out=sky.points[survey & ~shown])


def _look(survey):
    return COLOURS.get(survey, "#8f98ab"), SHAPES.get(survey, "h")


def _key(sky):
    from matplotlib.lines import Line2D
    n = (sky.points.groupby("survey").n.sum() if sky.exposures is None else sky.exposures.survey.value_counts()).to_dict(); gaia = n.pop("gaia", 0)
    gaia = gaia if sky.transits is None else len(sky.transits); mark = lambda s, **k: Line2D([], [], ls="", marker=_look(s)[1], ms=7.5, **k)
    out = [mark("gaia", mfc="#fff3d6", mec=COLOURS["gaia"], mew=1.6, label="Gaia (%d transits)" % gaia)] if gaia else []
    order = [k for k in COLOURS if k in n] + sorted(k for k in n if k not in COLOURS)
    return out + [mark(k, mfc=_look(k)[0], mec=INK, mew=0.8, label="%s (%s)" % (LABELS.get(k, k), format(n[k], ","))) for k in order]


def _others(sky, first, last):
    """The other orbits as curves in the frame of the best one."""
    x, out = sky.terms, []
    for o in ([] if sky.others is None else sky.others.itertuples()):
        t = _times(o.P_d / 365.25, o.e, o.tau, first, last, 400); a, b = orbit_offsets(t, o.P_d / 365.25, o.e, o.tau, o.A, o.B, o.F, o.G); dt = t - T_REF
        out.append(np.column_stack([a + o.dra0 - x["dra0"] + (o.pmra - x["pmra"]) * dt, b + o.ddec0 - x["ddec0"] + (o.pmdec - x["pmdec"]) * dt]))
    return out


def _glow(ax, sky, mid, half, colour_of, n=640):
    """The background: every position as a soft light of the size of its error, or of its symbol where that is larger."""
    from matplotlib.colors import to_rgb
    v = np.linspace(-half, half, n); X, Y = np.meshgrid(mid[0] - v, mid[1] + v); rgb = lambda c: np.array(to_rgb(c))
    light = np.exp(-((X - mid[0]) ** 2 + (Y - mid[1]) ** 2) / (2 * (0.58 * half) ** 2))[..., None] * rgb("#24386e") * 0.22; least = (0.012 * half) ** 2
    for r in sky.points.itertuples():
        a, b, c = r.cxx + least, r.cyy + least, r.cxy; dx, dy = X - r.x, Y - r.y
        peak = 0.55 if r.survey == "gaia" else 0.15 * min(1.0, (0.32 * half / np.sqrt(a)) ** 1.2)
        light += np.exp(-0.5 * (b * dx ** 2 - 2 * c * dx * dy + a * dy ** 2) / (a * b - c * c))[..., None] * rgb(colour_of(r.survey)) * peak
    img = 1 - (1 - rgb(BACK)) * np.exp(-1.2 * light) + np.random.default_rng(0).normal(0, 0.0025, (n, n, 1))      # the noise is against banding
    ax.imshow(np.clip(img, 0, 1), extent=(mid[0] + half, mid[0] - half, mid[1] - half, mid[1] + half), origin="lower", interpolation="bicubic", zorder=0, aspect="auto")


def _draw_orbit(ax, sky, curve, mid, half):
    from matplotlib import patheffects as pe
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Ellipse
    from matplotlib.ticker import MaxNLocator
    p, P, peri, g = sky.points, sky.period_yr, sky.periastron, sky.transits; colour = lambda s: _look(s)[0]; halo = [pe.withStroke(linewidth=3.2, foreground=BACK, alpha=0.85)]
    ax.set(xlim=(mid[0] + half, mid[0] - half), ylim=(mid[1] - half, mid[1] + half)); within = lambda x, y, k=1.0: max(abs(x - mid[0]), abs(y - mid[1])) < k * half
    ax.xaxis.set_major_locator(MaxNLocator(6)); ax.yaxis.set_major_locator(MaxNLocator(6)); _glow(ax, sky, mid, half, colour)
    start = g.t.min() if g is not None and len(g) else peri - P / 2; window = (peri - 0.6 * P, peri + 0.6 * P) if sky.repeated or g is None else (start - 0.25 * P, start + P)
    lines = _others(sky, *window)
    if lines:
        ax.add_collection(LineCollection(lines, colors="#b9c8f2", linewidths=0.55, alpha=min(0.5, 26.0 / len(lines)), zorder=1), autolim=False)
    for lw, a in ((16, 0.03), (10, 0.05), (5.5, 0.10)):
        ax.plot(*curve.T, color=YEAR, lw=lw, alpha=a, zorder=2)
    ax.plot(*curve.T, color=LINE, lw=2, zorder=3); room = _Labels(ax, ax.figure.canvas.get_renderer()); room.avoid_line(*curve.T)
    if g is not None:
        at = g.t.to_numpy(float); x, y = sky.at(at); s, c = np.sin(np.radians(g.theta.to_numpy(float))), np.cos(np.radians(g.theta.to_numpy(float))); r, e = g.res.to_numpy(float), g.sig.to_numpy(float)
        ax.add_collection(LineCollection(np.stack([np.column_stack([x + k * s, y + k * c]) for k in (r - e, r + e)], axis=1), colors="#ffc55c", linewidths=0.8, alpha=0.38, zorder=4), autolim=False)
    q = p[p.survey == "gaia"]; ax.scatter(q.x, q.y, s=24, color="#fff3d6", ec=COLOURS["gaia"], lw=1.7, zorder=7); room.avoid_symbols(q.x, q.y)
    ax.plot(0, 0, marker="+", ms=17, mew=1.8, color=INK, zorder=8, path_effects=[pe.withStroke(linewidth=4, foreground=BACK, alpha=0.6)]); arm = np.linspace(-0.04, 0.04, 9) * half
    room.avoid(np.append(arm, 0 * arm), np.append(0 * arm, arm), 1.5)

    # the means of the surveys: precise ones with their error circle, the others fainter
    sig = np.sqrt((p.cxx + p.cyy).to_numpy(float) / 2); shown = np.array([within(x, y) for x, y in zip(p.x, p.y)], bool) & (sig < 2.2 * half); names = []
    for r, e in zip(p.itertuples(), sig):
        if r.survey == "gaia" or not within(r.x, r.y) or e >= 2.2 * half:
            continue
        good = e < 0.6 * half; (ox,), (oy,) = sky.at([r.t]); c, m = _look(r.survey)
        ax.plot([ox, r.x], [oy, r.y], color=c, lw=1.2 if good else 0.9, alpha=0.8 if good else 0.45, ls="-" if good else (0, (3, 3)), zorder=4)
        ax.scatter(r.x, r.y, s=40 if good else 26, marker=m, color=c, ec=INK, lw=1.1 if good else 0.7, alpha=1 if good else 0.8, zorder=6); room.avoid_symbols(r.x, r.y)
        if good:
            v, V = np.linalg.eigh([[r.cxx, r.cxy], [r.cxy, r.cyy]])
            ax.add_patch(Ellipse((r.x, r.y), 2 * np.sqrt(v[1]), 2 * np.sqrt(v[0]), angle=np.degrees(np.arctan2(V[1, 1], V[0, 1])), fill=False, color=c, lw=0.9, alpha=0.42 * min(1.0, 0.33 * half / e), zorder=2))
        names.append((not good, e, r.label, r.x, r.y, (r.x - ox, r.y - oy)))

    years = _year_marks(ax, sky, start, mid, half, room) if P >= SEASONS_FROM and not sky.repeated else []
    _furniture(ax, sky, mid, half, room)
    note = dict(size=11, color=INK, limit=30.0, line=True, zorder=10, path_effects=halo); out = lambda x, y: (x - curve[:, 0].mean(), y - curve[:, 1].mean())
    if within(0, 0, 0.97):
        room.put("Barycentre", 0, 0, reach=(38, 110), **note)
    if sky.e > 0.05 and within(*np.ravel(sky.at([peri])), 0.97):
        (x,), (y,) = sky.at([peri]); room.put("Periastron" + ("" if sky.repeated else "\n" + _date(sky)), x, y, reach=(30, 110), towards=out(x, y), linespacing=1.35, **note)
    if g is not None and not sky.repeated:
        q = p[(p.survey == "gaia").to_numpy() & np.array([within(x, y, 0.97) for x, y in zip(p.x, p.y)], bool)]
        if len(q):                                        # tied to the arc at its middle
            t = q.t.iloc[len(q) // 2]; (x,), (y,) = sky.at([t]); room.put("Gaia, %.1f–%.1f" % (g.t.min(), g.t.max()), x, y, reach=(30, 110), towards=out(x, y), **note)
    room.named = room.pixels([k[3] for k in names if k[2]], [k[4] for k in names if k[2]])
    for faint, _, text, x, y, away in sorted(names):
        if text:
            room.put(text, x, y, 11, SOFT if faint else INK, reach=(6, 20), towards=away, own=True, path_effects=halo)
    placed = []
    for text, x, y, inward in years:                      # as many as fit, none close to another
        if all(np.hypot(x - a, y - b) > 0.24 * half for a, b in placed) and room.put(text, x, y, 10, YEAR, reach=(6, 14), limit=3.0, towards=inward, zorder=6, path_effects=halo):
            placed.append((x, y))
    return shown


def _date(sky):
    """The time of periastron, to as many digits as the other orbits agree on."""
    t = sky.periastron
    if sky.others is None or not len(sky.others):
        return "%.1f" % t
    P = sky.others.P_d.to_numpy(float) / 365.25; q = T_REF + sky.others.tau.to_numpy(float) * P; q = q + np.round((t - q) / P) * P; lo, hi = np.percentile(q, [16, 84])
    return "%.*f" % (2 if hi - lo < 0.2 else 1 if hi - lo < 2.0 else 0, t)


def _year_marks(ax, sky, start, mid, half, room):
    """Ticks on the orbit at whole years, for one period from Gaia's first transit on.  Returns the labels to place: text, place and direction."""
    step = next((k for k in (1, 2, 5, 10, 20, 50) if sky.period_yr / k <= 17), 100); out = []
    centre = np.array(sky.at(_times(sky.period_yr, sky.e, sky.tau, sky.periastron, sky.periastron + sky.period_yr))).mean(axis=1)
    for y in np.arange(np.ceil(start / step) * step, start + sky.period_yr, step):
        (a,), (b,) = sky.at([y]); (x0, x1), (y0, y1) = sky.at([y - 2e-3 * sky.period_yr, y + 2e-3 * sky.period_yr]); u = np.array([y1 - y0, x0 - x1]); u = u / max(np.hypot(*u), 1e-12)
        if max(abs(a - mid[0]), abs(b - mid[1])) > 0.96 * half:
            continue
        d = 0.0125 * half * u; ax.plot([a - d[0], a + d[0]], [b - d[1], b + d[1]], color=INK, lw=1.3, zorder=5)
        out.append(("%d" % y, a, b, u if u @ (centre - [a, b]) > 0 else -u))
    here = room.pixels([k[1] for k in out], [k[2] for k in out]) if out else []
    crowd = [np.sum(room.weight[np.hypot(*(room.dots - q).T) < 30 * room.pt]) if len(room.dots) else 0.0 for q in here]
    return [out[k] for k in np.argsort(crowd, kind="stable")]


def _furniture(ax, sky, mid, half, room):
    """Direction of motion, scale and compass, each where it is in nobody's way."""
    from matplotlib.patches import FancyArrowPatch
    P = sky.period_yr; whole = np.column_stack(sky.at(_times(P, sky.e, sky.tau, sky.periastron, sky.periastron + P, 361)))[:-1]; centre = whole.mean(axis=0); best = None
    crowd = lambda q, r: float(np.sum(room.weight[(np.hypot(*(room.dots[None] - q[:, None]).transpose(2, 0, 1)) < r * room.pt).any(axis=0)]))
    turned = np.vstack([whole] * 2); s = np.append(0.0, np.cumsum(np.hypot(*np.diff(turned, axis=0).T)))
    for i in range(0, 360, 12):                           # a short arrow beside the orbit, on its outer side
        j = int(np.searchsorted(s, s[i] + 0.13 * half)); q = turned[i:max(j, i + 2) + 1]; u = np.array([q[-1][1] - q[0][1], q[0][0] - q[-1][0]]); u = u / max(np.hypot(*u), 1e-12)
        q = q + 0.09 * half * (u if u @ (q[0] - centre) > 0 else -u)
        if np.abs(q - mid).max() < 0.9 * half:
            c = crowd(room.pixels(*q.T), 9.0)
            if best is None or c < best[0]:
                best = c, q
    if best:
        q = best[1]; ax.add_patch(FancyArrowPatch(q[0], q[-1], arrowstyle="-|>,head_length=7,head_width=3.5", color=SOFT, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=1, zorder=6)); room.avoid(*q.T, 6.0)

    plx = sky.terms["parallax"]; au = bool(plx > 0 and (sky.others is None or np.std(sky.others.parallax) < plx / 3)); unit = plx if au else 1.0
    n = _round_down(0.52 * half / unit); wide = n * unit; far = 1.0 / plx if au else 0.0
    text = "%g mas" % n if not au else "%g au at %s" % (n, "%.1f kpc" % far if far >= 1 else "%d pc" % round(1000 * far, -1 if far > 0.1 else 0))
    side = lambda k: mid[0] - k * half                    # k from -1 at the left edge, which is east, to 1
    spots = [(sx, sy) for sy in (-1, 1) for sx in (-1, 1)]; cells = [np.array([(sx * u, sy * v) for u in (0.6, 0.75, 0.9) for v in (0.7, 0.8, 0.9)]) for sx, sy in spots]
    load = [crowd(room.pixels(side(c[:, 0]), mid[1] + c[:, 1] * half), 16.0) for c in cells]; order = np.argsort(load, kind="stable"); (sx, sy), (cx, cy) = spots[order[0]], spots[order[1]]
    if (sx, sy)[0] > (cx, cy)[0]:                         # the scale to the left of the compass
        (sx, sy), (cx, cy) = (cx, cy), (sx, sy)
    x0 = side(-0.905 if sx < 0 else 0.905 - wide / half); y0 = mid[1] + (-0.905 if sy < 0 else 0.84) * half; ax.plot([x0, x0 - wide], [y0, y0], color=INK, lw=2, solid_capstyle="butt", zorder=9)
    t = ax.text(x0 - wide / 2, y0 + 0.022 * half, text, ha="center", va="bottom", fontsize=11, zorder=9); b = t.get_window_extent(room.renderer)
    edge = room.pixels([side(-0.97), side(0.97)], [y0, y0])[:, 0]; shift = max(edge[0] - b.x0, 0.0) - max(b.x1 - edge[1], 0.0)      # a long text over a short bar
    t.set_position(ax.transData.inverted().transform(room.pixels(x0 - wide / 2, y0 + 0.022 * half)[0] + [shift, 0.0]))
    room.boxes.append((np.array([(b.x0 + b.x1) / 2 + shift, (b.y0 + b.y1) / 2]), np.array([max(b.width, np.ptp(room.pixels([x0, x0 - wide], [y0, y0])[:, 0])), b.height + 8 * room.pt]) / 2))
    x0, y0 = side(-0.74 if cx < 0 else 0.76), mid[1] + (-0.91 if cy < 0 else 0.72) * half
    for dx, dy, name in ((0, 0.146, "N"), (0.146, 0, "E")):
        ax.annotate("", (x0 + dx * half, y0 + dy * half), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, shrinkA=0, shrinkB=0), zorder=9)
        ax.text(x0 + 1.25 * dx * half, y0 + 1.25 * dy * half, name, ha="center", va="center", fontsize=12.5, zorder=9)
    q = room.pixels([x0 + 0.2 * half, x0], [y0, y0 + 0.2 * half]); room.boxes.append((q.mean(axis=0), np.abs(np.diff(q, axis=0)[0]) / 2 + 3 * room.pt))


def _draw_path(ax, zoom, sky, mid, half):
    from matplotlib import patheffects as pe
    from matplotlib.patches import ConnectionPatch, Rectangle
    from matplotlib.ticker import MaxNLocator
    halo = [pe.withStroke(linewidth=3.2, foreground=BACK, alpha=0.85)]; g, e = sky.transits, sky.exposures; p = sky.points
    first, last = _span(sky); pad = 0.06 * (last - first); t = np.linspace(first - pad, last + pad, 4000)
    if sky.e > 0.3:                                       # finer where the star is fast
        t = np.unique(np.append(t, np.clip(_times(sky.period_yr, sky.e, sky.tau, t[0], t[-1], 4000), t[0], t[-1])))
    path = np.column_stack(sky.at(t)) + np.column_stack(sky.carried(t)); box = mid + np.column_stack(sky.carried(T_REF))[0]; hold = [path, box + half * np.array([[-1, -1], [1, 1]])]
    if e is not None and len(e):
        xy = e[["x", "y"]].to_numpy(float) + np.column_stack(sky.carried(e.t)); hold.append(np.percentile(xy, [2, 98], axis=0))
        for sv, i in e.groupby("survey").indices.items():
            many = len(i) > 400; ax.scatter(*xy[i].T, s=4 if many else 9, color=_look(sv)[0], alpha=0.17 if many else 0.55, lw=0, zorder=2 if many else 3)
    hold = np.vstack(hold); lo, hi = hold.min(axis=0), hold.max(axis=0); c = (lo + hi) / 2; f = ax.get_position(); shape = f.width / f.height * ax.figure.get_figwidth() / ax.figure.get_figheight()
    want = np.clip((hi[1] - lo[1]) / (hi[0] - lo[0]), 1.0, 1.0 / shape) * shape      # a flat path needs no tall panel: down to a square, in the middle
    ax.set_position([f.x0, f.y0 + f.height * (1 - want) / 2, f.width, f.height * want]); shape /= want; h = 0.53 * max((hi[0] - lo[0]) / shape, hi[1] - lo[1])
    ax.set(xlim=(c[0] + h * shape, c[0] - h * shape), ylim=(c[1] - h, c[1] + h)); ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(6))
    room = _Labels(ax, ax.figure.canvas.get_renderer()); room.avoid_line(*path.T)
    for lw, a in ((9, 0.06), (5, 0.12)):
        ax.plot(*path.T, color=YEAR, lw=lw, alpha=a, zorder=4)
    ax.plot(*path.T, color=LINE, lw=1.3, alpha=0.9, zorder=5)

    if sky.period_yr >= SEASONS_FROM:                      # the means, where the path has the star at that time plus their residual
        q = p[["x", "y"]].to_numpy(float) + np.column_stack(sky.carried(p.t)) if len(p) else np.empty((0, 2))
        for r, (x, y) in zip(p.itertuples(), q):
            if r.survey != "gaia":
                col, m = _look(r.survey); ax.errorbar(x, y, np.sqrt(r.cyy), np.sqrt(r.cxx), fmt=m, ms=6.2, color=col, mec=INK, mew=0.7, elinewidth=1, zorder=7); room.avoid_symbols(x, y)
    tm = p.t[p.survey == "gaia"].to_numpy(float) if not sky.repeated else np.array([k.mean() for k in np.array_split(np.sort(g.t.to_numpy(float)), min(20, len(g)))])
    if len(tm):
        q = np.column_stack(sky.at(tm)) + np.column_stack(sky.carried(tm))
        ax.scatter(*q.T, s=13, color="#fff3d6", ec=COLOURS["gaia"], lw=0.9, zorder=8); room.avoid_symbols(*q.T, 1.0, 3.0)
    ax.add_patch(Rectangle(box - half, 2 * half, 2 * half, fill=False, ec=INK, lw=1.3, zorder=10)); k = np.linspace(-half, half, 15)
    room.avoid(np.concatenate([box[0] + k, box[0] + k, 0 * k + box[0] - half, 0 * k + box[0] + half]), np.concatenate([0 * k + box[1] - half, 0 * k + box[1] + half, box[1] + k, box[1] + k]), 1.0)
    for s, corner in ((half, (0, 1)), (-half, (0, 0))):
        ax.figure.add_artist(ConnectionPatch((box[0] - half, box[1] + s), corner, "data", "axes fraction", axesA=ax, axesB=zoom, color=SOFT, lw=0.8, alpha=0.45, zorder=0))

    long = np.hypot(*(room.pixels(*path[-1]) - room.pixels(*path[0]))[0]) / room.pt; per_year = long / (t[-1] - t[0])      # points on the page
    step = next((n for n in (1, 2, 3, 5, 10) if n * per_year >= 34.0), None); u = path[-1] - path[0]; u = np.array([u[1], -u[0]]); u = u if u[0] < 0 else -u      # to the right
    for y in np.arange(np.ceil(t[0] / step) * step, t[-1], step) if step else ():
        x, z = (np.interp(y, t, path[:, k]) for k in (0, 1)); room.put("%d" % y, x, z, 10.5, SOFT, reach=(16, 44), limit=12.0, towards=u, line=True, path_effects=halo)


# -- stored fits --------------------------------------------------------------------------------------------

def plot_sky(name, target, wd: Workdir, cfg: Config | None = None, out=None, title=None, n_orbits=260, dpi=200) -> dict:
    """The picture for one scanned target, with the data and settings of its stored fit unless ``cfg`` is given.

    ``title`` may be True for a line with the name, period and mass function of the fit, or a text.  ``n_orbits`` is the number of
    other orbits drawn.  Returns the path (``out``, default ``<name>_sky.png`` in the work folder) and what ``draw_sky`` returns.
    """
    s = fitted_model(name, target, wd, cfg); P, e, tau = s["orbit"]; f = wd.path(name, "scan_rv.csv" if s["rv"] is not None else "scan.csv"); others = None
    if n_orbits:
        others = other_orbits(s["mod"], s["cfg"], n_orbits, pd.read_csv(f) if f.exists() else None, s["fit"].get("searched"))
    if title is True:
        r, b = s["fit"], s["fit"]["best"]; years = lambda d: "%.*f" % (1 if d > 3652 else 2 if d > 365 else 3, d / 365.25)
        star = "Gaia DR4 %s" % target["source_id"]
        title = "%s: period %s yr (%s to %s), mass function %.2f (%.2f to %.2f) Msun" % (
            star if name == "s%s" % target["source_id"] else "%s (%s)" % (name, star), years(b["P_d"]), years(r["P_lo"]), years(r["P_hi"]), b["fm"], r["fm_lo"], r["fm_hi"])
    out = out or wd.path(name, "sky.png")
    return dict(draw_sky(sky_orbit(s["gaia"], s["ground"], P, e, tau, s["x"], target["ra"], target["dec"], others), out, title, dpi), out=out)
