"""Add a synthetic orbit to real data, to measure how often the pipeline recovers it."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .joint import rv_curve
from .masses import fm_from_masses
from .orbit import T_REF, orbit_offsets, thiele_innes


def injection_seed(source_id, m2, period_yr, trial=0, seed=0) -> int:
    """Stable per-case seed, independent of iteration order and sharding."""
    # Gaia source identifiers are too large to round-trip through float64.
    payload = json.dumps([int(seed), str(source_id), None if m2 is None else float(m2),
                          None if period_yr is None else float(period_yr), int(trial)],
                         separators=(",", ":"), allow_nan=False)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def inclination_cosine(source_id, m2, period_yr, trial, trials, seed=0) -> float:
    """Stratify |cos i|, randomly assigning balanced signs and jittering each stratum."""
    if trials < 1 or not 0 <= trial < trials:
        raise ValueError("trial must be in [0, trials)")
    base = injection_seed(source_id, m2, period_yr, 0, seed)
    rng = np.random.default_rng(np.random.SeedSequence([base, 0x1AC1]))
    permutation = rng.permutation(trials)
    magnitude = (permutation[trial] + rng.random(trials)[trial]) / trials
    sign = (1 - 2 * (rng.permutation(trials)[trial] % 2)) * rng.choice([-1, 1])
    return float(sign * magnitude)


def dark_companion_a0(parallax_mas, m1, m2, period_yr):
    """Photocentre orbit size (mas) of a star of mass ``m1`` with a dark companion of mass ``m2``."""
    return parallax_mas * m2 / (m1 + m2) ** (2.0 / 3.0) * period_yr ** (2.0 / 3.0)


def inject_orbit(gaia, ground, m2, period_yr, parallax_mas, m1=1.0, seed=0, e_max=0.6, t_ref=T_REF, *, cosi=None):
    """Copies of the Gaia and ground tables with a dark-companion orbit added, and the injected truth.

    Orientation and phase are random; the eccentricity is uniform between 0 and ``e_max``.
    """
    rng = np.random.default_rng(seed)
    e = float(rng.uniform(0, e_max))
    cosi = float(rng.uniform(-1, 1)) if cosi is None else float(cosi)
    if not -1 <= cosi <= 1:
        raise ValueError("cosi must lie in [-1, 1]")
    Om, om = (float(v) for v in rng.uniform(0, 2 * np.pi, 2)); tau = float(rng.uniform(0, 1))
    a0 = dark_companion_a0(parallax_mas, m1, m2, period_yr)
    A, B, F, G = thiele_innes(a0, om, Om, cosi)
    if gaia is not None and len(gaia):
        gaia = gaia.copy(); da, dd = orbit_offsets(gaia["t"].to_numpy(float), period_yr, e, tau, A, B, F, G, t_ref)
        th = np.radians(gaia["theta"].to_numpy(float))
        gaia["eta"] = gaia["eta"].to_numpy(float) + np.sin(th) * da + np.cos(th) * dd
    if ground is not None and len(ground):
        ground = ground.copy(); da, dd = orbit_offsets(ground["t"].to_numpy(float), period_yr, e, tau, A, B, F, G, t_ref)
        ground["x"] = ground["x"].to_numpy(float) + da; ground["y"] = ground["y"].to_numpy(float) + dd
    truth = dict(m1=float(m1), m2=float(m2), P_d=float(period_yr * 365.25), e=e, tau=tau, incl=float(np.degrees(np.arccos(cosi))),
                 a0=float(a0), fm=float(fm_from_masses(m1, m2)), parallax=float(parallax_mas), seed=int(seed),
                 A=float(A), B=float(B), F=float(F), G=float(G))
    return gaia, ground, truth


def rv_plan(kind="gaia", n_gaia=30, sig_gaia=15.0, n_new=3, sig_new=1.0, now=2027.0, seed=0) -> pd.DataFrame:
    """Epochs and errors of a velocity data set to inject into.

    ``gaia``      ``n_gaia`` RVS transits spread over the Gaia DR4 interval, each with error ``sig_gaia`` (km/s): what the
                  archive holds for a 14th-magnitude star
    ``followup``  the same plus ``n_new`` spectra of error ``sig_new``, one a year starting at ``now``, from an
                  instrument whose zero point is tied to Gaia's to 0.5 km/s
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5A11]))
    d = pd.DataFrame(dict(t=np.sort(rng.uniform(2014.6, 2020.0, n_gaia)), sig=float(sig_gaia), inst="gaia_rvs", zp_sig=1.0))
    if kind == "followup":
        d = pd.concat([d, pd.DataFrame(dict(t=now + np.arange(n_new, dtype=float), sig=float(sig_new), inst="new", zp_sig=0.5))], ignore_index=True)
    elif kind != "gaia":
        raise ValueError("rv plan must be 'gaia' or 'followup'")
    return d


def inject_rv(plan: pd.DataFrame, truth: dict, gamma=0.0, seed=0, t_ref=T_REF) -> pd.DataFrame:
    """Velocities of the visible star for the dark companion of ``truth`` at the epochs and with the errors of ``plan``
    (columns ``t, sig, inst, zp_sig``), as the table ``JointModel`` takes.  The node is drawn at random."""
    rng = np.random.default_rng(seed + 7919)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    v = gamma + rv_curve(plan.t.to_numpy(float), truth["P_d"] / 365.25, truth["e"], truth["tau"], truth, sign=sign, t_ref=t_ref)
    return plan.assign(v=v + rng.normal(0.0, plan.sig.to_numpy(float)), key=np.arange(len(plan)).astype(str))[["t", "v", "sig", "inst", "zp_sig", "key"]]
