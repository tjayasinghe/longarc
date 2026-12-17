"""Add a synthetic orbit to real data, to measure how often the pipeline recovers it."""
from __future__ import annotations

import numpy as np

from .masses import fm_from_masses
from .orbit import T_REF, orbit_offsets, thiele_innes


def dark_companion_a0(parallax_mas, m1, m2, period_yr):
    """Photocentre orbit size (mas) of a star of mass ``m1`` with a dark companion of mass ``m2``."""
    return parallax_mas * m2 / (m1 + m2) ** (2.0 / 3.0) * period_yr ** (2.0 / 3.0)


def inject_orbit(gaia, ground, m2, period_yr, parallax_mas, m1=1.0, seed=0, e_max=0.6, t_ref=T_REF):
    """Copies of the Gaia and ground tables with a dark-companion orbit added, and the injected truth.

    Orientation and phase are random; the eccentricity is uniform between 0 and ``e_max``.
    """
    rng = np.random.default_rng(seed)
    e, cosi = float(rng.uniform(0, e_max)), float(rng.uniform(-1, 1))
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
                 a0=float(a0), fm=float(fm_from_masses(m1, m2)), parallax=float(parallax_mas), seed=int(seed))
    return gaia, ground, truth
