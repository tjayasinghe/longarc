"""Posterior samples of an orbit with emcee.  Use only where a scan shows the period is closed:
with an open period the chain sits at the long-period edge of the prior and its summaries mislead."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .joint import make_model, semi_amplitude
from .orbit import campbell, mass_function


def run_mcmc(gaia, ground, cfg: Config = Config(), n_walkers=48, n_steps=3000, burn=1000, thin=8, n_draws=3000,
             n_start=20000, seed=1, rv=None) -> pd.DataFrame:
    """Sample period (log-uniform between the scan limits), eccentricity (uniform, below 0.95) and phase.

    The linear terms are integrated out during sampling and drawn afterwards for each kept sample.  With
    velocities (``rv``, the table of ``joint.prepare_rv``) the likelihood is the joint one of ``JointModel``.
    Returns one row per draw with the elements, the linear terms, orbit size, inclination, mass function and
    the velocity semi-amplitude of a dark companion (and with velocities the systemic velocity and node sign).
    """
    import emcee
    mod = make_model(gaia, ground, rv); rng = np.random.default_rng(seed)
    lo, hi = np.log(cfg.p_min_d / 365.25), np.log(cfg.p_max_d / 365.25)

    def lp(th):
        if not (lo <= th[0] <= hi and 0 <= th[1] < 0.95):
            return -np.inf
        return mod.lnL(np.exp(th[0]), th[1], th[2] % 1.0)

    th0 = np.column_stack([rng.uniform(lo, hi, n_start), rng.uniform(0, 0.9, n_start), rng.uniform(0, 1, n_start)])
    l0 = np.array([lp(t) for t in th0])
    p0 = th0[np.argsort(l0)[-n_walkers:]] + 1e-4 * rng.standard_normal((n_walkers, 3))
    sampler = emcee.EnsembleSampler(n_walkers, 3, lp)
    sampler.run_mcmc(p0, n_steps, progress=False)
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    rows = []
    for th in chain[rng.choice(len(chain), size=min(n_draws, len(chain)), replace=False)]:
        P, e, tau = float(np.exp(th[0])), float(th[1]), float(th[2] % 1.0)
        x = mod.draw_linear(P, e, tau, rng)
        a0, incl = campbell(x["A"], x["B"], x["F"], x["G"])
        rows.append(dict(P_d=P * 365.25, e=e, tau=tau, **x, a0=float(a0), incl=float(incl),
                         fm=float(mass_function(a0, x["parallax"], P)),
                         K=float(semi_amplitude(P, e, x)) if x["parallax"] > 0 else float("nan")))
    out = pd.DataFrame(rows)
    out.attrs["acceptance"] = float(np.mean(sampler.acceptance_fraction))
    return out
