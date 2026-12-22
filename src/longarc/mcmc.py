"""Posterior samples of an orbit with emcee.  Use only where a scan shows the period is closed:
with an open period the chain sits at the long-period edge of the prior and its summaries mislead.

A scan gives percentiles under the same prior from its own samples (``ScanResult.posterior``).  The chain is a second way
to them, and its draws hold every linear term.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .joint import make_model, semi_amplitude
from .orbit import OrbitModel, campbell, mass_function
from .periodscan import positions_first
from .search import COLUMNS, explore, search, surface, with_limits


def run_mcmc(gaia, ground, cfg: Config = Config(), n_walkers=48, n_steps=3000, burn=None, thin=8, n_draws=3000,
             seed=1, rv=None) -> pd.DataFrame:
    """Sample period, eccentricity and phase under the prior of the scan: uniform in frequency between the scan limits, in
    eccentricity up to ``cfg.e_max`` and in phase.

    The linear terms are at their best values during sampling, as in the scan, and drawn afterwards for each kept
    sample.  With velocities (``rv``, the table of ``joint.prepare_rv``) the likelihood is the joint one of ``JointModel``.
    The walkers start from orbits that the data allow; the first ``burn`` steps (default: a third) are not used.
    Returns one row per draw with the elements, the linear terms, orbit size, inclination, mass function and
    the velocity semi-amplitude of a dark companion (and with velocities the systemic velocity and node sign).
    """
    import emcee
    mod = make_model(gaia, ground, rv); sf = surface(mod); rng = np.random.default_rng(seed)
    cfg = with_limits(cfg, OrbitModel(gaia, None) if gaia is not None and len(gaia) else mod)       # the limits of the scan
    cfg = positions_first(mod, cfg)[0] if sf.has_rv else cfg
    burn = n_steps // 3 if burn is None else burn; limits = cfg.p_min_d, cfg.p_max_d, cfg.e_max; lo, hi = np.log(np.array(limits[:2]) / 365.25)

    def lp(th):                                           # rows of ln period in years, eccentricity, phase
        out = np.full(len(th), -np.inf); ok = (th[:, 0] >= lo) & (th[:, 0] <= hi) & (th[:, 1] >= 0) & (th[:, 1] < cfg.e_max)
        if ok.any():
            c = sf.at(np.exp(th[ok, 0]), th[ok, 1], th[ok, 2] % 1.0)[:, 3]; out[ok] = np.where(np.isfinite(c), -0.5 * c - th[ok, 0], -np.inf)
        return out

    m = search(sf, *limits)[COLUMNS].to_numpy(float); s = explore(sf, m, m, *limits, seed=seed)
    k = rng.choice(len(s.rows), size=n_walkers, p=s.weight)
    p0 = np.column_stack([np.log(s.rows[k, 0] / 365.25), s.rows[k, 1], s.rows[k, 2]]) + 1e-4 * rng.standard_normal((n_walkers, 3))
    p0[:, 0] = np.clip(p0[:, 0], lo, hi); p0[:, 1] = np.clip(np.abs(p0[:, 1]), 0.0, cfg.e_max - 1e-6)
    sampler = emcee.EnsembleSampler(n_walkers, 3, lp, vectorize=True); sampler.random_state = np.random.RandomState(seed).get_state()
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
