"""Rank archival astrometric epochs by how well they separate allowed mass families."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .frames import par_factors
from .orbit import kepler_E


def _representatives(a: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Take deterministic, evenly spaced representatives across each family."""
    parts = []
    for _, group in a.groupby("heavy", sort=False):
        group = group.sort_values([c for c in ("P_d", "e", "tau") if c in group], kind="stable")
        ix = np.linspace(0, len(group) - 1, min(len(group), max(1, limit)), dtype=int)
        parts.append(group.iloc[np.unique(ix)])
    return pd.concat(parts, ignore_index=True) if parts else a


def rank_epochs(model, allowed: pd.DataFrame, epochs: pd.DataFrame, ra: float, dec: float,
                fm_cut: float = 1.0, max_orbits: int = 48) -> pd.DataFrame:
    """Rank proposed Julian-year epochs by conditional heavy/light astrometric separation.

    ``model`` must be the astrometry-only OrbitModel used for the calibrated allowed set. ``sig`` is
    the independent per-coordinate measurement error in mas; ``cost`` is an optional relative cost.
    Scores are a robust lower-tail summary of pairwise squared Mahalanobis distances per unit cost.
    """
    if not isinstance(epochs, pd.DataFrame):
        raise TypeError("epochs must be a DataFrame")
    out = epochs.copy()
    required = {"t", "sig"}
    if not required.issubset(out.columns):
        raise ValueError("epochs requires t and sig columns")
    if "cost" not in out:
        out["cost"] = 1.0
    t = pd.to_numeric(out.t, errors="coerce").to_numpy(float)
    sig = pd.to_numeric(out.sig, errors="coerce").to_numpy(float)
    cost = pd.to_numeric(out.cost, errors="coerce").to_numpy(float)
    if np.any(~np.isfinite(t)) or np.any(~np.isfinite(sig) | (sig <= 0)) or np.any(~np.isfinite(cost) | (cost <= 0)):
        raise ValueError("t, sig, and cost must be finite; sig and cost must be positive")
    if not len(out):
        for c, d in (("score", float), ("n_heavy", int), ("n_light", int), ("method", object)):
            out[c] = pd.Series(dtype=d)
        return out
    if max_orbits < 2:
        raise ValueError("max_orbits must allow at least one representative per family")
    if not {"fm", "P_d", "e", "tau", "A", "B", "F", "G"}.issubset(allowed.columns):
        raise ValueError("allowed requires fm, P_d, e, tau, A, B, F, G columns")
    a = allowed.copy()
    for c in ("fm", "P_d", "e", "tau", "A", "B", "F", "G"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    ok = np.isfinite(a[["fm", "P_d", "e", "tau", "A", "B", "F", "G"]]).all(axis=1)
    ok &= (a.P_d > 0) & (a.e >= 0) & (a.e < 1)
    a = a.loc[ok].copy()
    a["heavy"] = a.fm >= fm_cut
    nh, nl = int(a.heavy.sum()), int((~a.heavy).sum())
    if not len(a):
        raise ValueError("no usable allowed astrometric solutions")
    if not np.isfinite([ra, dec, fm_cut]).all() or abs(dec) > 90 or fm_cut <= 0:
        raise ValueError("invalid coordinates or mass-function threshold")
    sample = _representatives(a, max(1, max_orbits // 2) if nh and nl else max_orbits)
    parx, pary = par_factors(ra, dec, t)
    # A catalogue mean across many seasons has no single parallax phase.
    if "no_parallax" in out:
        averaged = out.no_parallax.fillna(0).to_numpy(float) == 1
        parx[averaged] = pary[averaged] = 0.
    forecasts = [_predict(model, row, t, parx, pary) for row in sample.itertuples()]
    means, covs = (np.stack(v) for v in zip(*forecasts))
    heavy = sample.heavy.to_numpy()
    if nh and nl:
        # Lower quartile of cross-family distances. Batch candidates to keep
        # memory bounded even for a long list of exposures.
        scores = []
        for start in range(0, len(t), 128):
            k = slice(start, start + 128)
            delta = means[heavy, None, k] - means[None, ~heavy, k]
            v = covs[heavy, None, k] + covs[None, ~heavy, k] + sig[k, None, None]**2 * np.eye(2)
            z = np.linalg.solve(v, delta[..., None])[..., 0]
            scores.append(np.quantile((delta * z).sum(axis=-1), .25, axis=(0, 1)))
        score = np.concatenate(scores)
        method = "conditional_pairwise"
    else:
        # Total predictive variance by the law of total variance. A single
        # family provides no estimate of cross-family decision probability.
        score = (means.var(axis=0).sum(axis=1) + np.trace(covs, axis1=2, axis2=3).mean(axis=0)) / sig**2
        method = "single_family_dispersion"
    if not np.isfinite(score).all():
        raise ValueError("non-finite orbital predictions")
    out = out.assign(score=score / cost, n_heavy=nh, n_light=nl, method=method)
    return out.iloc[np.lexsort((t, -out.score.to_numpy()))].reset_index(drop=True)


def _predict(model, row, t, parx, pary):
    """Mean and 2x2 covariance of each absolute offset at fixed P, e and phase."""
    period = row.P_d / 365.25
    _, xf, xo, S, W = model.solve(period, row.e, [row.tau % 1])
    dt = t - model.t_ref
    E = kepler_E(2 * np.pi * (dt / period - row.tau), row.e)
    x, y = np.cos(E) - row.e, np.sqrt(1 - row.e**2) * np.sin(E)
    # The new position has its own calibration. No old survey offset or
    # refraction coefficient belongs in its prediction.
    fixed = np.zeros((len(t), 2, len(xf[0])))
    fixed[:, 0, 0], fixed[:, 1, 1] = 1., 1.
    fixed[:, 0, 2], fixed[:, 1, 3] = dt, dt
    fixed[:, 0, 4], fixed[:, 1, 4] = parx, pary
    orb = np.zeros((len(t), 2, 4))
    orb[:, 0, 1], orb[:, 0, 3] = x, y
    orb[:, 1, 0], orb[:, 1, 2] = x, y
    mean = fixed @ xf[0] + orb @ xo[0]
    # Project the block inverse via the Schur complement, including the
    # cross terms between proper motion, parallax and orbital coefficients.
    residual = orb - fixed @ W[0]
    cov = fixed @ model.Gff_inv @ fixed.transpose(0, 2, 1)
    cov += residual @ np.linalg.inv(S[0]) @ residual.transpose(0, 2, 1)
    return mean, (cov + cov.transpose(0, 2, 1)) / 2
