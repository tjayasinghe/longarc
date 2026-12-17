"""Synthetic stars for the tests: Gaia-like along-scan transits and survey-like two-dimensional epochs."""
import numpy as np
import pandas as pd

from longarc.frames import par_factors


def make_star(seed=0, n_gaia=80, n_ps1=40, n_ztf=200, parallax=2.0, pm=(5.0, -3.0), gaia_sig=0.15, ps1_sig=6.0, ztf_sig=12.0,
              ra=150.0, dec=20.0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(2014.6, 2019.9, n_gaia)); theta = rng.uniform(0, 360, n_gaia)
    pa, pd_ = par_factors(ra, dec, t); s, c = np.sin(np.radians(theta)), np.cos(np.radians(theta)); dt = t - 2017.5
    eta = (pm[0] * dt + parallax * pa) * s + (pm[1] * dt + parallax * pd_) * c + rng.normal(0, gaia_sig, n_gaia)
    gaia = pd.DataFrame(dict(t=t, theta=theta, pf_al=pa * s + pd_ * c, eta=eta, sig=gaia_sig))
    n = n_ps1 + n_ztf
    tg = np.concatenate([np.sort(rng.uniform(2010.0, 2014.5, n_ps1)), np.sort(rng.uniform(2018.2, 2026.5, n_ztf))])
    sig = np.concatenate([np.full(n_ps1, ps1_sig), np.full(n_ztf, ztf_sig)]); pa, pd_ = par_factors(ra, dec, tg); dt = tg - 2017.5
    ground = pd.DataFrame(dict(t=tg, x=pm[0] * dt + parallax * pa + rng.normal(0, sig), y=pm[1] * dt + parallax * pd_ + rng.normal(0, sig),
                               sig=sig, pa=pa, pd=pd_, survey=["ps1"] * n_ps1 + ["ztf"] * n_ztf, band=rng.choice(["g", "r", "i"], n),
                               key=np.arange(n).astype(str), zx=rng.normal(0, 0.3, n), zy=rng.normal(0, 0.3, n)))
    return gaia, ground


def true_rv(t, period_yr, e, tau, a0, omega, Omega, cosi, parallax, gamma=0.0, t_ref=2017.5):
    """Radial velocity (km/s) of the visible star from Campbell elements, written out independently of longarc.joint:
    z = r sin(nu + omega) sin i in au, differentiated numerically."""
    from longarc.orbit import kepler_E

    def z(tt):
        E = kepler_E(2 * np.pi * ((np.asarray(tt, float) - t_ref) / period_yr - tau), e)
        nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
        r = (a0 / parallax) * (1 - e * np.cos(E))
        return r * np.sin(nu + omega) * np.sqrt(1 - cosi ** 2)

    h = 1e-4
    return gamma + 4.740470463533349 * (z(np.asarray(t, float) + h) - z(np.asarray(t, float) - h)) / (2 * h)


def make_rv(t, period_yr, e, tau, a0, omega, Omega, cosi, parallax, gamma=10.0, sig=1.0, seed=0, inst="spec", scale=1.0):
    """A velocity table in the layout of ``longarc.joint.prepare_rv`` for the given elements; ``scale`` multiplies the orbital part."""
    rng = np.random.default_rng(seed); t = np.asarray(t, float)
    v = gamma + scale * true_rv(t, period_yr, e, tau, a0, omega, Omega, cosi, parallax) + rng.normal(0, sig, len(t))
    return pd.DataFrame(dict(t=t, v=v, sig=np.full(len(t), float(sig)), inst=inst, zp_sig=0.0, key=np.arange(len(t)).astype(str)))
