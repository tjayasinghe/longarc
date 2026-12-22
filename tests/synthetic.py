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

    def z(dt):
        E = kepler_E(2 * np.pi * (dt / period_yr - tau), e)
        nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
        r = (a0 / parallax) * (1 - e * np.cos(E))
        return r * np.sin(nu + omega) * np.sqrt(1 - cosi ** 2)

    dt, h = np.asarray(t, float) - t_ref, 1e-4 * min(1.0, period_yr * (1 - e) ** 1.5)      # a step that is short against the passage of periastron
    return gamma + 4.740470463533349 * (z(dt + h) - z(dt - h)) / (2 * h)


def make_rv(t, period_yr, e, tau, a0, omega, Omega, cosi, parallax, gamma=10.0, sig=1.0, seed=0, inst="spec", scale=1.0):
    """A velocity table in the layout of ``longarc.joint.prepare_rv`` for the given elements; ``scale`` multiplies the orbital part."""
    rng = np.random.default_rng(seed); t = np.asarray(t, float)
    v = gamma + scale * true_rv(t, period_yr, e, tau, a0, omega, Omega, cosi, parallax) + rng.normal(0, sig, len(t))
    return pd.DataFrame(dict(t=t, v=v, sig=np.full(len(t), float(sig)), inst=inst, zp_sig=0.0, key=np.arange(len(t)).astype(str)))


def write_field(wd, name, seed=0, n_star=100, n_exposure=12, ra0=150.0, dec0=20.0):
    """Raw files of a field of single stars, as ``longarc download --extra tmass`` and ``longarc images`` leave them.

    Gaia epoch astrometry of the central star, the Gaia cone, Pan-STARRS1 detections and image measurements, and 2MASS.
    Returns ``(target, cone)``.
    """
    rng = np.random.default_rng(seed); cosd = np.cos(np.radians(dec0))
    x, y = rng.uniform(-150, 150, (2, n_star)); x[0] = y[0] = 0.0                      # arcsec; the first star is the target
    cone = pd.DataFrame(dict(source_id=1000 * (seed + 1) + np.arange(n_star), ra=ra0 + x / 3600 / cosd, dec=dec0 + y / 3600, pmra=0.0, pmdec=0.0,
                             parallax=2.0, parallax_error=0.03, ruwe=1.0, phot_g_mean_mag=np.append(16.0, rng.uniform(15, 17, n_star - 1))))
    cone.to_csv(wd.path(name, "gaia_cone.csv"), index=False)
    write_epochs(wd, name, cone.iloc[0], seed)

    def seen(sig):                                                                     # every star once: a shift of the frame, and noise
        e, n = rng.uniform(-200, 200, 2)[:, None] + rng.normal(0, sig, (2, n_star))
        return dict(source_id=cone.source_id, ra=cone.ra + e / 3.6e6 / cosd, dec=cone.dec + n / 3.6e6)

    mjd = np.sort(rng.uniform(55300, 56900, n_exposure))
    pd.concat([pd.DataFrame(dict(seen(6.0), imageID=k, obsTime=t, filterID=1 + k % 3, psfQfPerfect=1.0)) for k, t in enumerate(mjd)]).drop(
        columns="source_id").to_csv(wd.path(name, "ps1_det.csv"), index=False)
    pd.concat([pd.DataFrame(dict(seen(6.0), exposure="e%d" % k, image="i%d" % k, mjd=t, band="gri"[k % 3], flux=1e4, snr=100.0, chi2=1.0, flag=0, edge=50.0,
                                 fwhm_arcsec=1.2, role="ref")) for k, t in enumerate(mjd)]).to_csv(wd.path(name, "meas_ps1.csv.gz"), index=False)
    pd.DataFrame(dict(seen(60.0), j_date=2451000.0)).drop(columns="source_id").to_csv(wd.path(name, "tmass.csv"), index=False)
    wd.path(name, "dl.json").write_text("{}")
    return dict(name=name, source_id=int(cone.source_id[0]), ra=ra0, dec=dec0, parallax=2.0), cone


def write_epochs(wd, name, star, seed):
    """The transits of ``make_star`` as the archive's epoch file: per-CCD values, the first of them the sky mapper's."""
    from longarc.gaia_epoch import YEAR_NS

    gaia, _ = make_star(seed=seed, n_gaia=60, pm=(0.0, 0.0), ra=star.ra, dec=star.dec)
    five = lambda v, first=None: "(" + ", ".join([repr(v) if first is None else repr(first)] + [repr(v)] * 4) + ")"
    pd.DataFrame([dict(transit_id=k, multipeak=False, blended=False, centroid_pos_al=five(float(r.eta), 0.0), centroid_pos_error_al=five(2 * float(r.sig)),
                       used_by_agis_al="(true, true, true, true, true)", ccd_proc_flags=five(0), obs_time_tcb=five((float(r.t) - 2010.0) * YEAR_NS),
                       scan_pos_angle=five(float(r.theta)), obs_time_bary_corr=0.0, parallax_factor_al=r.pf_al, ra0=star.ra, dec0=star.dec, g_mag=16.0)
                  for k, r in enumerate(gaia.itertuples())]).to_csv(wd.path(name, "epoch.csv"), index=False)
