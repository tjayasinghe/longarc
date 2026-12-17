"""Offline design checks for the December BH27 image fit. Run from the repo root.

Requires the local work/bh27_* cache. No changes to scans, downloads or fits.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers
from scipy.optimize import brentq, minimize

from longarc.frames import par_factors
from longarc.joint import line_of_sight
from longarc.orbit import T_REF, OrbitModel, kepler_E, mass_function, campbell
from longarc.pipeline import load_data
from longarc.workdir import Workdir, load_targets


def differences(fn, p):
    steps = np.maximum(1, np.abs(p)) * 1e-6
    return np.column_stack([(fn(p + h) - fn(p - h)) / (2 * step)
                            for h, step in zip(np.diag(steps), steps)])


def basis(t, p):
    period, e, tau = p[:3]
    E = kepler_E(2 * np.pi * ((t - T_REF) * 365.25 / period - tau), e)
    return np.cos(E) - e, np.sqrt(1 - e**2) * np.sin(E)


def delay(t, p):
    c, h = line_of_sight(*p[-4:])
    x, y = basis(t, p)
    return 499.004784 * (c * x + h * y) / p[7]  # seconds


def design(model, best, target):
    """Use the observed cadence, frozen weights, and a local Gaussian approximation."""
    period, e, tau = (best[k] for k in ('P_d', 'e', 'tau'))
    chi, linear = model.fit(period / 365.25, e, tau)
    np.testing.assert_allclose(chi, best['chi2'], atol=1e-4, rtol=0)
    p = np.array([period, e, tau, *[linear[k] for k in model.names]])

    def profile(d):
        opt = minimize(lambda q: model.chi2(d / 365.25, *q), [e, tau],
                       method='Nelder-Mead', tol=1e-8)
        return opt.fun - chi - 1

    print('Local profile, delta chi2 = 1:',
          [round(brentq(profile, period, period + s), 2) for s in (-100, 100)])

    def position(t, q, pa, pd):
        x, y = basis(t, q)
        a, b, f, g = q[-4:]
        return (q[3] + q[5] * (t - T_REF) + q[7] * pa + b * x + g * y,
                q[4] + q[6] * (t - T_REF) + q[7] * pd + a * x + f * y)

    def signal(q):
        east, north = position(model.t, q, 0, 0)
        return (east * model.ca + north * model.cd) / model.sig

    # Keep all the existing fixed columns (DCR, survey offsets, parallax)
    # and add their prior precision only once.
    jac = differences(signal, p)
    jac[:, 3:-4] = model.Fw
    info = jac.T @ jac
    info[3:-4, 3:-4] = model.Gff
    df = differences(lambda q: mass_function(campbell(*q[-4:])[0], q[7], q[0] / 365.25), p)

    def report(label, extra=0):
        cov = np.linalg.inv(info + extra)
        print(f'{label:35s} {np.sqrt(cov[0, 0]):6.2f} d   {np.sqrt((df @ cov @ df.T).item()):.3f} Msun')

    print('Local standard errors in P and mass function')
    report('existing')
    epochs = {}
    cfht = Time('2008-05-11T08:00:00', scale='utc').jyear
    for t in (1995.45, 2000.45, cfht, 2027.45, 2029.45):
        pf = par_factors(target['ra'], target['dec'], np.array([t]))
        j = differences(lambda q: np.ravel(position(t, q, *pf)), p)
        epochs[t] = j
        for sig in (2, 5, 10):
            report(f'one epoch {t:.2f} at {sig} mas', j.T @ j / sig**2)
    anchor = epochs[cfht].T @ epochs[cfht] / 2.9**2
    report('CFHT 2008 at 2.9 mas', anchor)
    for sig in (2, 3, 5):
        report(f'CFHT + 2027 at {sig} mas', anchor + epochs[2027.45].T @ epochs[2027.45] / sig**2)
    # New positions share a frame zero point per coordinate. Assume that
    # the archival point has an independent total error, including its tie.
    new = np.vstack([epochs[2027.45], epochs[2029.45]])
    for shared in (1, 3.5):
        noise = 2**2 * np.eye(4) + shared**2 * np.kron(np.ones((2, 2)), np.eye(2))
        update = new.T @ np.linalg.solve(noise, new)
        report(f'2027+2029 shared {shared} mas', update)
        report('  plus CFHT', update + anchor)

    # Hypothetical independent half-season delays. Project out clock
    # phase, frequency, optional spin drift and optional free delay scale.
    t = np.arange(2015.25, 2026, .5)
    j = differences(lambda q: delay(t, q), p)
    for drift in (False, True):
        for scale in (False, True):
            nuisance = np.vander(t - t.mean(), 3 if drift else 2)
            if scale:
                nuisance = np.column_stack([nuisance, delay(t, p)])
            residual = j - nuisance @ np.linalg.lstsq(nuisance, j, rcond=None)[0]
            for sig in (80, 30):
                timing = residual.T @ residual / sig**2
                report(f'{sig}s drift={drift} free scale={scale}', timing)
                report('  plus CFHT', timing + anchor)
    return p


def photometry(root, target, p):
    """Targeted diagnostic at the v1 spin period. No search, significance or timing fit."""
    m = pd.read_csv(root / 'bh27_meas_ztf.csv.gz')
    meta = pd.read_csv(root / 'bh27_ztf_sci_meta.csv')
    good = meta[(meta.field == meta.field.mode()[0]) & (meta.infobits == 0) & (meta.seeing < 3)]
    print('Available before cap:', good.filtercode.value_counts().to_dict())
    print('Cached:', m[m.role == 'target'].band.value_counts().to_dict())
    iers.conf.auto_download = False
    site = EarthLocation.from_geodetic(-116.86, 33.36, 1706)
    coord = SkyCoord(target['ra'], target['dec'], unit='deg')
    for band, rows in m[(m.flag == 0) & (m.snr > 20) & (m.flux > 0)].groupby('band'):
        ref = rows[rows.role.isin(['control', 'ref'])]
        # Alternate robust fits for comparison-star means and exposure zero points.
        flux = np.log(ref.pivot(index='exposure', columns='source_id', values='flux'))
        zero = pd.Series(0., index=flux.index)
        for _ in range(6):
            means = flux.sub(zero, axis=0).median()
            zero = (flux - means).median(axis=1)
        star = rows[rows.role == 'target'].set_index('exposure')
        y = (np.log(star.flux) - zero.reindex(star.index)).to_numpy()
        y = y - np.nanmedian(y)
        keep = np.isfinite(y) & (np.abs(y) < 5 * 1.4826 * np.nanmedian(np.abs(y)))
        y = y[keep]
        time = Time(star.mjd.to_numpy()[keep], format='mjd', scale='utc', location=site)
        bary = time.tdb + time.light_travel_time(coord)
        secs = (bary.jd - 2451545.) * 86400
        dt = delay(bary.jyear, p)
        amps = []
        for sign in (0, 1, -1):
            phase = (secs - sign * dt) * (2 * np.pi / 1301.576)
            fit = np.linalg.lstsq(np.column_stack([np.ones(len(y)), np.cos(phase), np.sin(phase)]),
                                  y, rcond=None)[0]
            amps.append(round(float(100 * np.hypot(*fit[1:])), 2))
        print(band, len(y), 'RMS %', round(100 * np.std(y), 2), 'semi-amplitude % (0,+,-)', amps)


if __name__ == '__main__':
    root = Path('work')
    target = load_targets('examples/dec2026_candidates.csv')['bh27']
    result = json.loads((root / 'bh27_result.json').read_text())
    prep, joint = result['prep'], result['joint']
    data = load_data('bh27', target, Workdir(root), images=prep['image_surveys'],
                     scale=prep['scale'], floor=prep['floor'], offset=prep['offset'],
                     drop=joint['dropped_keys'], inflate=joint['inflation'])
    params = design(OrbitModel(*data), joint['best'], target)
    photometry(root, target, params)
