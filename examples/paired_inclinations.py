"""Check the December 30-year benchmark with matched orbital orientations.

Run from the repository root using the original control-star cache.
Print CSV to stdout. Compare an inclination change and a simulated archival
position separately against the original injections.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from longarc import Config
from longarc.frames import par_factors
from longarc.inject import dark_companion_a0
from longarc.orbit import orbit_offsets, thiele_innes
from longarc.periodscan import classify, scan_with_clipping
from longarc.pipeline import SETTINGS_0_2_0, load_data
from longarc.workdir import Workdir

DECEMBER = Config(**SETTINGS_0_2_0)      # as the December reports were made


def reconstruct(row):
    # cmd_inject enumerated [null, 0.6/5/10 Msun x 10/20/30 years]
    # independently in each shard. Verify both recorded random draws.
    for k in range(12):
        seed = 1000 * k + (6 if row.inj_m2 == 5 else 9)
        rng = np.random.default_rng(seed)
        e, ci = rng.uniform(0, .6), rng.uniform(-1, 1)
        if abs(e - row.inj_e) < 1e-10 and abs(np.degrees(np.arccos(ci)) - row.inj_incl) < 1e-8:
            node, peri = rng.uniform(0, 2 * np.pi, 2)
            return seed, e, ci, node, peri, rng.random()
    raise ValueError(f"Cannot reconstruct {row['name']}")


def archival_position(star, ground, coeff, e, tau):
    """Illustrative 5 mas measurement of the control star plus its injected orbit."""
    t = np.array([2000.45])
    pa, pd_ = par_factors(star.ra, star.dec, t)
    x, y = orbit_offsets(t, 30, e, tau, *coeff)
    # The two masses use the same measurement noise in each field.
    noise = np.random.default_rng(int(star.source_id)).normal(0, 5, 2)
    extra = pd.DataFrame(dict(t=t, survey='archive', band='other', key='single',
                              x=star.pmra * (t - 2017.5) + star.parallax * pa + x + noise[0],
                              y=star.pmdec * (t - 2017.5) + star.parallax * pd_ + y + noise[1],
                              sig=5., off=0., pa=pa, pd=pd_, zx=0., zy=0.))
    return pd.concat([ground, extra], ignore_index=True)


def compare(record):
    row = pd.Series(record)
    name = row['name']
    wd = Workdir('work')
    prep = json.loads(wd.path(name, 'prep.json').read_text())
    cone = pd.read_csv(wd.path(name, 'gaia_cone.csv'))
    star = next(cone[cone.source_id == int(name[1:])].itertuples())
    assert star.source_id == int(name[1:])
    star = pd.Series(star._asdict(), dtype=object)
    gaia, ground = load_data(name, star, wd, DECEMBER, scale=prep['scale'], floor=prep['floor'],
                             offset=prep['offset'])
    seed, e, ci, node, peri, tau = reconstruct(row)
    assert abs(ci) < .5 and row.inj_period_yr == 30
    a0 = dark_companion_a0(row.parallax, 1, row.inj_m2, 30)
    out = dict(name=name, mass=row.inj_m2, seed=seed, reported=row.class_scan)
    np.testing.assert_allclose([star.ra, star.dec], [gaia.ra0.iloc[0], gaia.dec0.iloc[0]], rtol=0, atol=1e-9)
    for label, cosi in [('original', ci), ('shifted', ci + np.copysign(.5, ci)), ('archive', ci)]:
        coeff = thiele_innes(a0, peri, node, cosi)
        x, y = orbit_offsets(gaia.t.to_numpy(), 30, e, tau, *coeff)
        th = np.radians(gaia.theta)
        g = gaia.assign(eta=gaia.eta + x * np.sin(th) + y * np.cos(th))
        x, y = orbit_offsets(ground.t.to_numpy(), 30, e, tau, *coeff)
        q = ground.assign(x=ground.x + x, y=ground.y + y)
        if label == 'archive':
            q = archival_position(star, q, coeff, e, tau)
        scan, _, _ = scan_with_clipping(g, q, DECEMBER, seed=seed)
        out.update({label: classify(scan), label + '_cosi': cosi,
                    label + '_open': scan.open, label + '_fm_lo': scan.fm_lo,
                    label + '_fm_hi': scan.fm_hi, label + '_P_d': scan.best['P_d']})
    return out


if __name__ == '__main__':
    data = pd.read_csv(Path('docs/tables/injection_tests.csv'))
    cases = data.query("rv_plan == 'none' and inj_period_yr == 30 and inj_m2 >= 5")
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = pd.DataFrame(pool.map(compare, cases.to_dict('records')))
    print(result.to_csv(index=False, lineterminator='\n'), end='')
