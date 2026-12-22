"""Matched archival experiment on the December control stars. No downloads.

All policies see the same initial data. Only after ranking do we generate
the extra measurement. Refit with the normal scan and clipping settings.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from longarc import Config
from longarc.frames import par_factors
from longarc.inject import inclination_cosine, inject_orbit, injection_seed
from longarc.orbit import ORBIT, T_REF, OrbitModel, orbit_offsets
from longarc.periodscan import apply_inflation, classify, scan_with_clipping
from longarc.pipeline import SETTINGS_0_2_0, load_data
from longarc.workdir import Workdir

DECEMBER = Config(**SETTINGS_0_2_0)      # as the December reports were made


@lru_cache(maxsize=12)
def control(root, name):
    wd = Workdir(root)
    prep = json.loads(wd.path(name, 'prep.json').read_text())
    cone = pd.read_csv(wd.path(name, 'gaia_cone.csv'))
    star, = cone.loc[cone.source_id == int(name[1:])].to_dict('records')
    gaia, ground = load_data(name, star, wd, DECEMBER, scale=prep['scale'], floor=prep['floor'],
                             offset=prep['offset'])
    np.testing.assert_allclose([star['ra'], star['dec']], [gaia.ra0.iloc[0], gaia.dec0.iloc[0]],
                               atol=1e-9, rtol=0)
    return star, gaia, ground


def cases(names, seed, trials):
    for name in names:
        yield (name, None, None, 0, seed, trials)
        for period in (20., 30.):
            for mass in (.6, 1.9, 5., 10.):
                for trial in range(trials):
                    yield (name, mass, period, trial, seed, trials)


def measurement(star, truth, epoch, noise):
    """Unbiased independent position. Use common standard normal draws across policies."""
    t = np.array([epoch.t])
    pa, pd_ = par_factors(star['ra'], star['dec'], t)
    x = star['pmra'] * (t - T_REF) + star['parallax'] * pa
    y = star['pmdec'] * (t - T_REF) + star['parallax'] * pd_
    if truth:
        dx, dy = orbit_offsets(t, truth['P_d'] / 365.25, truth['e'], truth['tau'],
                               *(truth[k] for k in ORBIT))
        x, y = x + dx, y + dy
    return pd.DataFrame(dict(id=epoch.id, t=t, sig=epoch.sig, x=x + noise[0] * epoch.sig,
                             y=y + noise[1] * epoch.sig))


def metrics(s, key):
    return {key + '_' + k: v for k, v in dict(cls=classify(s), open=s.open,
        period=s.best['P_d'], fm_lo=s.fm_lo, fm_hi=s.fm_hi, dchi2=s.dchi2_orbit).items()}


def run_case(job):
    from longarc.adaptive import rank_epochs
    from longarc.archive_plan import append_positions
    root, epochs, spec = job
    name, mass, period, trial, master, trials = spec
    star, gaia, ground = control(root, name)
    sid, ra, dec = (star[k] for k in ('source_id', 'ra', 'dec'))
    seed = injection_seed(sid, mass, period, trial, master)
    truth = {}
    if mass is not None:
        ci = inclination_cosine(sid, mass, period, trial, trials, master)
        gaia, ground, truth = inject_orbit(gaia, ground, mass, period, star['parallax'],
                                           seed=seed, cosi=ci)
    # The optimizer's random cloud must be independent of the injected orbit.
    fit_seed, noise_seed = np.random.SeedSequence([seed, 917]).spawn(2)
    fit_seed = int(fit_seed.generate_state(1, dtype=np.uint64)[0])
    base, _, kept = scan_with_clipping(gaia, ground, DECEMBER, seed=fit_seed)
    model = OrbitModel(*apply_inflation(gaia, kept, base.inflation))
    ranked = rank_epochs(model, base.allowed, epochs, ra, dec)
    pick = ranked.iloc[0]
    row = dict(name=name, mass=mass, years=period, trial=trial, seed=seed,
               fm=truth.get('fm'), incl=truth.get('incl'), e=truth.get('e'), tau=truth.get('tau'),
               epoch=pick.id, method=pick.method, score=pick.score,
               n_heavy=pick.n_heavy, n_light=pick.n_light, **metrics(base, 'base'))
    noise = np.random.default_rng(noise_seed).standard_normal(2)
    results = {}
    for policy, epoch in [('fixed', epochs.loc[epochs.id == 'fixed'].iloc[0]), ('adaptive', pick)]:
        if epoch.id not in results:
            position = measurement(star, truth, epoch, noise)
            new = append_positions(ground, position, ra, dec)
            fit, _, retained = scan_with_clipping(gaia, new, DECEMBER, seed=fit_seed)
            used = new.survey.iloc[-1] in set(retained.survey)
            results[epoch.id] = fit, used
        fit, used = results[epoch.id]
        row.update(metrics(fit, policy))
        row[policy + '_used'] = used
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workdir', default='work')
    p.add_argument('--out', default='archive_benchmark.csv')
    p.add_argument('--seed', type=int, default=261205617)
    p.add_argument('--trials', type=int, default=4)
    p.add_argument('--jobs', type=int, default=4)
    args = p.parse_args()
    if args.trials < 1 or args.jobs < 1:
        p.error('trials and jobs must be positive')
    controls = pd.read_csv('docs/tables/injection_tests.csv').name.unique()
    epochs = pd.read_csv('examples/archive_epochs.csv')
    specs = list(cases(sorted(controls), args.seed, args.trials))
    # Interleave fields so the first batches exercise different sky positions.
    np.random.default_rng(args.seed).shuffle(specs)
    jobs = [(args.workdir, epochs, spec) for spec in specs]
    with Path(args.out).open('x', newline='') as stream, ProcessPoolExecutor(args.jobs) as pool:
        for i, row in enumerate(pool.map(run_case, jobs), 1):
            if i == 1:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if i % 12 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} matched cases', flush=True)


if __name__ == '__main__':
    main()
