"""Validate the complete matched archive experiment and print field-paired comparisons."""
import argparse

import numpy as np
import pandas as pd

from archive_benchmark import cases, inclination_cosine, injection_seed


def validate(rows, master, trials):
    controls = pd.read_csv('docs/tables/injection_tests.csv').name.unique()
    expected = {injection_seed(int(name[1:]), mass, years, trial, seed)
                for name, mass, years, trial, seed, _ in cases(controls, master, trials)}
    assert rows.seed.is_unique and set(rows.seed) == expected
    for row in rows.itertuples():
        if pd.notna(row.mass):
            ci = inclination_cosine(int(row.name[1:]), row.mass, row.years, row.trial, trials, master)
            np.testing.assert_allclose(np.cos(np.radians(row.incl)), ci, atol=1e-12)
    same = rows[rows.epoch == 'fixed']
    for field in ('cls', 'open', 'fm_lo', 'fm_hi', 'period', 'used'):
        assert same['fixed_' + field].equals(same['adaptive_' + field])


def report(rows):
    print('Cases by selected epoch')
    print(pd.crosstab(rows.epoch, rows.method))
    for policy in ('base', 'fixed', 'adaptive'):
        c = rows[policy + '_cls']
        print(policy, 'candidate / possible / total')
        print(pd.DataFrame(dict(mass=rows.mass.fillna(0), years=rows.years.fillna(0),
              candidate=c.eq('candidate'), possible=c.eq('possible'), total=1))
              .groupby(['mass', 'years']).sum())
        pos = rows[rows.mass >= 5]
        close = (pos[policy + '_period'] / (365.25 * pos.years) - 1).abs() <= .2
        covered = (pos[policy + '_fm_lo'] <= pos.fm) & (pos.fm <= pos[policy + '_fm_hi'])
        print('heavy: candidates, closed, best within 20%, fm covered',
              pos[policy + '_cls'].eq('candidate').sum(), (~pos[policy + '_open']).sum(),
              close.sum(), covered.sum())
        if policy != 'base':
            print('clipped archival positions', (~rows[policy + '_used']).sum())
    rng = np.random.default_rng(12345)
    for label, d in [('heavy', rows[rows.mass >= 5]), ('negative', rows[~(rows.mass >= 5)])]:
        for other in ('base', 'fixed'):
            diff = d.adaptive_cls.eq('candidate').astype(int) - d[other + '_cls'].eq('candidate').astype(int)
            fields = diff.groupby(d.name).mean().to_numpy()
            boot = rng.choice(fields, (20000, len(fields))).mean(axis=1)
            print(label, 'adaptive minus', other, 'gains/losses', (diff > 0).sum(), (diff < 0).sum(),
                  'difference and field bootstrap 95% interval in percentage points',
                  np.round(100 * np.r_[diff.mean(), np.quantile(boot, [.025, .975])], 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path')
    parser.add_argument('--seed', type=int, default=261205617)
    parser.add_argument('--trials', type=int, default=4)
    args = parser.parse_args()
    data = pd.read_csv(args.path)
    validate(data, args.seed, args.trials)
    report(data)
