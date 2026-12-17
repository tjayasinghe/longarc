# Adaptive archival astrometry

**An early, well-calibrated position helped considerably. The adaptive date rule and a fixed 2000 position produced similar recovery.** The adaptive rule is useful for prioritizing an uneven archive, but this experiment gives no reason to pay a premium for its first choice over a good fixed epoch.

## Matched results

The [396 trials](tables/archive_benchmark.csv) used the existing Gaia and survey residuals of 12 control stars. Each policy saw the same orbit and starting data. Both archival policies were allowed one additional position. A candidate requires an orbit improvement of at least 50 in χ² and a lower allowed mass function of at least 1 solar mass. This is a screening decision, not proof that the companion is dark.

| Outcome | Existing data | Fixed 2000.45, 5 mas | Adaptive |
|---|---:|---:|---:|
| 20-year heavy companions | 27/96 | 54/96 | 55/96 |
| 30-year heavy companions | 12/96 | 32/96 | 32/96 |
| All heavy companions | 39/192 (20.3%) | 86/192 (44.8%) | 87/192 (45.3%) |
| False candidates, no orbit added | 0/12 | 0/12 | 0/12 |
| False candidates, 0.6 solar masses | 0/96 | 0/96 | 0/96 |
| False candidates, 1.9 solar masses | 0/96 | 0/96 | 1/96 |
| Heavy cases with a bounded period | 2/192 | 31/192 | 28/192 |
| Heavy cases with best period within 20% | 31/192 | 72/192 | 71/192 |
| True heavy mass function inside scan range | 191/192 | 189/192 | 190/192 |

Adaptive gained 48 heavy cases over baseline and lost none. Against fixed it gained five and lost four. Resampling all trials within each of 12 fields as a block, 20,000 bootstrap draws gave a 95% interval of **−1.56 to +2.60 percentage points** for adaptive minus fixed recovery. The interval against the baseline was +16.15 to +33.33 points. With few fields the interval is exploratory. The lighter injections and nulls yielded 60 adaptive “possible” labels in addition to the one false candidate. Treating “possible” as a discovery would be costly.

**False positive.** Control c3394406357331970048, mass 1.9, period 30, trial 2 had a true mass function of 0.816. The adaptive fallback selected 2008.45. The new fit had an open period and a lower limit of 1.54. I repeated the scan with 120 periods, 60 phases, 25 eccentricities through 0.9, 1,600 cloud samples and 240 profiling iterations. It still passed, with the optimum at the eccentricity ceiling of 0.949 and an open period. Even at the true period, eccentricity and phase, the profiled χ² exceeded the minimum by 11.33, outside the allowance of 9. The refit CSV now flags open fits with e ≥ 0.9 for review. This warning does not change the counted classifications.

### Experimental design

* Each control has one unmodified baseline, plus four orientations per combination of 20 or 30 years and 0.6, 1.9, 5 or 10 solar masses. The primary has one solar mass. The two lighter cases fall below the mass-function cut. The injected model assumes a dark companion. These controls do not cover blended images, luminous secondaries or source-selection losses.
* The [sampling code](../src/longarc/inject.py) hashes full source IDs, mass, period, trial and master seed. It uses independent streams for inclination, orbital parameters, fit initialization, and noise. All four equal-width strata of |cos i| occur once in each cell, with two signs of each kind. Eccentricity is uniform from 0 to 0.6. Repeated RV plans share the underlying orbit.
* The [five hypothetical epochs](../examples/archive_epochs.csv) span 1995.45 to 2012.45 and 3–10 mas per coordinate at equal cost. The ranker sees only the baseline fit and metadata. Only after selection do we propagate the control's catalogue proper motion and parallax, add the injected orbit and independent Gaussian error per coordinate. Both policies use the same standard normal deviates scaled to their quoted precision. The fixed and adaptive choices coincide 165 times. All 396 simulated additional positions per policy survived clipping.
* This experiment uses normal production scans, with fresh clipping and inflation in each arm. It compares the fast default ranking against a fixed date. Optional full replay ranking is a separate, more expensive feature and was smoke-tested only. The experiment assumes the positions exist, treats the underlying control trajectory as known and omits correlated archival calibration errors. The sample covers more orientations than the December benchmark but reuses its fields.

## Real CFHT measurement of BH27

The [planning table](tables/archive_rankings.csv) ranks the hypothetical 2008.45 position first for BH27. All saved rows are heavy, so it uses predictive dispersion. A separate [Canadian Astronomy Data Centre TAP search](https://www1.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/en/doc/tap/) found one r-band night with three calibrated [MegaPrime cutouts](https://cadc.hia.nrc.ca/en/doc/data/), products 988139p, 988151p and 988163p. The original [v1 paper, Appendix A](https://arxiv.org/pdf/2612.05617v1#page=16) also used this night. It is a check against a known observation. The [preprint was withdrawn](https://arxiv.org/abs/2612.05617).

The [CFHT example](../examples/cfht_archive.py) uses the existing scene fitter, Gaia reference stars and a quadratic detector-to-sky transformation. On 28–29 held-out check stars per exposure the median radial error divided by √(2 ln 2) fell from 107–121 mas with an affine transform to 3.86–5.20 mas with quadratic terms. These are [per-image diagnostics](tables/cfht_bh27/frames.csv). The three frames share reference stars. We use one [nightly position](tables/cfht_bh27/positions.csv) with a [5.26 mas error](tables/cfht_bh27/epochs.csv) per coordinate, combining the larger of the median check-star scale, target centroid error and frame scatter with a 3.5 mas survey allowance in quadrature. This provisional error model has not been calibrated across other fields. The example accepts only low-airmass r images and leaves residual colour effects in the error budget.

| BH27 astrometric result | Before | With CFHT |
|---|---:|---:|
| Best period in days | 6004.4 | 5952.3 |
| Allowed period range at Δχ² < 9 | 5880–6126 | 5860–6052 |
| Mass function in solar masses | 6.85 | 7.15 |
| Allowed mass-function range | 5.95–7.82 | 6.31–8.03 |

The [refit](tables/cfht_bh27/refit.csv) retained the position. Period range width fell by 22%. In a [local Δχ² = 1 sensitivity check](tables/cfht_bh27/profile.csv) with prior clipping and weights frozen, the new interval was 5915–5990 d. Raising the CFHT error to 8 or 12 mas moved the best period to 5972 or 5987 d. These results do not establish better precision than v1's 5945 ± 28 d.

## How the scheduler works

At each representative period, eccentricity and phase, [the ranker](../src/longarc/adaptive.py) solves for absolute east and north positions including proper motion and parallax. It projects the full conditional linear covariance through the sky model. Old survey and refraction coefficients affect the covariance but are absent from the new independently calibrated position. The score is the lower quartile of squared cross-family separations weighted by the inverse sum of both prediction covariances and the new measurement covariance, divided by cost. The fast pass uses up to 24 grid rows per family spread in period order.

The heavy/light split uses nominal fitted mass functions. Conditional errors can span the boundary even with all nominal fits on one side. In 100 cases only one family was represented. The fallback then ranks total predictive variance relative to measurement variance and cost. The score is neither a posterior probability nor comparable across the two methods.

With `--replays N`, [the command](../src/longarc/archive_plan.py) draws N representative grid rows per family, adds paired mock measurement noise and fully rescans the finalists. It ranks them by the smaller fraction of correct decisions across families divided by cost. Heavy requires candidate status, light requires an upper mass-function limit below 1. A clipped position earns no success. Supplying measurements triggers a fresh fit and ranking of the unused epochs. Only astrometric data enter this command.

## Reproduction

See [README](../README.md#adaptive-archival-astrometry) for archive retrieval and refits. These tests use the local December cache, excluded from Git. The benchmark creates a new output file and refuses to overwrite one.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python examples/archive_benchmark.py --jobs 12 --out archive_benchmark.csv
python examples/check_archive_benchmark.py archive_benchmark.csv
python -m pytest -q -p no:cacheprovider
```
