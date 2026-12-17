# Archival search across the December shortlist

**All 17 targets gained astrometry. No new object passed the candidate threshold.** The search retained
620 additional positions, including the previously measured CFHT night for BH27. The [comparison](tables/expanded/comparison.csv)
uses the original 17 saved fits as the baseline. Thirteen targets have radial velocities in both runs.

| Final class | Original | Expanded |
|---|---:|---:|
| Candidate | 3 | 3 |
| Possible | 4 | 5 |
| Unresolved | 8 | 7 |
| Ordinary | 2 | 2 |

The same 12 targets still have allowed periods extending to the search limit. All fits use the original
1,000–20,000 day interval except for the separate sensitivity tests below. The reported ranges span sampled
solutions within Δχ² of 9. A mass function is in solar masses and differs from the companion mass.
Classification requires an orbit improvement of at least 50 in χ². A candidate has a minimum allowed mass
function of at least 1. A possible has a best value of at least 1.7 while the minimum falls below 1.

## Which targets merit attention?

- **981243385385638656** was the only class change. With 30 PTF positions, 2MASS and URAT1, its joint
  best mass function rose from 0.226 to 2.234. Its allowed range still spans 0.158–40.52. Removing PTF
  returns it to unresolved at 0.213. Removing 2MASS or URAT1 individually leaves it possible. Increasing
  the grid from 60 periods and 30 phases to 100 and 48 preserved the change. Widening the search to
  50,000 days moved the best period from the old upper boundary to the new one. The lower mass function
  remained 0.159. PTF needed 1.24× error inflation. Prioritize an independent early position or precise
  velocities before interpreting the long-period solution. See [joint sensitivity tests](tables/expanded/sensitivity.csv).
- **BH27** gained eight positions. Its allowed period narrowed from 5,880–6,126 to 5,854–6,047 days.
  The mass function spans 6.32–8.03. A comparably bright neighbour within six arcseconds remains a concern.
- **BH6** gained three catalogue positions. Its period range changed little at 2,571–2,842 days,
  with a mass function of 7.46–10.55. Both BH27 and BH6 kept candidate status in every single-survey omission.
- **242038621364388736** remains a weak candidate. Its period is open and its joint eccentricity is 0.916.
  The astrometric class becomes ordinary without ZTF. A close neighbour, poor ZTF point-source fit and
  2.13× Gaia error inflation raise blend concerns. The velocities are inconclusive. A URAT1 association
  2.2 arcseconds from the predicted target initially distorted clipping. Applying the configured 1.2
  arcsecond target radius to mean catalogues removed it before fitting. All 310 original positions
  and a single 2MASS position survived in the final run.

The [89 leave-one-survey-out fits](tables/expanded/vetting.csv) test astrometry alone. Nine changed the
astrometric class, including one case where a single SDSS position mattered. Check the individual
`no_*_class` columns because the usual text warnings omit small surveys. The separate sensitivity tests
repeat the velocity fit too. [Full results](tables/expanded/results.csv) include the velocity checks.

## Survey priorities

| Survey | Fields with data in cone | Fields retained | Tied | Passed error cut | Retained | Ranked first |
|---|---:|---:|---:|---:|---:|---:|
| 2MASS | 17 | 15 | 16 | 15 | 15 | 8 |
| UCAC4 | 17 | 11 | 12 | 11 | 11 | 4 |
| URAT1 | 13 | 11 | 12 | 12 | 11 | 3 |
| PTF/iPTF | 10 | 9 | 621 | 569 | 564 | 1 |
| CFHT MegaPrime r | 4 | 1 | 1 | 1 | 1 | 1 |
| NOIRLab NSC DR2 | 13 | 4 | 18 | 18 | 18 | 0 |

**Start with 2MASS and UCAC4 for long time coverage, then PTF for repeat observations.** The first two
supplied the highest-scoring individual position for 12 of 17 targets. PTF supplied most of the measurements
and drove the only classification change. URAT1 offers useful precision where the target is isolated.
NSC and CFHT had precise positions in a few fields. The CFHT search covered calibrated r-band images only.
Of 24 additional frames across eight nights, 12 failed the airmass cut, seven lacked suitable detector
coverage and five failed the target measurement, including three saturated images. BH27 reused three
accepted frames as one 5.26 mas nightly position.

[Survey totals](tables/expanded/surveys.csv) and [per-target coverage](tables/expanded/coverage.csv) separate
field availability from actual target measurements. The best single epoch per survey was ranked against
the original allowed astrometric solutions before fitting the additions. For two mass families the score
measures separation in units of predicted uncertainty. With only one family it measures predictive dispersion.
Compare scores within a target only. Ranking used equal per-position costs after retrieval. The CFHT discovery
step separately accounted for exposure count. All usable measurements entered the scan, including lower
ranked ones. Individual scores do not measure the collective value of many visits.

The pipeline ties local reference stars to Gaia, applies the usual 100 mas raw error cut, calibrates errors
with control stars where available, and clips ground outliers at four sigma. PTF and NSC have 3.5 mas
shared survey offset priors and 2 mas default seasonal floors. Repeated visits can share errors. Catalogue
means have zero parallax factors in both ranking and fitting. UCAC4 positions are propagated to reported
mean epochs with catalogue proper motion. These are approximate summaries over time, particularly the
1978.63 mean epoch for 4125311144315240448. They can smooth orbital motion. This is a selected sample,
so the counts do not estimate discovery efficiency or a false-positive rate.

## Reproduce from the saved December fits

Run from the repository root with the original `work/` cache for
[these 17 targets](../examples/dec2026_candidates.csv), including reduced positions, transits, catalogue
cones, velocity inputs, allowed orbits and results. Keep the saved [BH27 reduction](tables/cfht_bh27/).
The following commands write separate data in `work/expanded/` and tables in `docs/tables/expanded/`.
Use a single BLAS thread per process when running several workers.

```sh
python -m pip install -e ".[archive]"
python examples/fetch_early.py
python examples/fetch_ptf.py
python examples/fetch_nsc.py
python examples/cfht_shortlist.py
python examples/expanded_search.py stage --jobs 4
python examples/expanded_search.py fit --jobs 6
python examples/expanded_search.py vet --jobs 6
python examples/check_expanded.py --jobs 4
```

Inspect [early catalogues](tables/expanded/early_inventory.csv), [PTF](tables/expanded/ptf_inventory.csv),
[NSC](tables/expanded/nsc_inventory.csv), [CFHT nights](tables/expanded/cfht_inventory.csv) and
[CFHT frame diagnostics](tables/expanded/cfht_frames.csv). NSC uses circular cuts inside TAP rectangles.
Two dense fields needed radii of 2 and 1 arcminutes to avoid truncation. All other radii were 4 arcminutes.
Staging verifies original source IDs, measurement counts, best χ² and allowed-orbit minima. A full fit
automatically runs the same consistency checks on the expanded scans. After partial fits with `--only`,
use `python examples/expanded_search.py report` to refresh the combined tables.
