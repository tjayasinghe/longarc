# Where Longarc can improve on the BH27 analysis

**Recommendation.** Implement a common way to rank archival images, timing observations and new spectra by how often they resolve competing mass solutions in simulated refits. Start with the three 2008 CFHT images for BH27. For a survey, target the oldest *useful* positions of each ambiguous system. The same date has very different value for different orbital phases.

The author [withdrew the preprint on December 7](https://arxiv.org/abs/2612.05617). All comparisons below use [v1, especially Tables 2–3 and §§3.3–3.5](https://arxiv.org/pdf/2612.05617v1). These are provisional reference values. Agreement does not establish the true orbit. The paper focuses on one object and gives no survey completeness benchmark.

## What the package already earns

Longarc uses a separable astrometric fit, deblends survey images, checks control stars and profiles both radial-velocity nodes. That combination is worth retaining. The [local data](tables/results.csv) give a BH27 image period of 6004 d, versus 5705 d with [catalogue positions](tables/results_catalogue.csv). The current image fit uses 114 Gaia transits and 337 ground positions after clipping, compared with 114 and 3,538 in v1. The local mass function is 6.85 solar masses. This is distinct from the companion mass, which also depends on primary mass and light fraction.

I reconstructed the cached fit including exclusions, error inflation and survey offsets and checked its chi-squared against the saved value. Profiling over phase and eccentricity and solving all linear parameters gives **5959–6050 d at Δχ² = 1**. The wider 5880–6126 d scan range uses Δχ² = 9. Dividing its width by six gives only an approximation. The README's Gaia-only 8519 d also differs from the current cache, whose minimum hits the 20,000 d scan ceiling. V1's Gaia-only 8470 d comes from a bounded posterior. The robust common result is an open period.

## BH27 precision experiment

I linearized the sky orbit at the local optimum and retained the full parameter covariance, including proper motion, parallax, refraction and survey offsets. The table gives local one-standard-deviation forecasts. The first row is a reference from a different inference procedure. All additions are hypothetical and the uncertainties assume the stated calibration. No new images were acquired.

| Data or design | Period error, d | Mass-function error, solar masses |
|---|---:|---:|
| V1 Gaia + ground astrometry | 28 | 0.240 |
| Current Longarc, local curvature | 44.7 | 0.312 |
| Add CFHT 2008 at 2.9 mas per coordinate | 33.5 | 0.255 |
| CFHT + one mid-2027 position at 5 mas | 30.5 | 0.240 |
| CFHT + one mid-2027 position at 3 mas | 28.4 | 0.229 |
| CFHT + one mid-2027 position at 2 mas | **26.8** | **0.220** |
| CFHT + 2027 and 2029, each 2 mas random with 3.5 mas shared | **25.4** | **0.234** |

The single-visit 2 mas requirement includes the frame tie. The two-visit calculation assumes the same reference-frame offset in both visits, independent in east and north. Errors shared with existing surveys could erase the small gain over v1. New epochs would improve the data budget. To establish an algorithmic advantage, compare methods on identical exposures, check coverage in injections, and predict omitted dates before unblinding.

**First implementation.** Retrieve CFHT program 08AF25, three 240 s r images from 2008 May 11. [V1 Appendix A](https://arxiv.org/pdf/2612.05617v1#page=16) reports large residuals with a linear mapping. Extend the frame fit with quadratic distortion terms selected on held-out stars. Combine the three measurements with shared reference errors. The reported 2.9 mas is a target for the combined epoch, with no further division by √3. Test predictions for CFHT before fitting it. Next, replace the diagonal seasonal approximation in [frames.py](../src/longarc/frames.py#L190) with one latent offset per season and coordinate, Gaussian priors from controls and a low-rank covariance solve. The existing approximation preserves a mean's floor for equal errors but also suppresses within-season differences. Compare calibration on withheld stars and seasons.

## Timing that adds information

The [exposure selector](../src/longarc/archives.py#L197) ranks seeing across bands within month-sized bins. For BH27, **19 g, 220 r and 61 i** images survive the 300-image budget, from eligible pools of 1,449, 1,647 and 173 respectively. I tested differential photometry using the cached scene fluxes and robust ensemble zero points. Only 17 g observations passed the pilot cuts. At the v1 spin period of 1301.576 s, the r-band fitted semi-amplitudes were 0.42% without correction and 0.47% or 0.55% for the two nodes, against 3.16% scatter over 216 exposures. This fixed-frequency check gives no convincing recovery. The local orbit may shift the best frequency, and the pilot does not calibrate significance.

1. **Separate the photometric and astrometric selections.** Test a low-cost full light curve first. If remeasuring pixels, compare the current budget against 150 g and 150 r exposures balanced in time, ranked by predicted flux precision and contamination. Validate both the spin recovery and any loss of astrometric leverage. Keep mid-exposure barycentric TDB times and integrate over long exposures.
2. **Fit the orbit and clock jointly across modes.** Reuse [line_of_sight](../src/longarc/joint.py) for the delay in seconds, ±499.005 (CX + HY) / parallax. Its derivative gives the velocity after unit conversion. Search both signs with a common sign for timing and velocities. Fit the phase at emission time, with profiled band-specific harmonic coefficients. Use the full light curve for the final likelihood. [Hey et al.](https://arxiv.org/abs/2003.02379) provide a forward-model precedent. V1 already used an unbinned two-harmonic cross-check with shared half-season offsets.
3. **Distinguish a changing pulse shape from a delay.** A time shift changes harmonic phases in proportion to harmonic number. Use the phase of harmonic two minus twice that of harmonic one, and inter-band phase differences, as diagnostics for waveform evolution. Fit these through flux coefficients when harmonics are weak. Allow slow changes in amplitude and relative phase, compare with a spin derivative, and retain a common jitter term. A common intrinsic phase drift can mimic an orbit. Withhold whole seasons and test both nodes against a no-delay clock after the same frequency search.

The danger is forcing agreement. V1 found an unbinned delay scale of 0.94 ± 0.02 relative to astrometry. With CFHT and 22 hypothetical independent half-year delays at 30 s precision, allowing quadratic spin drift, I forecast 27.9 d if the scale is fixed and **30.7 d if it floats**. At 80 s with free scale that becomes 32.9 d. These are idealized sensitivities. Treat the free-scale fit as a check on spot evolution, dilution and timing systematics before imposing the dark-companion relation.

## Survey recovery and validation

I regrouped the [injection table](tables/injection_tests.csv) by observing plan. Each entry counts 5 and 10 solar-mass injections passing the candidate threshold, with 24 cases per period. The three columns reuse the same stars and orbits. The follow-up plan includes Gaia-like velocities.

| Period | Positions | Add Gaia-like velocities | Also add three annual 1 km/s spectra |
|---|---:|---:|---:|
| 10 years | 16 | 17 | 20 |
| 20 years | 10 | 11 | 17 |
| 30 years | 2 | 1 | 7 |
| Total out of 72 | 28 | 29 | 44 |

**A calibration problem.** [cmd_inject](../src/longarc/cli.py#L183) uses a field index local to each shard. Twelve fields have only five distinct eccentricity and inclination pairs per mass and period. All 24 heavy 30-year injections have |cos i| below 0.5. I replayed each original orbit and then increased |cos i| by 0.5, preserving sign, phase, orientation angles, eccentricity, mass, scale and noise. All 24 original classes reproduced. Both groups had 2/24 candidates, both in the same field, and 24/24 open periods. The inclination imbalance alone does not explain the weak performance in these trials.

**One extra position changed the mass decision.** In a separate replay with the original inclinations, adding one simulated two-coordinate position at epoch 2000.45 with 5 mas total error per coordinate raised candidate recovery from **2/24 to 8/24**. The two previous candidates survived and six more passed across five additional fields. Best periods within 20% of truth rose from 3 to 6. All 24 period ranges still reached the grid ceiling. The early position helped rule out low masses even when it could not determine the period. That is why the proposed scheduler should optimize the mass decision directly.

The [paired trial rows](tables/paired_30yr.csv) come from [this script](../examples/paired_inclinations.py). I propagated each control's catalogue position, proper motion and parallax, added its true injected orbit and drew one Gaussian noise vector per star, shared across masses. The experiment assumes an unbiased independent frame tie and ignores uncertainty in the underlying control trajectory. The 5 mas point is a design target, with no check that such images exist for these stars. The trial has only 12 fields, reused geometries, one noise realization per field and no negative controls for the new epoch. It cannot establish an increase in survey completeness at fixed contamination. The existing three-spectrum simulation yielded 7/24, too close to rank the interventions from these counts.

### Choosing what to measure

The current [forecast](../src/longarc/forecast.py#L36) counts separable pairs of saved grid solutions. In the [forecast table](tables/forecast.csv), source 98824865314231040 scores 98.3% from 300 heavy rows and **one** light row. These rows omit conditional uncertainty in the linear fit. This fraction is a fragile basis for allocating spectra. It has no interpretation as a probability of deciding the case.

* Fit constrained light and heavy alternatives on both sides of the mass-function threshold, retain separate period modes and both nodes, and propagate conditional linear uncertainties. For open periods, repeat with wider period bounds. Test sensitivity to companion flux and primary mass before interpreting a candidate.
* For each feasible archival epoch or future visit, generate mock measurements under both families with realistic shared offsets. Shortlist dates with a fast covariance update. Refit the competing families for the finalists, including a no-orbit or blend alternative. Rank by the lower of the two class-specific correct decision rates per cost at a fixed false-positive rate. Replan after each observation. For faint spectra, evaluate the saved per-transit velocity likelihoods directly near surviving modes, marginalize the systemic velocity and fit an outlier mixture. Benchmark against the current Gaussian summaries and post-fit curve check.
* Seed by stable source ID, trial and scenario, independently of shard order. Pair the same orbits and noise across methods. Stratify in cos i, phase, eccentricity, distance and crowding. Inject ordinary luminous binaries, near-threshold companions, blends and nulls into the selection and measurement stages. [Current injections](../src/longarc/pipeline.py#L624) start after measurement, so they cannot test losses from source selection, deblending or misidentification. Hold out whole fields and bootstrap fields, not rows.
* Report recovery at matched contamination and cost, the fraction of closed periods, interval coverage **and width**, and held-out predictive error. A huge interval can contain the truth while offering little decision value. Treat the 1 solar-mass mass-function cut as a screening rule. Spectroscopy and companion-light limits are needed for interpretation.

## Reproduction

Run from the repository root with the local December cache and Longarc installed. The cache is ignored by Git. The scripts read it without changing the production pipeline. The first checks the reconstructed fit before printing the forecasts. The second runs four workers.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python examples/bh27_design.py
python examples/paired_inclinations.py
python -m pytest -q -p no:cacheprovider
```
