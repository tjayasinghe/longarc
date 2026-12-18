# longarc

Long-arc astrometric orbits: Gaia DR4 epoch astrometry joined with positions from ground-based surveys
(Pan-STARRS1, SDSS, ZTF) and with radial velocities, for binaries whose periods are longer than the 5.5 years
that DR4 covers.

Gaia alone leaves such orbits open: many periods fit, and with them many companion masses. Survey positions
from 2000 to 2026 are a hundred times less precise but span four to five times longer, and that is often
enough to pin the period. The method follows El-Badry, "A magnetic white dwarf merger product orbiting the
nearest known black hole" ([arXiv:2612.05617](https://arxiv.org/abs/2612.05617)), which did this for one
star, Gaia BH27. This package does it for a list.

Three things go beyond the paper:

- **Radial velocities in the same fit** (`longarc rv`). For a dark companion the astrometric orbit fixes the
  velocity curve of the visible star up to its sign and a constant, so every velocity constrains the same
  parameters as the positions. Gaia DR4 RVS transit spectra are measured with
  [albireo](https://github.com/tjayasinghe/albireo); LAMOST, APOGEE, BOSS, SEGUE, GALAH, RAVE and Gaia-ESO
  visits are fetched from the archives; your own spectra go in a small CSV. The paper used no velocities.
- **Positions measured on the images for every survey, ZTF included** (`longarc images`). The star and its
  neighbours are fitted together on the Pan-STARRS1, SDSS and ZTF images, with neighbours held where Gaia
  puts them. The paper did this for Pan-STARRS1, SDSS, DECam and CFHT and used catalogue positions for ZTF.
  Without `--images` the catalogue positions are used, as before.
- **A forecast of what a new spectrum would decide** (`longarc forecast`): the velocity change that the heavy
  and the light allowed orbits of each star predict, today and one and two years on.

See "What to trust" below for what has been checked and what has not.

## Install

```
pip install -e .                  # numpy, scipy, pandas, astropy
pip install -e .[mcmc,test]       # adds emcee and pytest
pip install -e .[rv,plots]        # adds albireo (Gaia RVS transit velocities) and matplotlib (figures)
```

Python 3.10 or later. No compiled code. albireo is installed from GitHub and brings JAX; it is needed only
for `longarc rv` on Gaia RVS spectra. Survey velocities, your own velocities and the joint fit work without it.

## Run a search

```
longarc catalog --out catalogue                      # extract long-period solutions from Gaia DR4 (minutes)
longarc select --acc catalogue/acc.csv --orb catalogue/orb.csv --out targets.csv
longarc run targets.csv --workdir work --jobs 3      # download, tie frames, scan; safe to stop and restart
longarc topup targets.csv --workdir work             # fetch ZTF exposures that a busy server refused; marks those targets to redo
longarc summarize targets.csv --workdir work --out results.csv
longarc vet targets.csv --workdir work --out vetting.csv            # candidates again without each survey, with warning flags
longarc inject targets.csv --workdir work --out injection_tests.csv   # how often is a black hole recovered?
longarc mcmc s4557629495620225792 targets.csv --workdir work           # posterior for one closed orbit
```

Any CSV with `source_id`, `ra` and `dec` columns works as a target list.

For the stars worth a closer look (a short list: this is slower and downloads images):

```
longarc rv shortlist.csv --workdir work                              # Gaia RVS transits and survey velocities
longarc images shortlist.csv --workdir work --surveys ps1 sdss ztf   # download images, measure every star on them
longarc run shortlist.csv --workdir work --no-download --force --images ps1 sdss ztf
longarc vet shortlist.csv --workdir work --out vetting.csv --images ps1 sdss ztf
longarc forecast shortlist.csv --workdir work --out forecast.csv     # what would a spectrum now decide?
longarc plot shortlist.csv --workdir work --out figures              # one orbit figure per star
```

`run` uses velocities wherever `longarc rv` has fetched them (`--no-rv` leaves them out) and image positions
only for the surveys named after `--images`. New spectra of your own go in `work/<name>_rv_user.csv` with
columns `bjd` (or `t` in Julian years), `rv`, `sig` in km/s and optionally `inst`; run `longarc rv` again to
merge them. `--only NAME ...` restricts `run`, `images` and `plot` to some targets.

Options for `download`, `run` and `topup`:

- `--extra ptf tmass urat1 ucac4 nsc` adds optional surveys to the fit (see "Optional surveys" below).
- `--gp` removes a smooth turbulence field from each exposure with a Gaussian process, after the linear tie.
- `--irsa-connections N` caps the ZTF catalogue downloads open at once, over all targets (default 6).

Options for `run`, `vet`, `mcmc` and `plot`:

- `--images ps1 sdss ztf` uses positions measured on the images for those surveys where `longarc images` has
  made them.
- `--no-rv` leaves velocities out of the fit; `--no-season-floor` drops the error shared by a season's exposures.

One step of the paper was tried and left off: an offset linear in Gaia colour fitted to the reference stars
of each ZTF exposure (`Config.colour_terms = ("ztf",)`). On five fields it did not lower the scatter of the
control stars, and for blue targets, far from the colours of their reference stars, it raised the error of
an exposure from about 30 to 50 mas. The refraction term per band that the orbit fit already carries does the
same job with one number per band.

### Adaptive archival astrometry

After a scan, rank independent archival positions for each target. The [worked example and benchmark](docs/archive_experiment.md)
include a real CFHT measurement of BH27 and a matched test with negative controls.
The [17-target archival rerun](docs/expanded_search.md) compares six additional surveys, reports
which positions survived calibration and clipping, and checks the results by removing one survey at a time.

```
longarc archive examples/dec2026_candidates.csv --epochs examples/archive_epochs.csv --out ranked.csv
longarc archive examples/dec2026_candidates.csv --epochs examples/archive_epochs.csv --only s133852831875492992 --finalists 2 --replays 4 --out replay.csv
python examples/cfht_archive.py examples/dec2026_candidates.csv bh27 --outdir cfht --measure-top
longarc archive examples/dec2026_candidates.csv --epochs cfht/epochs.csv --measurements cfht/positions.csv --refit-out refit.csv --out remaining.csv
```

The example epoch list is hypothetical. Supply an availability table with one row per independent position,
columns `id,t,sig` (identifier, Julian year, total uncertainty per coordinate in mas), optional positive
relative `cost` and optional `name` for target-specific lists. Use `name,id,x,y` for measured offsets, east
and north in mas relative to the Gaia transit file's ra0 and dec0. Include proper motion and parallax in those
offsets. Correct distortion and refraction before ingestion and include frame errors in `sig`. Combine
correlated images first. Do not supply an exposure that already contributed to the original scan.

The command checks the cached astrometric fit, propagates the covariance of its linear parameters and ranks
dates by how far apart the heavy and light solutions lie relative to uncertainty and cost. For one family it
uses predictive dispersion. Scores are local to each target. Optional replays simulate both families and run
two full scans per trial per finalist. Supplying measurements refits the astrometry, reports clipped
measurements and reranks the remaining dates. These commands leave the original scans untouched.

`longarc inject` accepts `--seed` and `--trials`. The seed depends on the exact control-star ID, mass, period,
trial and master seed. Each mass and period samples one point per stratum of absolute cos(inclination)
with balanced signs for even trial counts. Plans share the orbit and each star has one null per plan.

### Parallel runs

Every step writes its output beside its input and skips work that is already done, so a run can be stopped
and started again. There are two ways to spread it out, and they combine:

- `--jobs N` handles N targets at once on one machine. Downloads dominate, so N can exceed the number of
  cores. The Gaia archive and MAST have been happy with 3.
- `--shard i/n` restricts a call to the i-th of n disjoint shares of the list. Give n machines, or n batch
  jobs, the same list with `--shard 1/n` ... `--shard n/n`, then copy the work folders together and run
  `summarize`.

Network: `gea.esac.esa.int` (Gaia archive), `catalogs.mast.stsci.edu` (Pan-STARRS1), `irsa.ipac.caltech.edu`
(ZTF, PTF). No accounts are needed. Expect roughly 270 MB of downloads and 15 MB kept on disk per target,
nearly all of it the 300 ZTF exposure catalogues (about 0.9 MB each, of which the 5.7 arcmin around the
target is kept).

**ZTF is the bottleneck, and IRSA throttles.** In the first search, 15 connections ran at about 8 files per
second for an hour, after which the server answered a growing share of requests with 503 and slowed to about
2 files per second. A refused exposure used to be dropped without notice, which cost 29 targets 10 to 35 per
cent of their ZTF epochs. Now a busy answer is retried with growing waits (1 to 30 s, 7 tries), `dl.json`
records `ztf_refused` and `ztf_missing`, and `longarc topup` fetches what is absent. Budget about 2 to 3
minutes per target for ZTF at a rate IRSA tolerates over hours, keep `--irsa-connections` times the number
of machines sharing an address low, and prefer `--shard` over machines with different addresses to more
connections from one.

## What it does

1. **Targets** (`catalog.py`). Acceleration solutions with a measured change of acceleration, and long-period
   orbital solutions, from the DR4 binary-star tables. For an acceleration g changing at rate j, a circular
   face-on orbit has period 2 pi g / j and size g^3 / j^2; these are rough proxies used only to rank.
2. **Downloads** (`archives.py`). Gaia epoch astrometry of the target; Gaia sources within 5.5 arcmin as
   reference stars; SDSS, Pan-STARRS1 single-epoch detections and up to 300 ZTF exposure catalogues.
3. **Gaia transits** (`gaia_epoch.py`). One along-scan offset per transit from the per-CCD values.
4. **Frame tie** (`frames.py`). Each survey exposure is tied to Gaia with a six-parameter linear transform
   fitted to reference stars (RUWE < 1.4, 13.5 < G < 19.5, weighted towards the target, four passes of
   3-sigma clipping). Control stars as bright as the target are held out to check the errors: their scatter
   sets the error scale of a survey, and the scatter of their seasonal means sets an error that all exposures
   of a season share (the seasonal floor; 2 mas is assumed for ZTF where the control stars are too faint to
   measure it, 2.7 mas for Pan-STARRS1 with its bands taken together). Without the floor, 300 ZTF exposures
   count as 300 independent positions, which they are not. The tie removes what the stars of an exposure
   share; what is particular to one star and the same in all its exposures stays. Over 17 fields the mean
   position of a control star in Pan-STARRS1 or ZTF was off its Gaia prediction by 3.5 mas per coordinate
   beyond its error of 2 to 3 mas (`frames.offset_floor`), so the orbit fit gives the target one free offset
   per survey with a prior of that width (the field's own control stars replace 3.5 mas where they overrule
   it at two sigma).
5. **Orbit model** (`orbit.py`). Period, eccentricity and phase are the only non-linear parameters; position,
   proper motion, parallax, the Thiele-Innes constants, a refraction term per band and the offset of each
   survey are solved linearly.
6. **Period scan** (`periodscan.py`). Chi-squared on a grid of the three non-linear parameters, refined near
   the minimum. Every point within 9 of the best chi-squared is "allowed". The scan reports the allowed
   range of period and of the astrometric mass function (a0 / parallax)^3 / P^2. Before the full scan,
   ground epochs more than 4 sigma from a first fit are removed, and the errors of a data set whose scatter
   the best orbit does not explain (chance below 1 per cent) are raised to match (`set_inflation`): Gaia
   against its own best orbit, each survey against the joint one. The factors are in the result
   (`inflation`) and `vet` lists them.
7. **Classes** (`periodscan.classify`). `candidate`: lowest allowed mass function at least 1 Msun.
   `possible`: only the best fit is at least 1.7 Msun. `unresolved`: below that, but the period is open.
   `ordinary`: below that with a bounded period. `no orbit`: no significant orbit, or too few positions to
   tell (fewer than 10 astrometric values beyond the fit's free parameters, 12 for Gaia alone; the result's
   `errors` then say so).
8. **Masses** (`masses.py`). Companion mass from the mass function for a dark companion; M-dwarf primary
   masses from Mann et al. (2019, [doi:10.3847/1538-4357/aaf3bc](https://doi.org/10.3847/1538-4357/aaf3bc)).
9. **Injection tests** (`inject.py`). Black-hole orbits added to the real data of single stars near the
   targets, to measure how often the search recovers them and whether the truth lies inside the allowed
   ranges; with `--rv gaia followup` the matching velocities are injected too.
10. **Velocities** (`rvdata.py`, `joint.py`). See "Radial velocities" below.
11. **Image positions** (`imaging.py`). See "Positions from the images" below.
12. **Forecast and figures** (`forecast.py`, `plots.py`).

All tunable numbers are in `config.py`.

### Radial velocities

An astrometric orbit of a dark companion already contains the velocity curve of the visible star. With the
Thiele-Innes constants A, B, F, G in mas, the line-of-sight pair is

```
H + iC = +/- sqrt( ((A+G) + i(B-F)) * ((A-G) - i(B+F)) )
v(t)   = gamma + 4.7405 km/s * (C dX/dt + H dY/dt) / parallax
```

with X, Y the usual elliptical rectangular coordinates and time in years. Only the sign (which node is the
ascending one) and the systemic velocity gamma are new. `JointModel` (`joint.py`) therefore fits positions and
velocities with the same parameters: the astrometric chi-squared reduces exactly to a quadratic in five numbers
(parallax and the four constants), the velocity chi-squared is added, and a damped Gauss-Newton step with an
analytic Jacobian finds the minimum for both signs at every point of the period grid. A scan with velocities
costs two to three times one without.

Where the velocities come from (`rvdata.py`, `longarc rv`):

- **Gaia DR4 RVS transits.** albireo fetches the epoch spectra and returns a chi-squared curve against
  velocity for every transit, for a BOSZ template at the star's temperature. These stars are faint for RVS
  (G_RVS 12.6 to 14.6), so a transit is not reduced to the minimum of its curve: its velocity is the mean and
  its error the standard deviation of exp(-chi2/2), which makes a flat or two-minimum curve wide by itself.
  The curves are kept in `<name>_rvcurves.csv.gz`.
- **Survey visits.** LAMOST DR11 (low and medium resolution), APOGEE and BOSS (SDSS DR19, DR17 as fallback),
  SEGUE, GALAH DR4, RAVE DR6, Gaia-ESO DR5.1, within 2 arcsec. Each archive may fail without stopping the rest.
- **Your own.** `<name>_rv_user.csv`.

What keeps a bad velocity from steering an orbit:

- Each instrument has a zero-point prior (0.5 to 5 km/s, `rvdata.ZERO_POINTS`) that enters the fit as a
  shared error of its velocities, so two surveys that disagree by their known offset are not read as motion.
- A velocity more than 4.5 errors from the best joint orbit is left out (at most a tenth of them) and the scan
  repeated: about one faint RVS transit in a hundred has its deepest minimum at a spurious velocity.
- If the best joint orbit still does not explain the scatter (chi-squared that chance gives less than once in
  a hundred), all velocity errors are raised until it does. `result.json` records both steps.
- The fit assumes a dark companion. `rv_checks` tests that assumption: the predicted curve is multiplied by a
  free factor q and fitted. |q| = 1 is a dark companion, |q| > 1 means the photocentre orbit is smaller than
  the true one (companion light), q = 0 means no motion.
- `rv_gain` is the chi-squared of the best astrometric orbit plus that of a constant velocity, minus the
  chi-squared of the best orbit fitted to both. `rv_verdict` in `results.csv` reads it: `confirms` (gain of 9
  or more: the velocities vary as an allowed orbit predicts), `contradicts` (below -9: no orbit fits positions
  and velocities together), `narrows` (the class or an end of the mass-function range moved), `no decision`.
- The same test is repeated on the transit curves themselves, with no Gaussian summary in between
  (`joint.curve_check`). Curves with several narrow minima gain a chi-squared of ten by chance once the
  systemic velocity is free, so the gain is judged against 400 random reassignments of the predicted
  velocities to the transits (`curve_p`), not against a chi-squared distribution.

`class_final` in `results.csv` is the class from the fit with velocities when there are at least three, and
the astrometric class otherwise; `class_scan` always holds the astrometric one. `fm_final_lo` and
`fm_final_hi` are the allowed mass-function range of that fit, and `dark_heavy_excluded` is true where even
its upper end is below 1 Msun: an open period keeps such a star "unresolved", but no allowed orbit has a
black hole.

`longarc forecast` reads the allowed orbits of each star and gives, for the heavy ones (mass function at
least 1 Msun) and the light ones separately, the range of |v(now) - mean v during Gaia| and of the change
over the next one and two years. Where the two ranges do not overlap, one spectrum with an error of a third
of the gap decides the case, because Gaia's own mean velocity serves as the first epoch. The ranges of many
orbits usually do overlap, so two shares say what a campaign is worth: for three spectra of error `--sigma`
(default 1 km/s) taken now and one and two years on, `detect` is the share of allowed orbits whose velocity
change the three would show at 3 sigma, and `decide` the share of pairs of one heavy and one light orbit
that they would tell apart. Both use only differences between the new spectra, so neither the sign of the
orbit nor the star's mean velocity needs to be known.

### Positions from the images

A catalogue position of a star with a neighbour a few arcseconds away is pulled towards the neighbour, by an
amount that differs between surveys and with the seeing. `longarc images` measures every star on the images
instead (`imaging.py`, after Appendix A.1 of the paper, with changes):

- **Images.** Pan-STARRS1 single-epoch warps (400 arcsec cutouts from MAST), SDSS DR17 frames in r and i for
  the field and the two next to it, ZTF science-image cutouts (480 arcsec, from IRSA with two connections).
  They are downloaded in chunks of 40, measured and deleted; a run can be stopped and started again.
- **Point-spread function.** An elliptical Moffat profile fitted on bright isolated stars of the image and
  then held fixed. A Gaussian does as well for isolated stars but not at ZTF's sampling (control-star scatter
  26 against 32 mas) and not next to a brighter star (bias +1.5 against -62 mas).
- **Scene fit in two passes.** The first pass measures isolated reference stars and corrects the image
  header's astrometry. The second measures every star in a small stamp with a planar background, together
  with every Gaia source whose light reaches the stamp. A neighbour with a Gaia proper motion is held at the
  position Gaia predicts for that date and only its flux is fitted: fitting both positions of a pair as far
  apart as the seeing is degenerate, and Gaia knows where the neighbour is far better than the image does.
- **The same frame tie as for catalogues**, so that what is common to all stars of an exposure cancels.
- **A target that fits the profile badly gets larger errors.** Each epoch carries `chi2_rel`, the target's
  chi-squared over that of stars of its flux in the same image; its position error is multiplied by the square
  root of it, and `vet` flags a survey where the median exceeds 3.

Blend controls test this on every field: single stars with good Gaia astrometry that fail only the crowding
cut are measured exactly as a blended target would be and held out of the tie (`imaging.blend_controls`,
`<name>_blendctrl_<survey>.csv`). In the five fields tried (17 to 150 such stars each), catalogue positions
were pulled towards the neighbour by 13 to 75 mas on average; image positions by -4 to +2 mas, consistent
with zero in every case. What remains: with a neighbour brighter than the star and closer than about
3 arcsec, the mean is still unbiased on ZTF images but the scatter is about 110 mas.

For Gaia BH27 this removes the bias of the catalogue fit: the period goes from 5705 d (5481 to 5942) to
6004 d (5880 to 6126), against 5945 +/- 28 d in the paper. For two of three blend-flagged stars of the
December 2026 short list it settled the case: upper limits of the mass function of 18 and 32 Msun with
catalogue positions became 1.7 and 0.43 Msun. A neighbour need not be bright to matter: one 3.2 mag fainter
at 2.2 arcsec pulled catalogue positions by 13 (Pan-STARRS1) and 19 mas (ZTF).

### Optional surveys

| `--extra` | Source | Epochs | Typical error per epoch | When it helps |
|---|---|---|---|---|
| `ptf` | PTF source catalogues, IRSA TAP (`ptf_sources`) | 2009-2015, public fields only | 30-50 mas | bright stars that saturate in Pan-STARRS1; the only pre-Gaia survey data for them |
| `tmass` | 2MASS point sources, Gaia archive copy | one, 1997-2001 | 40-100 mas | little: one imprecise epoch |
| `ucac4` | UCAC4, Gaia archive copy | one mean epoch near 2000, R < 16 | 20-100 mas | little |
| `urat1` | URAT1, Gaia archive copy | one mean epoch 2012-2015, R < 18.5 | 5-15 mas | little: it falls just before Gaia starts |
| `nsc` | NOIRLab Source Catalog DR2 single-exposure measurements (DECam, Mosaic-3, Bok), Data Lab TAP | 2012-2019 | about 7 mas quoted | untested: the service returned database errors while this was written |

Mean-epoch catalogues enter as one position with no parallax factor. Measured on real targets: adding PTF
moved a G = 13.6 star that had only ZTF epochs from `possible` (mass function 0.98-4.71 Msun) to `ordinary`
(0.31-1.49 Msun); for Gaia BH27, which has 6 usable PTF epochs, the period moved by 9 d. The three bright-star
catalogues together moved periods by 4 to 24 d.

### Gaussian-process frame tie (`--gp`)

After the linear tie, the reference-star residuals of an exposure are modelled as the gradient of a smooth
scalar field (curl-free, as atmospheric turbulence is; Fortino et al. 2021,
[doi:10.3847/1538-3881/ac0722](https://doi.org/10.3847/1538-3881/ac0722)) and the field's value at the target
is removed. Length scale and correlated share are chosen per exposure by marginal likelihood on a grid; an
exposure with fewer than 25 reference stars, or where no field is preferred, keeps the linear tie. On
catalogue positions the gain is small: control-star scatter fell by 0 to 7 per cent for Pan-STARRS1 and ZTF,
rose for PTF, a field was found in a third to two thirds of exposures, and the fitted orbits of BH27 and BH6
moved by less than their errors. It is off by default. The large gains reported for DES came from image-level
centroids with millimagnitude-class astrometric noise; survey catalogue positions of 15th-magnitude stars are
limited by other errors.

## Files in the work folder

Everything for a target is named `<name>_<what>`, where the name is `s<source_id>` unless the list gives one.

| File | Holds |
|---|---|
| `epoch.csv`, `gaia_cone.csv`, `sdss_cone.csv`, `ps1_det.csv`, `ztf_psf.csv.gz` | downloads |
| `dl.json` | what was downloaded, with timings; its presence marks the download as done |
| `ptf_src.csv.gz`, `tmass.csv`, `urat1.csv`, `ucac4.csv`, `nsc_meas.csv.gz`, `dlx.json` | optional surveys (`--extra`) |
| `gaia_transits.csv` | one row per Gaia transit |
| `ground_<survey>.csv`, `ctrl_<survey>.csv` | target offsets per exposure in the Gaia frame; control-star residuals |
| `prep.json` | counts, error scales and time spans from the frame tie |
| `scan.csv`, `scan_gaia.csv`, `scan_rv.csv` | best chi-squared and mass function per period: Gaia with surveys, Gaia alone, and with velocities |
| `allowed.csv`, `allowed_rv.csv` | up to 300 of the allowed solutions with their linear terms and velocity semi-amplitude K, for forecasts |
| `result.json` | best fit, allowed ranges, class, epochs removed as outliers, velocity checks, errors |
| `rv.csv`, `rv.json`, `rvcurves.csv.gz`, `rv_user.csv` | velocities per transit or visit; what was fetched; chi-squared curves of the Gaia RVS transits; your own velocities |
| `rv_fit.csv` | the velocities used, with the model and residual at the best joint orbit |
| `meas_<survey>.csv.gz`, `imgqa_<survey>.csv`, `img.json` | positions of every star measured on the images; one row of quality numbers per image; download state |
| `ground_<survey>_img.csv`, `ctrl_<survey>_img.csv` | as `ground_` and `ctrl_`, from image positions |
| `orbit.png` (or the folder given to `longarc plot`) | sky offsets against time, period scan, velocities |

## What to trust

- **Checked.** The Gaia-only fit of Gaia BH27 reproduces the paper's (period 8519 against 8470 d). The joint
  fit with image positions recovers its orbit size and inclination to 1 per cent and calls it a candidate,
  with a mass function of 6.85 Msun (5.95 to 7.82) against the paper's 7.03 +/- 0.24.
- **The allowed ranges hold in injection tests.** Orbits of 0.6, 5 and 10 Msun companions with periods of
  10, 20 and 30 years were added to the real data of 12 single stars and fitted with positions only, with
  velocities like Gaia's, and with three new spectra as well (324 fits). The true mass function lay inside the
  allowed range in all of them, and the true period in 315; five of the nine misses are one star with a signal
  of its own. Before version 0.2 the mass function was outside in 7 of every 108. No black hole was excluded
  and no 0.6 Msun companion was called a candidate. From positions alone 28 of 72 black holes are classed
  candidate (16 of 24 at 10 years, 2 of 24 at 30 years); with three spectra of 1 km/s, 44.
- **Catalogue positions are biased; image positions are not.** With catalogue positions the joint period
  of BH27 is 5705 d (5481 to 5942), short of the paper's 5945 +/- 28 d; with positions measured on the
  Pan-STARRS1, SDSS and ZTF images it is 6004 d (5880 to 6126). Before version 0.2 the catalogue range was
  5423 to 5759 d and excluded the published period: the error model had no term for offsets between a
  survey and Gaia. For a star that matters, run `longarc images` and compare; `vet` lists the class with
  catalogue positions beside the one with image positions.
- **Gaia RVS transits decide little for most faint stars.** Of 16 short-listed stars with RVS spectra, five
  have transit errors of 11 to 28 km/s: their velocities settled two and narrowed two. Eight have 48 to
  110 km/s, which narrowed two and settled none. Three are hotter than 7000 K and are left out because
  template velocities failed for such stars (`Config.rv_teff_max`). The error scale of the transit velocities was checked on six
  constant stars brighter than G_RVS 13.2 (scatter 0.97 of the quoted error, 1 per cent outliers) and is not
  calibrated for fainter ones; the fit guards against that by leaving out outliers and raising errors where
  the best orbit does not explain the scatter.
- **A velocity fit assumes the companion is dark and the star is single-lined.** If the velocities are
  larger than the orbit predicts, `vet` says so; it cannot say why.
- **Use scans, not chains, when the period is open.** Posterior chains on Gaia data alone pile up at the
  long-period edge of the prior and give mass functions of thousands of solar masses for ordinary M dwarfs.
- **A dark companion is assumed.** Light from the companion shrinks the photocentre orbit, so masses are
  lower limits. A Gaia chi-squared per point well above 1 in the joint fit is a warning that the model does
  not describe the data; a luminous companion is one cause.
- **Blends make false candidates.** A neighbour within a few arcseconds pulls catalogue positions towards
  itself by an amount that differs from survey to survey; image positions (above) take most of it out. Fitted as an orbit this is a straight line on the sky
  pointing at the neighbour. `longarc vet` reports the orbit's direction and axis ratio on the sky, the
  direction to the nearest neighbour within 4 arcsec and 4 mag, and flags an orbit that is a line (axis ratio
  below 0.25) within 15 degrees of it. It also warns of a star as bright as the target within 6 arcsec: the
  one 5.4 arcsec from Gaia BH27 pulls its Pan-STARRS1 catalogue positions by 8 mas. In the first search this exposed a 9 Msun "candidate" with a closed
  15-year orbit as a blend with a star 2.1 arcsec away.
- **Astrometry cannot show that a companion is dark.** A candidate needs spectra. A velocity curve at the
  amplitude the astrometric orbit predicts (`rv_scale` near 1) is evidence that it is; `longarc forecast`
  says what new spectra would show.

## Tests

```
pytest
```

The tests use synthetic stars and images and need no network: the linear solve against a brute-force
least-squares fit, recovery of injected orbits, outlier clipping, the frame tie and its seasonal floor, the
mass relations and the list sharding; the joint fit against an independent velocity model and a brute-force
optimiser, both node signs, zero-point priors, the scale test, the transit-curve check and its permutation
test, error inflation and the forecast; the velocity tables and transit-curve summaries; and the scene fit
on synthetic star fields with close pairs.
