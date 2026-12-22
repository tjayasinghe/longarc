# longarc

Long-arc astrometric orbits: Gaia DR4 epoch astrometry joined with positions from ground-based surveys
(Pan-STARRS1, SDSS, ZTF) and with radial velocities, for binaries whose periods are longer than the 5.5 years
that DR4 covers.

Gaia alone leaves such orbits open: many periods fit, and with them many companion masses. Survey positions
from 2000 to 2026 are a hundred times less precise but span four to five times longer, and that is often
enough to pin the period. The method follows El-Badry, "A magnetic white dwarf merger product orbiting the
nearest known black hole" ([arXiv:2612.05617v1](https://arxiv.org/abs/2612.05617v1)), which did this for one
star, Gaia BH27. This package does it for a list. "The paper" below is version 1 of that preprint, of 3 December
2026. Its author withdrew it on 7 December, "temporarily", to consult collaborators.

The orbits are fitted along the lines of the OpenOrbit catalogue (El-Badry et al. 2026,
[arXiv:2612.30798](https://arxiv.org/abs/2612.30798)). For all 45 black hole candidates in its tables the two give the
same orbits: see [the comparison](docs/orbit_fit_comparison.md).

**To try it without downloads**, fit the data of Gaia BH27 that come with the repository:
[examples/README.md](examples/README.md).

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

Any CSV with the columns `source_id`, `ra` and `dec` (in degrees; capitals do not matter) works as a target list. A
column `name` names the stars; without one they are called `s<source_id>`. A list or an option that cannot be used
ends the command with one line that says why, and exit code 2.

For the stars worth a closer look (a short list: this is slower and downloads images):

```
longarc rv shortlist.csv --workdir work                              # Gaia RVS transits and survey velocities
longarc images shortlist.csv --workdir work --surveys ps1 sdss ztf   # download images, measure every star on them
longarc run shortlist.csv --workdir work --no-download --force --images ps1 sdss ztf
longarc vet shortlist.csv --workdir work --out vetting.csv
longarc forecast shortlist.csv --workdir work --out forecast.csv     # what would a spectrum now decide?
longarc plot shortlist.csv --workdir work --out figures              # one orbit figure per star
longarc skyplot shortlist.csv --workdir work --out figures           # one picture of the orbit on the sky per star
```

`run` uses velocities wherever `longarc rv` has fetched them (`--no-rv` leaves them out) and image positions
only for the surveys named after `--images`. New spectra of your own go in `work/<name>_rv_user.csv` with
columns `bjd` (or `t` in Julian years), `rv`, `sig` in km/s and optionally `inst`; run `longarc rv` again to
merge them. `--only NAME ...` restricts `run`, `images`, `plot` and `skyplot` to some targets; nothing is done when a name is
not in the list.

Options for downloads and for the frame tie:

- `--extra ptf tmass urat1 ucac4 nsc` (`run`, `download`, `inject`) adds optional surveys (see "Optional surveys" below).
- `--gp` (`run`, `inject`) removes a smooth turbulence field from each exposure with a Gaussian process, after the
  linear tie.
- `--irsa-connections N` (`run`, `download`, `topup`) caps the ZTF catalogue downloads open at once, over all targets
  (default 6).

Options for `run`, `vet`, `mcmc`, `plot` and `skyplot` (`inject` takes all but `--no-rv`):

- `--images ps1 sdss ztf` uses positions measured on the images for those surveys where `longarc images` has
  made them.
- `--no-rv` leaves velocities out of the fit; `--no-season-floor` drops the error shared by a season's exposures.

`result.json` records the settings of a fit and the version of longarc that made it. `vet`, `mcmc`, `plot` and
`skyplot` start from those settings, so the options of `run` need not be given again. An option given to them replaces
the stored one, and `--images` without a name goes back to catalogue positions. For a result of version 0.2.0 or
earlier, which recorded no settings, they use the settings of that version, so that it is still checked and drawn as
it was fitted. `run` leaves a finished target alone. Where the stored settings differ from the ones it is given, it
says how many targets have other settings and which; `--force` fits them again.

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

`longarc inject` fits with the options given to it, handles `--jobs` fields at a time (its table does not depend on
their number), and accepts `--seed` and `--trials`. The seed depends on the exact control-star ID, mass, period,
trial and master seed. Each mass and period samples one point per stratum of absolute cos(inclination)
with balanced signs for even trial counts. Plans share the orbit and each star has one null per plan.

### Parallel runs

Every step writes its output beside its input and skips work that is already done, so a run can be stopped
and started again. A target whose fit failed is not done: `run` says how many failed, and the same command tries
them again. There are two ways to spread a run out, and they combine:

- `--jobs N` handles N targets at once on one machine. Downloads dominate, so N can exceed the number of
  cores. The Gaia archive and MAST have been happy with 3.
- `--shard i/n` restricts a call to the i-th of n disjoint shares of the list. Give n machines, or n batch
  jobs, the same list with `--shard 1/n` ... `--shard n/n`, then copy the work folders together and run
  `summarize`.

Network: `gea.esac.esa.int` (Gaia archive), `catalogs.mast.stsci.edu` (Pan-STARRS1), `irsa.ipac.caltech.edu`
(ZTF, PTF) and, for `--extra nsc`, `datalab.noirlab.edu`. No accounts are needed. Expect roughly 270 MB of
downloads and 15 MB kept on disk per target, nearly all of it the 300 ZTF exposure catalogues (about 0.9 MB
each, of which the 5.7 arcmin around the target is kept).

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
3. **Gaia transits** (`gaia_epoch.py`). One along-scan offset per transit from the per-CCD values. Their errors
   are a little too small and are multiplied by 1.05, the median factor found for OpenOrbit, or for brighter stars
   by 1.09 (G = 12 to 15) and 1.17 (brighter than 12), found from 252 random stars. The zero point of Gaia's
   parallaxes is taken off: the archive's own estimate for the star (`tentative_parallax_bias`), or -0.058 mas
   where a download from before this was asked for does not have it.
4. **Frame tie** (`frames.py`). Each survey exposure is tied to Gaia with a six-parameter linear transform
   fitted to reference stars (RUWE < 1.4, 13.5 < G < 19.5, weighted towards the target, four passes of
   3-sigma clipping). Control stars as bright as the target are held out to check the errors: their scatter
   sets the error scale of a survey, and the scatter of their seasonal means sets an error that all exposures
   of a season share (the seasonal floor; 2 mas is assumed for ZTF where the control stars are too faint to
   measure it, 2.7 mas for Pan-STARRS1 with its bands taken together). Without the floor, 300 ZTF exposures
   count as 300 independent positions, which they are not. An exposure whose control stars scatter more than
   chance gives once in a hundred gets its errors raised to match (`frames.exposure_spread`): the target is
   shifted with them. The worst are some Pan-STARRS1 exposures from before 3 May 2011. Until then the camera
   moved bright stars along the rows of some detectors, by up to 0.25 arcsec (Magnier et al. 2020,
   [arXiv:1612.05242](https://arxiv.org/abs/1612.05242)); the survey corrected for it, but shifts of up to
   90 mas are left in the exposures used here. The tie removes what the stars of an exposure
   share; what is particular to one star and the same in all its exposures stays. Over 17 fields the mean
   position of a control star in Pan-STARRS1 or ZTF was off its Gaia prediction by 3.5 mas per coordinate
   beyond its error of 2 to 3 mas (`frames.offset_floor`), so the orbit fit gives the target one free offset
   per survey with a prior of that width (the field's own control stars replace 3.5 mas where they overrule
   it at two sigma).
5. **Orbit model** (`orbit.py`). Period, eccentricity and phase are the only non-linear parameters; position,
   proper motion, parallax, the Thiele-Innes constants, a refraction term per band and the offset of each
   survey are solved linearly.
6. **Period scan** (`periodscan.py`, `search.py`). Orbits are looked for at periods from 10 d (1 d for a star
   nearer than 500 pc) to 20,000 d and at eccentricities up to 0.99: circular ones at every period that the data
   can tell from the next, eccentric ones at the periods that look best, then least squares from the best of
   these. From 1000 d on the best orbit is also fitted at each of a row of periods, which is the curve in
   `scan.csv`. Several thousand orbits are then drawn about the minima. Every orbit within 9 of the best
   chi-squared is "allowed", and the scan reports the allowed range of period and of the astrometric mass
   function (a0 / parallax)^3 / P^2. The draws also give percentiles of each quantity (`P_16_d`, `P_50_d`,
   `P_84_d`, `fm_16`, ... in `results.csv`) for a prior uniform in frequency, eccentricity and phase, the choice
   of OpenOrbit; `longarc mcmc` samples the same posterior with emcee.

   Before the full scan these are left out: up to three Gaia transits more than 4 sigma from Gaia's own best
   orbit (none if there are more: the orbit is then the wrong model); survey epochs more than 4 sigma from the
   joint orbit; and whole survey nights, up to three, whose exposures share an error that the joint orbit bends to
   follow. The errors of a data set whose scatter the best orbit does not explain (chance below 1 per cent) are
   raised to match (`set_inflation`), by three times at most: Gaia against its own best orbit, each survey against
   the joint one. The factors are in the result (`inflation`) and `vet` lists them. `vet` also warns where a signal
   tied to Gaia's scan angle, such as that of a close pair, fits the transits about as well as an orbit
   (`scan_angle_dbic` below 10).
7. **Classes** (`periodscan.classify`). `candidate`: lowest allowed mass function at least 1 Msun.
   `possible`: only the best fit is at least 1.7 Msun. `unresolved`: below that, but the period is open.
   `ordinary`: below that with a bounded period. `no orbit`: none that can be relied on.

   An orbit counts if it gains at least 50 in chi-squared over a single star. Below 1000 d the search tries many
   more separate orbits, so more is asked there (`periodscan.needed_gain`: 59 for a circular orbit of 10 d, 72 for
   one of 16 d with e = 0.99), and with velocities the positions must show an orbit by themselves. Three more
   reasons for `no orbit` are named in the result's `errors`:
   - Too few positions to tell: fewer than 10 astrometric values beyond the free parameters of the fit (12 for
     Gaia alone).
   - Gaia's transits scatter about their best orbit by more than three times their errors (`gaia_scatter`).
   - An orbit of less than 1000 d explains the transits hardly better than a signal tied to the scan angle
     (`scan_angle_dbic` below 10).

   The last two stop close pairs, third stars and galaxies (`periodscan.other_signal`). An orbit can always be
   bent to follow part of what these do to the transits, and the mass function is then often absurdly large. Of
   400 simulated stars with a close neighbour, 274 were `candidate` or `possible` without these two rules, and
   none is with them. They cost one of 902 correct orbits of 10 to 1000 d.
8. **Masses** (`masses.py`). Companion mass from the mass function for a dark companion; M-dwarf primary
   masses from Mann et al. (2019, [doi:10.3847/1538-4357/aaf3bc](https://doi.org/10.3847/1538-4357/aaf3bc)).
9. **Injection tests** (`inject.py`). Black-hole orbits added to the real data of single stars near the
   targets, to measure how often the search recovers them and whether the truth lies inside the allowed
   ranges; with `--rv gaia followup` the matching velocities are injected too.
10. **Velocities** (`rvdata.py`, `joint.py`). See "Radial velocities" below.
11. **Image positions** (`imaging.py`). See "Positions from the images" below.
12. **Forecast and figures** (`forecast.py`, `plots.py`, `skyplot.py`). See "The orbit on the sky" below for the last.

The settings of a fit are the fields of `Config` in `config.py`. The command line offers the few options above; from
Python, give your own to `run_target` or `run_many` in `longarc.pipeline`, for example `Config(p_max_d=30000)`.
Numbers that belong to the image measurements or to the velocity archives are at the top of `imaging.py` and
`rvdata.py`.

### The orbit on the sky

`longarc skyplot` draws a fitted star as `sky_<name>.png` in the folder `--out`:

![The orbit of Gaia BH27 on the sky](docs/figures/sky_bh27.png)

Left: every survey position and the path of the star. Right: the square of the left panel enlarged, with proper motion
and parallax taken out.

- The bright line is the best orbit. The faint lines are other orbits that the data allow, drawn at random by their
  probability under the prior of the scan; where they fan out, the orbit is open. `--orbits 0` leaves them out.
- Gaia measures along one direction at a time (the short bars), so its transits are combined into points that fix both
  coordinates. The surveys are averaged by observing season and labelled with the year. A line ties each average to the
  place of the star on the orbit at that time, and a circle or a glow shows its one-sigma error.
- Averages with large errors are drawn small and dashed. Those that lie outside the right panel are left out of it, and
  the command says how many; the left panel has them all.
- For periods below 3 years the averages are taken over eighths of the period, all cycles together, and have no year.

`--title` writes the period and mass function above the picture, and `--dpi` sets the resolution.

A fit made with another program can be drawn from Python. `SkyOrbit` takes the orbit and the points to show:

```python
import pandas as pd
from longarc import thiele_innes
from longarc.skyplot import SkyOrbit, draw_sky

terms = dict(zip("ABFG", thiele_innes(8.0, 1.0, 2.0, 0.6)),          # a0 in mas, omega and Omega in radians, cos i
             parallax=2.0, pmra=5.0, pmdec=-3.0, dra0=0.0, ddec0=0.0)
points = pd.DataFrame([dict(survey="ztf", label="2020", t=2020.4, n=90, x=-4.1, y=2.0, cxx=0.5, cyy=0.5, cxy=0.0)])
draw_sky(SkyOrbit(period_yr=9.0, e=0.4, tau=0.13, terms=terms, ra=150.0, dec=20.0, points=points), "sky.png")
```

Its docstring lists the other tables it takes: Gaia's transits, single survey positions and other orbits.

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
(parallax and the four constants), the velocity chi-squared is added, and damped Gauss-Newton steps with analytic
derivatives find the minimum at every orbit tried. They start from the orbit of the positions alone, on both signs,
and from orbits that match the velocities, since one start alone can end in the wrong minimum. A scan with
velocities takes three to eight times as long as one without.

Where the velocities come from (`rvdata.py`, `longarc rv`):

- **Gaia DR4 RVS transits.** albireo fetches the epoch spectra and returns a chi-squared curve against
  velocity for every transit, for a BOSZ template at the star's temperature. These stars are faint for RVS
  (G_RVS 12.6 to 14.6), so a transit is not reduced to the minimum of its curve: its velocity is the mean and
  its error the standard deviation of exp(-chi2/2), which makes a flat or two-minimum curve wide by itself.
  The curves are kept in `<name>_rvcurves.csv.gz`.
- **Survey visits.** LAMOST DR11 (low and medium resolution), APOGEE and BOSS (SDSS DR19, DR17 as fallback),
  SEGUE, GALAH DR4, RAVE DR6, Gaia-ESO DR5.1, within 2 arcsec. Each archive may fail without stopping the rest.
- **Your own.** `<name>_rv_user.csv`.

What keeps velocities from steering an orbit where they should not:

- Velocities refine an orbit that the positions show (`periodscan.positions_first`). The search with velocities
  then starts at 1000 d, or just below the shortest period at which the positions alone have a minimum within 25
  of their best. A few velocities can be fitted at many short periods by chance, so an orbit of less than 1000 d
  that the positions do not show is classed `no orbit`, however well the velocities fit it: longarc is no tool
  for finding spectroscopic binaries.
- Each instrument has a zero-point prior (0.5 to 5 km/s, `rvdata.ZERO_POINTS`) that enters the fit as a
  shared error of its velocities, so two surveys that disagree by their known offset are not read as motion.
- A velocity more than 4.5 errors from the best joint orbit is left out (at most a tenth of them) and the scan
  repeated: about one faint RVS transit in a hundred has its deepest minimum at a spurious velocity.
- If no orbit that suits the positions explains the velocities, a scatter common to all of them joins their
  errors in quadrature, as in the OpenOrbit paper: as much as makes positions and velocities together most
  likely, and only where that beats none by more than chance gives once in a hundred (`rv_jitter`, in km/s).
  A close third star is one reason. Without this rule, three or six velocities of such a star bent the orbit
  until it fitted them: of 37 simulated stars the allowed range held the true mass function for 6, and 7 with a
  mass function below 1 Msun became candidates. With it, these numbers are 32 and 1.
- `result.json` records both steps, and `vet` flags them.
- The fit assumes a dark companion. `rv_checks` tests that assumption: the predicted curve is multiplied by a
  free factor q and fitted. |q| = 1 is a dark companion, |q| > 1 means the photocentre orbit is smaller than
  the true one (companion light), q = 0 means no motion.
- `rv_gain` is the chi-squared of the best astrometric orbit plus that of a constant velocity, minus the
  chi-squared of the best orbit fitted to both. `rv_verdict` in `results.csv` reads it: `confirms` (gain of 9
  or more: the velocities vary as an allowed orbit predicts), `contradicts` (below -9 before or after the errors
  grew: no orbit fits positions and velocities together; the class then rests on the positions), `narrows` (the
  class or an end of the mass-function range moved), `no decision`.
- The same test is repeated on the transit curves themselves, with no Gaussian summary in between
  (`joint.curve_check`). Curves with several narrow minima gain a chi-squared of ten by chance once the
  systemic velocity is free, so the gain is judged against 400 random reassignments of the predicted
  velocities to the transits (`curve_p`), not against a chi-squared distribution.

`class_final` in `results.csv` is the class from the fit with velocities when there are at least three, and
the astrometric class otherwise; `class_scan` always holds the astrometric one. `fm_final_lo` and
`fm_final_hi` are the allowed mass-function range of that fit, and `dark_heavy_excluded` is true where even
its upper end is below 1 Msun: an open period keeps such a star "unresolved", but no allowed orbit has a
black hole. It is never true for `no orbit`.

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

For Gaia BH27 this removes the bias of the catalogue fit: the period goes from 5697 d (5471 to 5942) to
6017 d (5879 to 6158), against 5945 +/- 28 d in the paper. For two of three blend-flagged stars of the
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
| `nsc` | NOIRLab Source Catalog DR2 single-exposure measurements (DECam, Mosaic-3, Bok), Data Lab TAP | 2012-2019 | about 7 mas quoted | precise positions, but in few fields: usable ones for 4 of 17 stars ([report](docs/expanded_search.md)) |

A survey that could not be downloaded is left out of the fit, and `run` says so. `longarc download` with the same
`--extra` asks for it again, and `longarc run --force` then fits with it. The NSC service is at times too busy to
answer. In crowded fields its circle of 4.5 arcmin shrinks, to 1 arcmin at the least, to stay below 100,000
measurements.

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
| `gaia_transits.csv` | one row per Gaia transit; `parallax_bias` is the archive's parallax zero point for the star |
| `ground_<survey>.csv`, `ctrl_<survey>.csv` | target offsets per exposure in the Gaia frame; control-star residuals |
| `prep.json` | counts, error scales and time spans from the frame tie, and the settings it was made with |
| `scan.csv`, `scan_gaia.csv`, `scan_rv.csv` | the best orbit at each of a row of periods, with its chi-squared, elements and mass function (below 1000 d mostly circular orbits): Gaia with surveys, Gaia alone, and with velocities |
| `allowed.csv`, `allowed_rv.csv` | up to 300 of the allowed solutions with their linear terms and velocity semi-amplitude K, for forecasts |
| `result.json` | best fit, other minima, allowed ranges, percentiles, class, epochs left out, velocity checks, errors; the settings (`config`) and version of longarc that made them |
| `samples.csv`, `samples_rv.csv` | draws of `longarc mcmc`, without and with velocities |
| `rv.csv`, `rv.json`, `rvcurves.csv.gz`, `rv_user.csv` | velocities per transit or visit; what was fetched; chi-squared curves of the Gaia RVS transits; your own velocities |
| `rv_fit.csv` | the velocities used, with the model and residual at the best joint orbit |
| `meas_<survey>.csv.gz`, `imgqa_<survey>.csv`, `img.json` | positions of every star measured on the images; one row of quality numbers per image; download state |
| `ground_<survey>_img.csv`, `ctrl_<survey>_img.csv` | as `ground_` and `ctrl_`, from image positions |
| `orbit.png` (or the folder given to `longarc plot`) | sky offsets against time, period scan, velocities |
| `sky.png` (or the folder given to `longarc skyplot`) | the orbit on the sky |

## What to trust

- **Checked against the orbit of Gaia BH27.** The joint fit with image positions gives the paper's orbit size and
  inclination to 1 per cent and calls the star a candidate, with a mass function of 6.65 Msun (5.82 to 7.60)
  against 7.03 +/- 0.24. From Gaia alone the period is open: every period above 3645 d is allowed, and the paper's
  8470 d is one of them.
- **Checked against OpenOrbit.** The orbits of its 45 black hole candidates come out the same from the same Gaia
  data ([the comparison](docs/orbit_fit_comparison.md)).
- **The allowed ranges hold in injection tests.** Dark companions of 0.6 to 10 Msun with periods of 4 to 30 years
  were added to the real data of 12 single stars and fitted with survey positions, some of them also with
  velocities (660 fits). An orbit was found in 603, and in 598 of these the allowed ranges hold the true period and
  mass function. No black hole was excluded, and no companion of 0.6 or 1 Msun was called a candidate. Of 72 black
  holes with periods of 10, 20 and 30 years, 33 are classed candidate from positions alone (18 of 24 at 10 years,
  6 of 24 at 30 years), and 42 with three new spectra good to 1 km/s.
- **Catalogue positions are biased; image positions are not.** With catalogue positions the joint period
  of BH27 is 5697 d (5471 to 5942), and the paper's 5945 +/- 28 d lies at the end of that range; with positions
  measured on the Pan-STARRS1, SDSS and ZTF images it is 6017 d (5879 to 6158). Before version 0.2 the catalogue range was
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
  larger than the orbit predicts, `vet` says so; it cannot say why. Velocities that follow a close third star
  give themselves away by their scatter (`rv_jitter`), but three of them can still fit a wrong orbit by chance:
  they did in 5 of 17 simulated stars.
- **Use the allowed ranges, not the percentiles, when the period is open.** Percentiles, and the samples of
  `longarc mcmc`, then depend on the prior and on the longest period looked for. The allowed range depends on
  chi-squared alone, and the result says `open` where it reaches that longest period.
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
pip install -e .[mcmc,test]
pytest
```

The tests need no network. One runs the commands on the data of Gaia BH27 in `examples/bh27`; the others use
synthetic stars and images: the linear solve against a brute-force least-squares fit, the search for orbits of
any period and shape, recovery of injected orbits, signals that must not pass for an orbit, outlier clipping, the
frame tie and its seasonal floor, the mass relations and the list sharding; the joint fit against an independent velocity model and a brute-force
optimiser, both node signs, zero-point priors, the scale test, the transit-curve check and its permutation
test, velocities that follow a close third star or contradict the orbit, and the forecast; the velocity tables and
transit-curve summaries; the scene fit on synthetic star fields with close pairs; and that stored results are read
back, checked and drawn as they were fitted.

## Licence

BSD 3-Clause, see [LICENSE](LICENSE). It covers the code. The survey data, including those in `examples/bh27`, have
terms of their own: credit ESA/Gaia/DPAC, Pan-STARRS1, SDSS and ZTF where you use them.
