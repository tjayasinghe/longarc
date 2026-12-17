# longarc

Long-arc astrometric orbits: Gaia DR4 epoch astrometry joined with positions from ground-based survey
catalogues (Pan-STARRS1, SDSS, ZTF), for binaries whose periods are longer than the 5.5 years that DR4 covers.

Gaia alone leaves such orbits open: many periods fit, and with them many companion masses. Survey positions
from 2000 to 2026 are a hundred times less precise but span four to five times longer, and that is often
enough to pin the period. The method follows El-Badry, "A magnetic white dwarf merger product orbiting the
nearest known black hole" ([arXiv:2612.05617](https://arxiv.org/abs/2612.05617)), which did this for one
star, Gaia BH27. This package does it for a list.

It differs from the paper in one important way: it uses the positions in the published survey catalogues and
does not re-measure the images. See "What to trust" below.

## Install

```
pip install -e .            # numpy, scipy, pandas, astropy
pip install -e .[mcmc,test] # adds emcee and pytest
```

Python 3.10 or later. No compiled code.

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

Options for `download`, `run` and `topup`:

- `--extra ptf tmass urat1 ucac4 nsc` adds optional surveys to the fit (see "Optional surveys" below).
- `--gp` removes a smooth turbulence field from each exposure with a Gaussian process, after the linear tie.
- `--irsa-connections N` caps the ZTF catalogue downloads open at once, over all targets (default 6).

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
   3-sigma clipping). Control stars as bright as the target are held out to check the errors.
5. **Orbit model** (`orbit.py`). Period, eccentricity and phase are the only non-linear parameters; position,
   proper motion, parallax, the Thiele-Innes constants and a refraction term per band are solved linearly.
6. **Period scan** (`periodscan.py`). Chi-squared on a grid of the three non-linear parameters, refined near
   the minimum. Every point within 9 of the best chi-squared is "allowed". The scan reports the allowed
   range of period and of the astrometric mass function (a0 / parallax)^3 / P^2.
7. **Classes** (`periodscan.classify`). `candidate`: lowest allowed mass function at least 1 Msun.
   `possible`: only the best fit is at least 1.7 Msun. `unresolved`: below that, but the period is open.
   `ordinary`: below that with a bounded period. `no orbit`: no significant orbit.
8. **Masses** (`masses.py`). Companion mass from the mass function for a dark companion; M-dwarf primary
   masses from Mann et al. (2019, [doi:10.3847/1538-4357/aaf3bc](https://doi.org/10.3847/1538-4357/aaf3bc)).
9. **Injection tests** (`inject.py`). Black-hole orbits added to the real data of single stars near the
   targets, to measure how often the search recovers them.

All tunable numbers are in `config.py`.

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
| `scan.csv`, `scan_gaia.csv` | best chi-squared and mass function per period: joint data, and Gaia alone |
| `result.json` | best fit, allowed ranges, class, epochs removed as outliers, errors |

## What to trust

- **Checked.** The Gaia-only fit of Gaia BH27 reproduces the paper's (period 8519 against 8470 d). The joint
  fit recovers its orbit size and inclination to 2 per cent and calls it a candidate, with a mass function of
  7.7 Msun.
- **Known bias.** The joint period of BH27 comes out 6 per cent short of the paper's (5589 against 5945 d),
  several times its formal error. Leaving out one survey at a time moves it by more than the error too.
  Catalogue positions carry offsets of 5 to 40 mas near bright neighbours and between surveys that the error
  model does not include; the paper removed them by re-measuring the images. Treat periods as good to
  several per cent, not to their error bars.
- **Use scans, not chains, when the period is open.** Posterior chains on Gaia data alone pile up at the
  long-period edge of the prior and give mass functions of thousands of solar masses for ordinary M dwarfs.
- **A dark companion is assumed.** Light from the companion shrinks the photocentre orbit, so masses are
  lower limits. A Gaia chi-squared per point well above 1 in the joint fit is a warning that the model does
  not describe the data; a luminous companion is one cause.
- **Blends make false candidates.** A neighbour within a few arcseconds pulls catalogue positions towards
  itself by an amount that differs from survey to survey. Fitted as an orbit this is a straight line on the sky
  pointing at the neighbour. `longarc vet` reports the orbit's direction and axis ratio on the sky, the
  direction to the nearest neighbour within 4 arcsec and 3 mag, and flags an orbit that is a line (axis ratio
  below 0.25) within 15 degrees of it. In the first search this exposed a 9 Msun "candidate" with a closed
  15-year orbit as a blend with a star 2.1 arcsec away.
- **Astrometry cannot show that a companion is dark.** A candidate needs spectra.

## Tests

```
pytest
```

The tests use synthetic stars and need no network: the linear solve against a brute-force least-squares fit,
recovery of injected orbits, outlier clipping, the frame tie, the mass relations and the list sharding.
