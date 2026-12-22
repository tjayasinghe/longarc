# Examples

## Gaia BH27 without downloads

`bh27/` holds the prepared data of Gaia BH27 (Gaia DR4 4557629495620225792): its Gaia DR4 transits, its
positions in Pan-STARRS1, SDSS and ZTF, both from the catalogues and measured on the images, and the error
scales found in its field. With them the whole fit runs without a network. Results are written beside the
data, so work on a copy:

```
cp -r examples/bh27 work_bh27
longarc run examples/bh27_targets.csv --no-download --workdir work_bh27 --images ps1 sdss ztf
longarc summarize examples/bh27_targets.csv --workdir work_bh27 --out work_bh27/results.csv
longarc vet examples/bh27_targets.csv --workdir work_bh27 --out work_bh27/vetting.csv
longarc plot examples/bh27_targets.csv --workdir work_bh27 --out work_bh27      # needs matplotlib
longarc skyplot examples/bh27_targets.csv --workdir work_bh27 --out work_bh27   # the orbit on the sky, also with matplotlib
longarc mcmc bh27 examples/bh27_targets.csv --workdir work_bh27                 # needs emcee
```

Each step takes less than a minute. Expected:

| | image positions, as above | catalogue positions (without `--images`) |
|---|---|---|
| class | `candidate` | `candidate` |
| best period (allowed range) | 6017 d (5879 to 6158) | 5697 d (5471 to 5942) |
| mass function (allowed range) | 6.65 Msun (5.82 to 7.60) | 7.37 Msun (6.19 to 8.77) |
| survey epochs left out | 5 | 3 |

The ends of the ranges come from random draws with a fixed seed and may differ a little with other versions of
numpy. `vet` gives two warnings, both expected: there is a star of similar brightness 5.4 arcsec away, and the
errors of the Pan-STARRS1 positions were raised by a factor of 1.2. That star pulls the catalogue positions,
which is why the two columns differ. With Gaia alone the period stays open: everything from about 3640 d up fits.

`run` skips a target that has a result. To fit again with other options start from a new copy; `--force` would
prepare the positions again from the downloads, which are not part of the example.

`tests/test_bh27.py` runs `run`, `summarize`, `vet` and `skyplot` as above and checks the numbers.

The positions derive from Gaia DR4 (ESA/Gaia/DPAC), Pan-STARRS1, SDSS and ZTF. The licence of longarc covers its
code, not these data; if you use them, credit the surveys.

## Gaia BH27 from the archives

```
longarc run examples/bh27_targets.csv --workdir work
```

downloads everything first (about 270 MB, nearly all of it ZTF) and fits the catalogue positions.
`longarc images examples/bh27_targets.csv --workdir work --surveys ps1 sdss ztf` then measures the image positions,
which takes much longer, and `longarc run ... --no-download --images ps1 sdss ztf` fits them.

## The black hole candidates of OpenOrbit

```
python examples/compare_openorbit.py --workdir work_openorbit --jobs 4
```

fits the 45 black hole candidates in the tables of the OpenOrbit paper
([arXiv:2612.30798](https://arxiv.org/abs/2612.30798)) with the default settings and compares the orbits with the
paper's, which are in `openorbit_candidates.csv`. It first downloads the epoch astrometry of the stars from the Gaia
archive, and for eight of them the transit velocities that the paper used too (about 12 MB; minutes, or an hour when
the archive is busy). The table and the figure it writes are the ones in
[docs/orbit_fit_comparison.md](../docs/orbit_fit_comparison.md). It needs matplotlib.

## Scripts of the December 2026 reports

The other lists and scripts belong to the dated reports in `docs/`. They fit with the settings of that time
(`longarc.pipeline.SETTINGS_0_2_0`). That gives the published classes, and the published best orbits in all but two of
94 fits. The upper ends of the mass ranges come out higher, by 15 per cent at the median, because they are now
searched for more thoroughly.
