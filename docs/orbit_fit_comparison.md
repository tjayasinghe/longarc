# The orbit fit compared with OpenOrbit

**On all 45 black hole candidates in the tables of the OpenOrbit paper, longarc finds the same orbits, with error bars as wide.** The OpenOrbit catalogue (El-Badry et al. 2026, [arXiv:2612.30798](https://arxiv.org/abs/2612.30798), version 1 of 18 December 2026, "the paper" below) holds orbits for 4.1 million stars, fitted to Gaia DR4 epoch astrometry alone. longarc fits the same transits and can add survey positions and velocities. Where both have the same data they should agree, and this page checks that they do.

The checks were made on 21 and 22 December 2026, and the code that each of them runs has not changed since. The paper's own program was not run. "The paper's recipe" below is its search written anew from the description in its section 2.5. The fits of the 45 candidates can be repeated from this repository; the scripts of the simulations are not part of it.

| Check | Outcome |
|---|---|
| The paper's 45 candidates (its Tables 2 and 3), default settings | the paper's values lie in longarc's allowed ranges for all periods and all mass functions; all are classed `candidate` |
| 34 of them, fitted to Gaia's transits in both | mass functions differ by 0.03 of the error at the median and by 0.27 at most; 68% intervals 1.00 times as wide |
| 8 more, fitted to transits and Gaia's transit velocities in both | mass functions differ by 0.08 of the error at the median and by 0.23 at most; 68% intervals 0.98 times as wide |
| Best orbit of 3000 simulated binaries missed | longarc 1, the paper's recipe 4 |
| Fitted periods above 1000 d: 68% (95%) intervals that hold the true one | longarc 75% (97%); the paper reports 65% (92%) for simulated orbits of its own |
| Dark companions put into the data of 12 real stars, with survey positions | the allowed ranges hold the true period and mass function in 598 of the 603 fits that claim an orbit |
| 400 simulated stars with a close neighbour and no orbit | none is classed `candidate` or `possible`; version 0.2.0 called 61 of them `candidate` |
| Simulated stars with 3 or 6 velocities that follow a close third star as well | the allowed range holds the true mass function for 32 of 37; with the rule of version 0.2.0 for 6 |
| Time for one star, Gaia alone | about 2 s on one core |

## The same model, a few different choices

Both fit twelve parameters: position, proper motion and parallax, the four Thiele-Innes constants, and period, eccentricity and phase of periastron. The first nine are solved exactly at each trial of the last three. The reference epoch is J2017.5 in both.

| | The paper | longarc |
|---|---|---|
| Data | Gaia transits; velocities for 11 black hole candidates | Gaia transits, positions from Pan-STARRS1, SDSS, ZTF and others, velocities |
| Transits used | clean CCD values averaged per transit | the same |
| Error of a transit | multiplied by a factor for the star's magnitude and colour, 1.05 at the median | multiplied by a factor for its magnitude: 1.17 for stars brighter than G = 12, 1.09 from there to G = 15, 1.05 for fainter ones; raised further where the best orbit leaves more scatter than chance allows |
| Zero point of the parallax | the archive's estimate for the star; the median of similar stars, -0.058 mas over all, where there is none | the same estimate; -0.058 mas where there is none |
| Outliers | up to three transits beyond 4 sigma | the same rule; also survey epochs, and survey nights whose exposures share an error |
| What counts as an orbit | orbit size and parallax each above five times their error, reduced chi-squared below 2, further cuts | a gain of 50 in chi-squared over a single star; up to 23 more for short and eccentric orbits, of which the search tries far more; transits that scatter by no more than three times their errors, a reduced chi-squared of 9 |
| Periods | 10 d to 10,000 d; from 1 d for a parallax above 2 mas and five times its error | the same lower end; up to 20,000 d |
| Eccentricity | up to 0.9899 | up to 0.99 |
| Search | circular orbits at about 1100 periods; eccentric ones at about 80; least squares from the 20 best | the same steps with finer periods, more phases at high eccentricity, and least squares from the 120 best |
| Prior | uniform in frequency, eccentricity and phase; linear terms at their best values, then drawn | the same |
| Errors | from the curvature of chi-squared; by sampling above 1000 d | by sampling at every period, and an allowed range (chi-squared within 9 of the best) |
| Signals tied to the scan angle | orbits are kept where they beat such a signal by 10 in BIC | the same below 1000 d; for longer orbits a warning in `longarc vet` |
| Role of the velocities | they are added to orbits that the positions already show | the same below 1000 d; a longer orbit may also rest on both together |
| Scatter of the velocities beyond their errors | a free jitter, fitted with the orbit | the same, kept only where it beats none by more than chance gives once in a hundred |

Nine of these choices were taken over from the paper on this occasion: the factor on the errors (it was 1.14 for every star), the zero point of the parallax (none was applied), the rule for outlying transits (all were kept), the search from 1 or 10 d on (it began at 1000 d), the prior of the samples, the limit on the scatter that an orbit may leave (there was none), the test for signals tied to the scan angle, the role of the velocities and their added scatter (errors were raised by a common factor, and only from eight velocities on). The factors for bright stars come from 252 stars of G = 8 to 15 picked at random. The paper's recipe (its equation 3) gives 1.17 at G = 8 to 13 and 1.10 at G = 13 to 15 for them.

## The paper's 45 candidates

Their Gaia data are public. Each star went through longarc's scan with default settings. Where the paper added Gaia's transit velocities, so did longarc.

![Mass functions of the 45 candidates in the paper and in longarc](figures/orbit_fit_comparison.png)

| Median difference in units of the 68% error (largest), and median width of longarc's interval over the paper's | Period | Eccentricity | Parallax | Mass function |
|---|---:|---:|---:|---:|
| 34 stars, transits in both | 0.03 (0.56), 1.00 | 0.03 (0.48), 1.00 | 0.04 (0.49), 1.00 | 0.03 (0.27), 1.00 |
| 8 stars, transits and transit velocities in both | 0.05 (0.22), 1.01 | 0.17 (0.31), 1.12 | 0.13 (0.31), 0.95 | 0.08 (0.23), 0.98 |

- **Three stars are not like for like.** For BH31, BH38 and BH39 the paper used velocities that its authors measured in Gaia's spectra and do not list. longarc had the transits alone, so its intervals are wider. The paper's values lie inside the allowed ranges.
- **Outliers.** longarc left out 1 of BH9, 3 of BH21 and 1 of BH24 and kept all transits of the others. It raised no errors of transits, and added a scatter to the velocities of BH1 (8 km/s), BH17 (39 km/s) and BH40 (7 km/s).

[orbit_fit_comparison.csv](tables/orbit_fit_comparison.csv) lists every star, and `python examples/compare_openorbit.py` makes the table and the figure again.

## Is the best orbit found?

3000 binaries were simulated on the transit times and errors of 74 real stars, along the lines of the paper's own test (section 2.5): periods from 10 to 5000 d, eccentricities up to 0.95, orbits of 0.5 to 50 times the error of one transit. A search fails where it ends more than 1 in chi-squared above the minimum next to the true orbit.

| | Binaries | longarc fails | The paper's recipe fails | longarc deeper by more than 1 | Recipe deeper by more than 1 |
|---|---:|---:|---:|---:|---:|
| All | 3000 | 1 | 4 | 42 | 3 |
| Orbit larger than ten times its error | 1653 | 0 | 1 | 1 | 0 |

The paper's own program recovered all 901 orbits of that second kind in its test. longarc spends 0.25 s on a search, the recipe 0.12 s.

Noise does not pass for an orbit: in 240 simulated single stars the best orbit gained at most 39.5 in chi-squared, and at least 50 is needed.

## Do the ranges hold at long periods?

672 binaries with periods from 500 to 32,000 d were simulated in the same way and put through the whole scan. In 202 an orbit above 1000 d was found.

| Holds the true value | Period | Orbit size | Mass function | Eccentricity |
|---|---:|---:|---:|---:|
| 68% interval | 75% | 71% | 71% | 70% |
| 95% interval | 97% | 93% | 96% | 95% |

The allowed range, which longarc uses to class a star, held the true period in all and the true mass function in all of them.

For simulated orbits of its own above 1000 d the paper reports 65% and 92% for the period. The two samples differ in their mix of periods and sizes, so this shows that both are close to nominal, not that one is better. How often a long orbit is recovered cannot be compared for the same reason.

## With survey positions

This is where longarc goes beyond the paper. Dark companions of 0.6, 5 and 10 Msun with periods of 10, 20 and 30 years were put into the real data of 12 single stars, three orbits of each kind per star. The same 324 orbits were fitted by version 0.2.0 and by this one.

| | 0.2.0, with surveys | Now, with surveys | Now, Gaia alone |
|---|---:|---:|---:|
| 5 or 10 Msun companion classed `candidate` (of 216) | 89 | 102 | 51 |
| 0.6 Msun companion classed `candidate` (of 108) | 0 | 0 | 0 |
| Allowed periods bounded on both sides (of 324) | 62 | 68 | 21 |
| Fits that claim an orbit | 298 | 287 | 287 |
| Of these, true period or mass function outside the allowed range | 14 | 0 | 0 |

Where the class is `no orbit`, the ranges describe a chance fit and say nothing about the star.

Two more sets were fitted: 120 orbits of 1 and 10 Msun with periods of 4 to 20 years, and 216 fits of the orbits above with simulated velocities added. Of all 660 fits with surveys, 603 claim an orbit, and the allowed ranges hold the true period and mass function in 598 of these. Three of the five misses are narrow. The other two come from the noise of the simulated velocities: without it, the true orbits lie well inside.

A first run of the test was worse, and its misses led to two changes:

- **A survey exposure is now judged by its control stars.** An exposure can shift all stars as bright as the target, which the quoted errors do not show. The worst are some from Pan-STARRS1 before 3 May 2011. Until then its camera moved bright stars along the rows of some detectors, by up to 0.25 arcsec (Magnier et al. 2020, [arXiv:1612.05242](https://arxiv.org/abs/1612.05242)). The survey corrected for it, but up to 90 mas are left in the exposures used here. Where the control stars of an exposure scatter more than chance gives once in a hundred, its errors are now raised to match. The control stars of the fields in use here show that this works: with each star left out in turn, the others of its exposure predict how far off it is. In the exposures singled out this way the chi-squared per value of the star left out falls from 3.5 to 0.9 in Pan-STARRS1 and from 2.0 to 0.9 in ZTF.
- **A short orbit needs a larger gain.** The search now starts at 10 d. In one star it found an orbit of 16 d with e = 0.99 that ran through a few noisy transits, gained 62 in chi-squared and passed as a candidate.

## Signals that are no orbit

A close pair, a third star or a galaxy moves Gaia's transits too. With periods from 10 d on, the search finds an orbit that follows part of this, often at a period of Gaia's scanning pattern (31, 91 or 183 d) and with a mass function of up to a million Msun. The paper drops such fits by two signs: the transits scatter too much about the orbit, or a signal tied to the scan angle fits them about as well. By the same signs longarc now calls them `no orbit`, and the result says why. Its limit on the scatter is the wider one because longarc raises errors, by up to that factor.

400 stars with a neighbour at 0.04 to 0.4 arcsec and 1 to 90 per cent of their light were simulated on the transit times of the 74 real stars. The neighbour pulls each transit by an amount that depends on the direction of the scan, 2 mas rms in the median star.

| Of 400 stars without an orbit | 0.2.0 | Periods from 10 d, without the two rules | Now |
|---|---:|---:|---:|
| `candidate` | 61 | 216 | 0 |
| `possible` | 11 | 58 | 0 |

Real stars show the same. Of 176 stars with much excess noise and no binary solution in DR4, seven would be `candidate` without the two rules, at mass functions of 67 to 4 million Msun. Their transits scatter by 2.5 to 38 times their errors about the best orbit. 14 more with small mass functions are now `no orbit` too.

The rules cost little: in 1500 simulated binaries with periods of 10 to 1000 d, 902 orbits were found at the right period, and one of these is now rejected. The start at 10 d is worth it: eight of the 176 stars are binaries of 164 to 949 d with a good fit, and with periods from 1000 d on three of them would be `candidate`.

## With velocities

longarc fits velocities together with the positions in every step of the scan. The review for this comparison found a fault there, which version 0.2.0 has: **where velocities are precise, the best orbit could be missed.** The fit started from the orbit of the positions alone and could settle in the wrong minimum, above all where the velocities show less motion than that orbit predicts, so that it must be seen nearly face-on. In 40 simulated stars whose six velocities, good to 0.03 km/s, show no motion, version 0.2.0 missed the best orbit in 18 at a period of 3000 d and in 24 at 6000 d, by up to 28 and 47 in chi-squared. Now it is missed in none.

In 240 more simulated stars, with periods of 1.2 to 6000 d and 2 to 60 velocities, the best orbit is now missed in 3, and in none of the 57 with a period above 1000 d.

Two more weaknesses came to light. In both, velocities steered the orbit where they should not, and in both longarc now does what the paper does.

- **Velocities refine an orbit; they do not make a short one.** With a search from 10 d on, a few velocities can be fitted at many short periods by chance. Of 240 simulated stars with 2 to 60 velocities 224 claimed an orbit, and for 33 of these the allowed ranges missed the true one; in 30 of them the positions showed no orbit. Now the orbit of the positions comes first, and one of less than 1000 d that they do not show is classed `no orbit`. That leaves 151 claims and 3 misses: two narrow ones, and a star whose true period of 8.6 d lies below the search limit.
- **A close third star no longer bends the orbit.** The velocities then follow that star as well, and a few of them can still be fitted, by an orbit that suits the positions badly. 37 stars with such a companion were simulated, with outer orbits of 1500 to 8000 d that the positions show, inner ones of 3 to 200 d and 3 to 40 km/s, and three or six velocities. With the rule of 0.2.0 the range held the true mass function for 6, and 7 with a mass function below 1 Msun became candidates. With a scatter added to the errors as in the paper it is 32 and 1. The same stars without the close companion came out right in 37 of 37 cases with either rule.

A scan with velocities takes 9 to 26 s, against 37 to 58 s in 0.2.0.

## Limits

- **A short, eccentric orbit that shows only in velocities can be missed.** The three best orbits that were not found in the test above have e = 0.8, periods of 8, 15 and 105 d and 20 velocities good to 0.04-0.08 km/s. longarc is no search for spectroscopic binaries: an orbit of less than 1000 d that only velocities show is not claimed at all.
- **Three velocities of a close third star can still mislead,** where an orbit that suits the positions happens to pass through all of them.
- **Survey positions can still mislead where the target is off and its control stars are not.** One of the 12 stars above has two Pan-STARRS1 positions of June 2009 that are off by 100 and 160 mas, while the control stars of these exposures scatter as they should. Both are off the same way, so the rule for survey nights finds them in 25 of the 27 fits of this star. A single exposure that is off by less than four times its error stays in.
- **The error factor does not depend on colour.** The paper's reaches 3 to 7 for the reddest stars of G = 11 to 13. longarc raises the errors where its best orbit leaves too much scatter, which does the same once an orbit fits.
- **The colour-dependent offsets of the paper's Appendix C are not modelled.** They were needed for 1.2% of its orbits.
- **Perspective acceleration is not modelled.** It matters for a few fast stars near the Sun; the paper corrected 132.
- **Not compared:** the paper's program itself, its catalogue of 4.1 million orbits, and its rates of recovery.

## What this changes for earlier results

The defaults moved with this work, so a star fitted again gives slightly other numbers. Stored results stay as they are, and `vet`, `plot` and `mcmc` still read them with the settings they were made with. To fit a star again, use `longarc run ... --force`. A download from before 21 December 2026 has no zero point for the star, and -0.058 mas is taken instead.

The 17 stars of the [follow-up of December 2026](REPORT_dec2026_followup.md) were fitted again from the same downloads, with positions only. Its three candidates stay candidates. In the joint fit 3628160055495191424 goes from `possible` to `unresolved`. So do 3388809465189364608 with the surveys of that report, 981243385385638656 with those of the [expanded search](expanded_search.md), and with Gaia alone 981243385385638656 and 4590772933608978688. The mass function of Gaia BH6 falls from 8.84 to 7.70 Msun (6.55 to 9.16), because its parallax is now corrected for the zero point, and 0.058 mas is 5% of it.

Three stars that stay `possible` have their best orbit at the limit of the eccentricity, which rose from 0.95 to 0.99. That lifts the best mass function about tenfold: 3394406666569612288 from 14 to 140 Msun, 98824865314231040 from 30 to 273 and 5698135413709100032 from 2.5 to 26. The data do not fix such a value; only the allowed range counts.

With velocities added, 3 of the 26 fits of the two reports change class, all from `possible` to `unresolved`: 3388809465189364608 in both reports and 981243385385638656 in the second. In six other fits a scatter of 14 to 65 km/s takes the place of the factor of 1.4 to 1.6 that 0.2.0 put on the errors of the velocities, and the class stays.

The 276 stars of the [December rerun](REPORT_dec2026_rerun.md) were fitted again as well, with their velocities, and 15 of them would change class. Two of its four candidates stay: Gaia BH6 and 242038621364388736. The report doubted the other two, and both become `unresolved`:

- **4155995765091970816** (a mass function of at least 9,082 Msun) rested on four Pan-STARRS1 exposures of mid-2009 that are off by 170 to 200 mas. Their control stars scatter too much as well, so their errors are now raised by 2 to 4 times. The mass function comes out at 0.06 to 2.41 Msun.
- **1752109750670249728** (at least 3.82 Msun): one outlying Gaia transit had raised the errors of all the others 2.4 times. It is now left out, and the mass function is 0.09 to 1.32 Msun.

3449257139855355520 becomes `possible` (0.35 to 16 Msun), because eccentricities up to 0.99 are allowed. The other twelve move between `possible`, `unresolved` and `ordinary`. The two rules on signals that are no orbit change nothing here: the transits of these stars scatter by at most 2.3 times their errors.

The fault with precise velocities touched none of the fits with velocities in these three reports: with the settings that they were made with, the new code finds no orbit that is better by more than 0.2 in chi-squared.
