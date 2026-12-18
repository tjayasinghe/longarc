# The December 2026 black-hole search refitted with longarc 0.2

Run on 17-18 December 2026 with `longarc` 0.2.0 on all 276 targets of the December search. The follow-up of 16-17 December redid only the 16 candidates and possibles, plus Gaia BH27; this run redoes all 276 with the same four changes:

- the corrected error model: a free offset per survey with a 3.5 mas prior, a 2.7 mas Pan-STARRS1 season floor, and errors raised where a data set's own best orbit cannot explain its scatter;
- Gaia DR4 transit velocities and public survey spectra (`longarc rv`);
- the wider neighbour warnings of `longarc vet`;
- positions measured on the survey images for the candidates and possibles with a close neighbour.

The files of the December run were not on this machine, so the target list was rebuilt with `longarc catalog` and `longarc select`, whose defaults are the December cuts. It again has 276 targets (257 acceleration and 19 orbit solutions) and contains all 16 stars the December report names. The comparison is with the December report: its class counts, its 200 stars with a black hole ruled out, and its 16 named stars. The December class of each of the other 260 stars is not known, only that it was unresolved or ordinary.

Ranges are the values within 9 of the best chi-squared (about 3 sigma). Every number below comes from the tables listed at the end.

## Result

- **No new credible black hole.** There are four candidates:
  - Gaia BH6 is the only one without a warning, as in December and in the follow-up.
  - 242038621364388736 is a candidate again with image positions, with the same eight warnings as in the follow-up, which judged it not credible.
  - Two candidates are new, and neither holds up. 4155995765091970816 has a lower mass-function limit of 9,082 Msun, more than any star or stellar black hole. Its orbit rests on two Pan-STARRS1 yearly means from 2009-10, in a field 1.3 degrees from the Galactic plane. 1752109750670249728 is a candidate only with ZTF, and only after the 15 ZTF exposures that the top-up recovered. Its Gaia errors had to be raised 2.4 times.
- **Fewer stars have a black hole ruled out: 182 against 200.** This counts the stars whose upper mass function is below 1.3 Msun, December's bar. 167 have it below 1 Msun, the `dark_heavy_excluded` of `longarc summarize`. The loss comes from the corrected error model, which widens the allowed range; velocities add one. Among the 260 stars the December report does not name, 179 are ruled out against December's 200.
- **Classes:**

| Class | December | Positions only | With velocities (final) |
|---|---|---|---|
| candidate | 4 | 4 | 4 |
| possible | 12 | 12 | 10 |
| unresolved | 135 | 166 | 166 |
| ordinary | 125 | 94 | 96 |
| no orbit | 0 | 0 | 0 |
| black hole ruled out (upper mass function below 1.3 Msun) | 200 | 181 | 182 |
| heavy dark companion excluded (below 1 Msun) | | 165 | 167 |

The "positions only" column already uses image positions for the three stars with a close neighbour (below).

- **Six possibles are new.** The most interesting, 463950583594458752, does not hold up. Its 39 Gaia transit velocities fall by about 4 km/s a year from 2015 to 2020, and with them the fit prefers an orbit at the scan's 20,000-day limit with a best mass function of 65 Msun. A later refit that adds old catalogue positions (2MASS 1997, UCAC4 1999, URAT1 2013) rules that orbit out. The star becomes unresolved, 0.15 to 8.2 Msun, best 0.68 (details below). Each of the other five rests on one survey, has its eccentricity at the 0.95 edge of the grid, or both.
- **Of the 16 stars the December report names:**
  - Gaia BH6 is unchanged.
  - 242038621364388736 stays a candidate.
  - Four possibles stay possible: 3394406666569612288, 98824865314231040, 3388809465189364608 and 133852831875492992.
  - The other ten are unresolved or ordinary, as in the follow-up.
  - Three have a heavy dark companion excluded.
- **Velocities:**
  - Every target has Gaia DR4 transit velocities, 38 per star on the median, and 31 also have survey spectra.
  - They enter the fit for 260 stars.
  - They follow the predicted curve for 13 stars, narrow the allowed orbits for 22 and decide nothing for 225.
  - They change nine classes, two of them of December stars: a candidate and a possible.

## Stars whose class changed

### The 16 stars the December report names

| Gaia DR4 source | G | December | Mass function in December, Msun | Positions | Class from positions | Class with velocities | Period, d | Mass function, Msun | Best | Heavy dark companion | Velocities |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 482419939396318208 (Gaia BH6) | 14.8 | candidate | 9.20 (7.76 to 10.8) | catalogue | candidate | candidate | 2563 to 2832 | 7.43 to 10.5 | 8.84 | required | none usable |
| 242038621364388736 | 14.4 | candidate | 3.53 (1.88 to 6.51) | images ps1 sdss ztf | candidate | candidate | 3744 to open | 2.38 to 14.2 | 7.33 | required | no decision |
| 3394406666569612288 | 15.2 | possible | 11.6 (0.10 to 20.9) | catalogue | possible | possible | 1579 to 2761 | 0.06 to 25.9 | 13.7 | open | no decision |
| 98824865314231040 | 14.1 | possible | 34.1 (0.66 to > 1000) | catalogue | possible | possible | 2624 to open | 0.34 to 960 | 10.1 | open | no decision |
| 3388809465189364608 | 14.3 | possible | 5.34 (0.00 to > 1000) | catalogue | possible | possible | 1579 to open | 0.06 to 3556 | 8.98 | open | narrows |
| 133852831875492992 | 13.6 | possible | 4.39 (0.00 to 166) | catalogue | possible | possible | 3744 to open | 0.23 to 69.9 | 4.14 | open | narrows |
| 3628160055495191424 | 15.2 | candidate | 125 (4.00 to 329) | catalogue | possible | unresolved | 2624 to open | 0.03 to 225 | 0.71 | open | narrows |
| 4199934925467347584 | 15.0 | candidate | 46.0 (21.7 to 102) | catalogue | unresolved | unresolved | 1662 to open | 0.11 to 17.1 | 0.37 | open | no decision |
| 4516395473150771200 | 15.3 | possible | 9.41 (0.96 to > 1000) | catalogue | unresolved | unresolved | 5620 to open | 0.16 to 24.1 | 1.23 | open | no decision |
| 4097660552872379776 | 13.8 | possible | 1.78 (0.18 to > 1000) | catalogue | unresolved | unresolved | 1748 to open | 0.13 to 47.9 | 1.12 | open | none usable |
| 981243385385638656 | 14.2 | possible | 7.45 (0.16 to 384) | catalogue | unresolved | unresolved | 1748 to open | 0.14 to 46.1 | 0.23 | open | narrows |
| 4125311144315240448 | 15.8 | possible | 2.34 (0.58 to 19.9) | catalogue | unresolved | unresolved | 3382 to open | 0.07 to 0.86 | 0.21 | excluded | no decision |
| 4065330581689528576 | 13.7 | possible | 10.1 (0.15 to 153) | images ps1 ztf | unresolved | unresolved | 1579 to open | 0.11 to 67.8 | 0.21 | open | none usable |
| 4590772933608978688 | 14.2 | possible | 3.49 (0.13 to 17.1) | catalogue | unresolved | unresolved | 1935 to open | 0.11 to 2.79 | 0.20 | open | no decision |
| 2161874301007967104 | 13.6 | possible | 2.16 (0.98 to 4.71) | catalogue | ordinary | ordinary | 2253 to 2761 | 0.16 to 0.59 | 0.29 | excluded | confirms |
| 5698135413709100032 | 14.2 | possible | 2.61 (0.03 to 15.1) | catalogue | possible | ordinary | 2253 to 7622 | 0.04 to 0.67 | 0.25 | excluded | narrows |

"Heavy dark companion" is "excluded" where the whole allowed range of the mass function is below 1 Msun, "required" where it is all above, "open" otherwise. Period and mass function are those of the fit with velocities where there are usable velocities.

Ten of the 16 changed class. The reasons:

- **The corrected error model (the class changes already with positions alone):**
  - Candidate to unresolved: 4199934925467347584.
  - Possible to unresolved: 4516395473150771200, 4097660552872379776, 981243385385638656, 4125311144315240448 and 4590772933608978688.
  - Possible to ordinary: 2161874301007967104. Its velocities follow the curve the astrometric orbit predicts, which confirms an ordinary companion.

  These stars use the downloads of the follow-up, which traced the same changes to the error model.
- **The error model and then velocities:**
  - 3628160055495191424, candidate to possible with positions, then to unresolved with velocities: its best mass function falls from 70 to 0.71 Msun.
  - 5698135413709100032, possible to ordinary with velocities: 53 transit velocities cap the mass function at 0.67 Msun.
- **Image positions:** 4065330581689528576, possible with catalogue positions (0.00 to 272 Msun), unresolved with image positions (0.11 to 67.8, best 0.21).
- **A different class with the same name:** 242038621364388736 is a candidate in December and now, but with catalogue positions it would be possible (0.91 to 7.66 Msun). Its image positions make it a candidate again (2.38 to 14.2). The follow-up explains why it is not believed: the class falls to ordinary without ZTF, it fits a point source 8 times worse than other stars on the ZTF images, and two brighter stars lie within 5.3 arcsec.

The follow-up also measured image positions for 4199934925467347584, 4516395473150771200 and 4125311144315240448. This run does not use them, because the task limits image positions to candidates and possibles with a neighbour warning, and all three are now unresolved. With them, 4516395473150771200 would join the excluded (0.06 to 0.43 Msun in the follow-up). The two counts would then be 183 and 168.

### Stars not named in December that are now candidates or possibles

| Gaia DR4 source | Rank | G | Gaia solution | Galactic latitude, deg | Positions | Class | Period, d | Eccentricity | Mass function, Msun | Best | Velocities |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4155995765091970816 | 101 | 14.0 | acceleration | 1.3 | catalogue | candidate | 13324 to open | 0.95 | 9082 to 190189 | 47930 | none usable |
| 1752109750670249728 | 242 | 14.2 | acceleration | -17.5 | catalogue | candidate | 8436 to open | 0.37 | 3.82 to 4564 | 37.9 | narrows |
| 3437676950252077184 | 1 | 15.9 | orbit | 3.5 | catalogue | possible | 1662 to 2624 | 0.95 | 0.00 to 95.8 | 31.5 | none usable |
| 3352144527679278464 | 4 | 18.1 | orbit | 2.3 | catalogue | possible | 1579 to 16324 | 0.95 | 0.00 to 9.84 | 2.73 | none usable |
| 5667321879511153792 | 145 | 15.2 | acceleration | 27.3 | catalogue | possible | 2624 to open | 0.69 | 0.13 to 98.6 | 4.81 | no decision |
| 4115847888266116352 | 153 | 16.6 | acceleration | 10.1 | images ps1 ztf | possible | 2142 to 4587 | 0.95 | 0.00 to 68.6 | 5.28 | no decision |
| 4305376720501915264 | 170 | 15.1 | acceleration | -6.4 | catalogue | possible | 2905 to open | 0.69 | 0.06 to 9.71 | 2.04 | no decision |
| 463950583594458752 | 218 | 13.8 | acceleration | -1.7 | catalogue | possible | 4826 to open | 0.44 | 0.28 to 5157 | 65.1 | confirms |

Rank is the order of `longarc select`. The eccentricity is that of the best fit to positions; 0.95 is the edge of the grid. In December these eight were unresolved or ordinary; which one is not known, so neither is the exact reason each moved. Two things moved them. The corrected error model lets a star with an open period and a large best mass function reach "possible" (best value at least 1.7 Msun). And the ZTF data now run to the end of 2026. What each one rests on:

- **4155995765091970816 (candidate).** Not credible; [figure](figures/rerun/orbit_s4155995765091970816.png).
  - The lower limit, 9,082 Msun, is impossible for a stellar companion.
  - Gaia, the later Pan-STARRS1 means and ZTF lie on one smooth track. The orbit turns only to reach the Pan-STARRS1 means of 2009 and 2010, which lie 50 to 170 mas off that track.
  - Without Pan-STARRS1 the class is unresolved.
  - The joint fit costs 34 in Gaia's chi-squared against Gaia alone, and Gaia's errors had to be raised 1.7 times.
  - The star is 1.3 degrees from the plane with RUWE 2.6, so a cross-match or blending error in the early Pan-STARRS1 catalogue is the likely cause.
  - Its velocities cannot be used: at 7500 K it is too hot for template velocities.
- **1752109750670249728 (candidate).** Fragile; [figure](figures/rerun/orbit_s1752109750670249728.png).
  - The first fit gave it "possible", 0.67 to 700,000 Msun, with 267 ZTF exposures. The top-up added 15, and the class rose to candidate.
  - Without ZTF it is unresolved, and Gaia's errors had to be raised 2.4 times.
  - The period is open. The lower limit of 3.8 Msun comes from the curvature traced by one SDSS epoch in 2000, the flat Pan-STARRS1 means of 2009-14, and ZTF to 2026.
  - Its 38 Gaia velocities are flat at about -15 km/s and narrow the period to above 8436 d. They cannot test the orbit (0.6 +/- 0.8 of the predicted curve).
- **463950583594458752 (possible in this run; unresolved with old positions).** [Figure from this run](figures/rerun/orbit_s463950583594458752.png); [figure with old positions](figures/rerun/orbit_s463950583594458752_archival.png).
  - Its astrometry turns over smoothly from Pan-STARRS1 through Gaia to ZTF. It is unresolved without Pan-STARRS1 and also without ZTF.
  - The 39 Gaia velocities (median error 10 km/s) fall by about 4 km/s a year between 2015 and 2020. The first half-year mean is near 0 km/s, but with an error of 8.5 km/s. With the velocities, the best fit moves to a 20,000-day orbit with mass function 65 Msun. On the best orbit from positions alone (2.2 Msun) the velocities change 3.4 +/- 0.7 times more than a dark companion would cause.
  - **Light from the companion cannot explain that factor.** An earlier version of this report said it could. Light from a companion makes the star's own orbit larger than the photocentre's, so the true mass function would be about 3.4 cubed times 2.2, near 85 Msun. That is far too heavy for a companion faint enough to hide beside a 6050 K star.
  - **Refit with old positions.** This was done on 18 December, outside the uniform run; the work files are listed under Files.
    - 2MASS (1997.8, 20 mas from 241 Gaia reference stars), UCAC4 (1999.3, 42 mas) and URAT1 (2013.4, 9 mas) were tied to Gaia as `longarc run --extra tmass ucac4 urat1` does. No data set needed its errors raised.
    - The orbits this run allows disagree by up to 1.5 arcsec about where the star was in 1999. Only 27 of the 301 agree with both 2MASS and UCAC4.
    - The star becomes unresolved. The best period is 18.7 yr; the period is at least 10.8 yr and still open above. The mass function is 0.15 to 8.2 Msun with velocities, best 0.68.
    - The heavy 20,000-day orbit is worse by 25 in chi-squared with all data. 2MASS contributes 13. The Gaia transits contribute 15, because they cannot take the proper motion that orbit then needs.
  - **2MASS carries most of this.**
    - Without it (UCAC4 and URAT1 only) the star stays possible, 0.23 to 112 Msun.
    - With the 2MASS error raised from 20 mas to the catalogue's 60 mas, it is possible, 0.20 to 72 Msun.
    - The 20 mas is supported by the seven comparison stars of the star's brightness, which scatter by 15 and 24 mas.
  - **The velocity trend does not come from the template.** The RVS pipeline's template was 5500 K, [Fe/H] -0.75. Re-measured with a template at Gaia's own parameters for the star (6049 K, log g 4.09, [M/H] +0.19), the transit velocities move by a median of 0.9 km/s. The trend is the same in every version, -4.2 to -4.4 km/s a year (+/- 0.7 to 0.8), and -3.9 +/- 0.8 in DPAC's published transit velocities.
  - **A smaller excess remains.** On the orbits the old positions allow, the velocities change 2.5 +/- 0.55 times more than a dark companion would cause. That is about 2.7 sigma, with the velocity errors already raised 1.5 times. Three explanations are left: noise beyond the quoted errors, a third star, or a 2MASS position about 3 sigma off.
  - **What would settle it:**
    - One spectrum good to 1 km/s now would test both the orbit and the trend.
    - The 1953 Palomar plates would check the 2MASS position independently.
- **3437676950252077184 (possible, rank 1).** Probably spurious; [figure](figures/rerun/orbit_s3437676950252077184.png).
  - Gaia's own orbit for it has a period of 7.1 yr and a size of 17.7 mas, which would mean a mass function near 300 Msun. The fit to the epoch data finds an orbit of 6.5 mas.
  - The period closes only with the surveys, at an eccentricity at the edge of the grid.
  - Without ZTF it becomes a candidate.
  - Its velocities are unusable (template at the edge of the library).
- **3352144527679278464 (possible).** Weak; [figure](figures/rerun/orbit_s3352144527679278464.png). G 18.1. It is "possible" only because its best value (2.73) is above 1.7. Its lower limit is 0, its eccentricity is at the grid edge, and the ZTF errors had to be raised 1.2 times. Gaia has only two transit velocities, with 150 km/s errors.
- **5667321879511153792 (possible).** [Figure](figures/rerun/orbit_s5667321879511153792.png). Period open, 0.13 to 98.6 Msun. It is unresolved without Pan-STARRS1 and also without ZTF. Its velocities are too imprecise to test the orbit (2.7 +/- 1.4 of the predicted curve; median error 86 km/s).
- **4115847888266116352 (possible, image positions).** [Figure](figures/rerun/orbit_s4115847888266116352.png).
  - A Gaia source 0.74 arcsec away is 3.6 mag fainter.
  - With catalogue positions the best mass function was 54 Msun (0 to 137). With image positions it is 4.9 (0 to 21.5), and 5.3 (0 to 68.6) with velocities.
  - Without ZTF it is unresolved with a heavy companion excluded (upper limit 0.98).
  - The eccentricity is at the grid edge, and the Gaia and ZTF errors had to be raised 2.1 and 1.4 times.
- **4305376720501915264 (possible).** [Figure](figures/rerun/orbit_s4305376720501915264.png).
  - The cleanest astrometry of the new possibles: Gaia's 28 mas curve and the turning point in the Pan-STARRS1 means of 2009-14.
  - It has only 24 ZTF exposures, and without Pan-STARRS1 it is unresolved.
  - The velocities scatter by about +/-60 km/s and cannot test the orbit (1.6 +/- 1.3).

### Classes changed by velocities

| Gaia DR4 source | G | Class from positions | Class with velocities | Period from positions, d | Period with velocities, d | Mass function from positions, Msun | With velocities, Msun | Velocities | Transits |
|---|---|---|---|---|---|---|---|---|---|
| 2876777895250576128 | 13.9 | ordinary | unresolved | 2253 to 15516 | 2253 to open | 0.13 to 1.52 | 0.14 to 1.85 | confirms | 41 |
| 5698135413709100032 | 14.2 | possible | ordinary | 2036 to 12664 | 2253 to 7622 | 0.03 to 16.8 | 0.04 to 0.67 | narrows | 53 |
| 1929319688987093376 | 13.5 | unresolved | ordinary | 2142 to open | 2253 to 12037 | 0.08 to 2.58 | 0.09 to 0.64 | confirms | 69 |
| 4277422388957336832 | 13.7 | unresolved | ordinary | 1501 to open | 1501 to 14748 | 0.05 to 2.36 | 0.05 to 1.05 | narrows | 36 |
| 2187284530116183168 | 14.2 | ordinary | unresolved | 1935 to 6221 | 2036 to open | 0.04 to 0.79 | 0.04 to 0.79 | narrows | 45 |
| 3105717794072920064 | 14.1 | unresolved | ordinary | 1839 to open | 1839 to 18069 | 0.06 to 0.25 | 0.06 to 0.18 | narrows | 41 |
| 3628160055495191424 | 15.2 | possible | unresolved | 2905 to open | 2624 to open | 0.03 to 456 | 0.03 to 225 | narrows | 28 |
| 1097501896615834752 | 13.6 | unresolved | ordinary | 2036 to open | 2036 to 5620 | 0.03 to 27.1 | 0.03 to 0.31 | narrows | 62 |
| 1832188522567606528 | 14.8 | ordinary | unresolved | 2036 to 14748 | 2036 to open | 0.05 to 0.80 | 0.05 to 0.99 | narrows | 54 |

Four stars close their period with velocities and become ordinary. Three open it, because the velocities allow longer periods than the positions do, and become unresolved. None of these seven is near a black hole: the largest upper limit is 1.85 Msun.

### Unresolved and ordinary

December had 135 unresolved and 125 ordinary; the rerun has 166 and 96. The December class of each star is not known, so this can only be compared in total. The direction is what the corrected error model does: wider ranges leave more periods open. Of the 166 unresolved, 92 have a heavy companion excluded all the same, and 100 have their upper limit below 1.3 Msun.

## A black hole ruled out

| | December | This run |
|---|---|---|
| Upper mass function below 1.3 Msun | 200 (112 ordinary, 88 unresolved) | 182 (82 ordinary, 100 unresolved) |
| of which among the 260 not named in December | 200 | 179 |
| Below 1.0 Msun (`dark_heavy_excluded`) | | 167 (75 ordinary, 92 unresolved) |
| Not ruled out (1.3 Msun bar) | 76 (16 candidates and possibles, 47 unresolved, 13 ordinary) | 94 (14 candidates and possibles, 66 unresolved, 14 ordinary) |

The revised count of `dark_heavy_excluded` is 167. It would be 168 with the follow-up's image positions for 4516395473150771200. Positions alone give 165 below 1.0 Msun and 181 below 1.3, so velocities add two and one.

## Positions from the images

Three candidates or possibles carry the warning "neighbour within 4 arcsec less than 4 mag fainter". None carries "star of similar brightness within 6 arcsec". For each, `longarc images --surveys ps1 ztf --only <name>` measured the images, and `longarc run --images ps1 sdss ztf` refitted it. The two December stars reuse the follow-up's measurements: the command skips images already measured, and the SDSS measurements of 242038621364388736 are those of the follow-up.

| Gaia DR4 source | Neighbour | Images measured: Pan-STARRS1, ZTF | Catalogue positions | Image positions |
|---|---|---|---|---|
| 242038621364388736 | 3.7 arcsec, 1.2 mag brighter | 120 (49 unusable), 299 | possible; mass function 0.89 to 9.55, best 3.26 | candidate; 2.70 to 15.8, best 7.93 |
| 4065330581689528576 | 1.4 arcsec, 3.8 mag fainter | 77 (26 unusable), 31 | possible; 0.00 to 272, best 4.45 | unresolved; 0.11 to 67.8, best 0.21 |
| 4115847888266116352 | 0.74 arcsec, 3.6 mag fainter | 71 (6 unusable), 300 | possible; 0.00 to 137, best 53.6 | possible; 0.00 to 21.5, best 4.89 |

Mass functions in Msun, from positions alone. The first two reproduce the follow-up. On the images 4115847888266116352 fits a point source as well as other stars of its flux do (ratio 0.93 on Pan-STARRS1, 0.97 on ZTF). Its best orbit is a thin ellipse (axis ratio 0.11) whose long axis lies 24 degrees from the direction of the neighbour; the vetting does not flag it as a blend. The class stays possible.

## Velocities

- **Coverage:** `longarc rv` found Gaia DR4 transit velocities for all 276 targets; where they are used there are 8 to 78 per star, 38 on the median. Survey spectra exist for 31 stars: LAMOST low and medium resolution, GALAH, BOSS and APOGEE.
- **Not usable for 16 stars:**
  - seven are at 7250 K or hotter, too hot for template velocities;
  - eight have a template clipped at the edge of the library, Gaia BH6 among them;
  - 3352144527679278464 has only two transits.
- **Survey timeouts:** for ten stars a survey query timed out during the first fetch. They were fetched again, with no error the second time.
- **Verdicts:** velocities confirm the predicted curve for 13 stars and narrow the allowed orbits for 22. For 225 they are too imprecise to decide.

## Limits

- **Comparison with December:**
  - The December class is known only for the 16 stars the report names. For the other 260, only totals can be compared.
  - The target list was rebuilt from the Gaia DR4 tables with the December cuts. It has the same count and all 16 named stars, but whether it matches December star for star cannot be checked without the December files.
- **ZTF coverage:**
  - Each star is limited to 300 ZTF exposures.
  - After the top-up, 223 exposures are still refused by the server, spread over 112 stars, and 13 are no longer on the server. That is under 0.3 per cent of the ZTF data.
  - One star, 4305376720501915264, has only 24 ZTF exposures.
- **Image positions** were measured for three stars only.
- **Classes that rest on one survey:** 1752109750670249728 went from possible to candidate when the top-up added 15 ZTF exposures to its 267. Classes that rest on one survey can change with a handful of exposures, and 10 of the 14 candidates and possibles carry a flag "class is ... without" one survey.
- **The eccentricity grid** stops at 0.949. Seven of the 14 candidates and possibles carry the flag "eccentricity at the edge of the grid".
- **Old catalogue positions are not in the uniform run.** 2MASS, UCAC4 and URAT1 (`--extra tmass ucac4 urat1`) were added afterwards for one star only, 463950583594458752, where they change the class from possible to unresolved. The class counts above do not include that change. Other stars with an open period may change the same way; they were not refitted.

## What went differently from the plan

- **The December files were not on this machine.** The comparison is therefore with the December report, and the target list was rebuilt (`longarc catalog`: 135,697 acceleration and 41,883 orbit rows; `longarc select`: 276 targets).
- **The 16 named stars reuse the downloads of the follow-up** in `work/`. They were copied, not moved, and Gaia BH6 was renamed to its source-id name. `work/` and the follow-up's files in `docs/` are untouched.
- **The run went in stages.** A pilot of 35 stars (19 new and the 16 named) ran first, to time the downloads.
- **The work folder moved to `V:`** because `C:` was nearly full.
- **ZTF was slower than planned.** The 241 remaining stars took 14.9 hours with `--jobs 4`, against a projected 10. IRSA refused 4 to 6 per cent of ZTF exposures, against 3 per cent in the pilot. The downloader's defaults were kept, and `longarc topup` recovered 4,145 exposures for 199 stars in 58 minutes.
- **Running times:**
  - `longarc rv`: 8.4 hours for 276 stars, run alongside the downloads.
  - The refit of all 276 with velocities: 59 minutes.
  - The image measurement: 45 minutes, nearly all for 4115847888266116352.
- **The first fits had no velocities.** `longarc rv` deletes `result.json` for each star it fetches, so every star was refitted with `--no-download --force` after it finished.

## Files

- `docs/tables/rerun_dec2026_results.csv`: all 276 targets.
  - Contents: the December class and mass function for the 16 named stars; class from positions and with velocities; period and mass-function ranges from positions and with velocities; `dark_heavy_excluded`; velocity verdict; vetting flags.
  - `class_changed` is true where the final class differs from December's. For the 260 not named it is true where the star is now a candidate or possible.
- `docs/tables/rerun_dec2026_vetting.csv`: `longarc vet` for the 16 stars that are candidates or possibles by positions or with velocities. 4065330581689528576 is no longer among them; its flags with catalogue positions are in the follow-up.
- `docs/figures/rerun/`: orbit figures (`longarc plot`) for the 14 candidates and possibles, and for 4065330581689528576. `orbit_s463950583594458752_archival.png` is the refit with old positions and re-measured velocities, drawn with `plots.plot_target`. `longarc plot` has no `--extra` option and would leave the old positions out.
- `V:\THARI_PC\Research\longarc\s4639_archival\`: the refits of 463950583594458752, one folder per variant, with a `README.md` that tabulates them. The variants are with and without each old catalogue, the 2MASS error at 60 mas, and two re-measured velocity templates. `rv_templates_compared.csv` compares the transit velocities transit by transit.
- `V:\THARI_PC\Research\longarc\dec2026_rerun\`, 4.5 GB: the work folder.
  - `targets.csv`, `results.csv` and `vetting.csv`.
  - Every star's downloads, velocities, image measurements and fits.
  - `pilot.csv` and `pilot_results.csv` from the pilot.
  - `rv_retry.csv`, the ten stars whose velocities were fetched again.
  - `rerun_tables.py` and `report_tables.py`, the scripts that compare with the December report and build the tables of this report.
- `logs/rerun_*.log`: the logs of every step.
