# Follow-up of the December 2026 black-hole short list: velocities, image positions and a corrected error model

Run on 16-17 December 2026 with `longarc` 0.2.0, on the 16 candidates and possibles of the December search and on Gaia BH27 as a known system. The December report named two things that would settle its open cases: radial velocities, and positions measured on the survey images for the stars with a close neighbour. Both are now in the package and were applied. A third change came out of testing them: the error model of the December run was too optimistic, and it has been corrected.

Ranges are the values within 9 of the best chi-squared (about 3 sigma). Every number below comes from the tables listed at the end.

## Result

- **No new black hole.** The two candidates that hold up are the two already known, Gaia BH6 and Gaia BH27. BH6 has no warning. BH27 has two, neither against its orbit: an equally bright star 5.4 arcsec away, which the image positions take care of, and Pan-STARRS1 errors raised 1.2 times.
- **The published orbit of Gaia BH27 is reproduced.** With positions measured on the Pan-STARRS1, SDSS and ZTF images the period is 6004 d (5880 to 6126) against 5945 +/- 28 d in the discovery paper, and eccentricity, inclination, orbit size and mass function agree within the errors (table below). In December the period was 5589 d (5423 to 5759), and the published value lay outside that range.
- **Image positions settled two of the three stars with a blend warning.** Gaia DR4 4199934925467347584 had a mass function of 22 to 102 Msun in December. Its catalogue positions sit 43 mas (Pan-STARRS1) and 80 mas (ZTF) from its image positions, towards a neighbour 1.9 arcsec away. The corrected error model alone widens the range to 0.11 to 18 Msun; with image positions it is 0.10 to 1.9 Msun, best value 0.23, for an orbit 1.6 mas in size. For 4516395473150771200 the upper limit falls from above 1000 Msun in December, and 32 with the corrected error model, to 0.43: no heavy dark companion.
- **Two more stars had neighbours the December warning missed.** 4125311144315240448 has one 3.2 mag fainter at 2.2 arcsec, which pulls its catalogue positions by 13 and 19 mas; with image positions its upper limit falls from 0.86 to 0.48 Msun. 4065330581689528576, in a crowded bulge field, goes from possible to unresolved, with the best mass function down from 4.5 to 0.21 Msun. The vetting now warns of both kinds of neighbour.
- **The third, 242038621364388736, is still a candidate on paper and should not be believed.** Its mass function is 2.4 to 14 Msun, but the fit needs an eccentricity of 0.9 with periastron at the end of Gaia's coverage, Gaia's errors had to be raised 2.1 times, on ZTF images the star fits a point source 8 times worse than stars of its brightness do, the class falls to ordinary without ZTF, and two stars brighter than the target sit 3.7 and 5.3 arcsec away.
- **Gaia's own velocities decided two stars and narrowed four.** 5698135413709100032 goes from possible to ordinary: 53 transit velocities with errors near 20 km/s close the period and cap the mass function at 0.67 Msun. For 2161874301007967104 the velocities follow the curve the astrometric orbit predicts (chi-squared gain 13.7), which confirms an ordinary companion. For seven stars the velocities decide nothing, six of them because the transit errors are 49 to 110 km/s; four stars have no usable velocity.
- **The December error bars were too small.** With companion orbits added to the real data of 12 single stars, the true mass function lay inside the allowed range in 101 of 108 trials, where about 3 sigma should give 107 or 108. Three terms were missing: an offset between each survey and Gaia for one star (3.5 mas), an error shared by a Pan-STARRS1 season (2.7 mas), and a check that raises the errors of a data set its own best orbit cannot explain. With them the true mass function lies inside the range in all 324 fits of the repeated test. The price is five fewer black holes of 72 classed candidate.
- **Where the 16 stand now.** One solid candidate (Gaia BH6), one candidate not to be believed, four with a heavy dark companion excluded (upper mass function below 1 Msun), and ten open. Of the December classes, two of the three unknown candidates and eight of the twelve possibles are no longer candidates or possibles.
- **New spectra would decide most of the open ones, but not the remaining candidate.** Three spectra of 1 km/s over two years would show the orbital motion of 242038621364388736 for 1 per cent of its allowed orbits. For 3394406666569612288 and 98824865314231040 they would tell a heavy companion from a light one in 90 and 98 per cent of cases (last table).

## Gaia BH27 against the discovery paper

The paper (arXiv:2612.05617) fits Gaia DR4 epoch astrometry with positions measured on SDSS, Pan-STARRS1, DECam and CFHT images and ZTF catalogue positions. This fit uses the same Gaia data, image positions from SDSS, Pan-STARRS1 and ZTF, and no DECam or CFHT.

| | This work, catalogue positions | This work, image positions | Paper |
|---|---|---|---|
| Period, d | 5705 (5481 to 5942) | 6004 (5880 to 6126) | 5945 +/- 28 |
| Eccentricity | 0.117 | 0.132 (0.107 to 0.156) | 0.130 +/- 0.005 |
| Inclination, deg | | 52.3 (51.6 to 52.9) | 52.6 +/- 0.3 |
| Orbit size, mas | | 94.2 (92.2 to 96.3) | 95.1 +/- 0.6 |
| Mass function, Msun | 7.49 (6.22 to 8.90) | 6.85 (5.95 to 7.82) | 7.03 +/- 0.24 |
| Companion for a 1.1 Msun white dwarf, Msun | | 8.7 (7.8 to 9.7) | 8.88 +/- 0.26 |
| Chi-squared of the Gaia transits | | 94 for 114 | 94 for 114 |
| Exposures: SDSS, Pan-STARRS1, ZTF | 1, 43, 294 | 6, 48, 292 | 6, 41, 3479 |

The ranges here are about 3 sigma, so one sigma on the period is about 41 d against the paper's 28 d. The paper has DECam and CFHT positions and ten times as many ZTF exposures; this fit is limited to 300 ZTF exposures per star. On Pan-STARRS1 images the control stars scatter by 15.2 mas (paper: about 16) and on SDSS by 9.4 mas per exposure (paper: 9 in r, 7 in i). The catalogue position of BH27 in Pan-STARRS1 sits 11.4 +/- 3.2 mas (median; mean 9.1) from the image position, towards a star of equal brightness 5.4 arcsec away; the paper found its Pan-STARRS1 catalogue positions off by 9.0 +/- 3.5 mas in right ascension.

## The short list now

| Gaia DR4 source | G | December | Positions | Class from positions | Class with velocities | Period, d | Mass function, Msun | Best | Heavy dark companion |
|---|---|---|---|---|---|---|---|---|---|
| 4557629495620225792 (Gaia BH27) | 17.9 | known | images | candidate | none usable | 5880 to 6126 | 5.95 to 7.82 | 6.85 | candidate |
| 482419939396318208 (Gaia BH6) | 14.8 | candidate | catalogue | candidate | none usable | 2563 to 2832 | 7.43 to 10.5 | 8.84 | candidate |
| 242038621364388736 | 14.4 | candidate | images | candidate | candidate | 3744 to open | 2.38 to 14.2 | 7.33 | candidate, not credible |
| 4199934925467347584 | 15.0 | candidate | images | unresolved | unresolved | 1662 to open | 0.10 to 1.88 | 0.23 | open |
| 4516395473150771200 | 15.3 | possible | images | unresolved | unresolved | 4098 to open | 0.06 to 0.43 | 0.12 | excluded |
| 3628160055495191424 | 15.2 | candidate | catalogue | possible | unresolved | 2624 to open | 0.03 to 225 | 0.71 | open |
| 2161874301007967104 | 13.6 | possible | catalogue | ordinary | ordinary | 2253 to 2761 | 0.16 to 0.59 | 0.29 | excluded |
| 4590772933608978688 | 14.2 | possible | catalogue | unresolved | unresolved | 1935 to open | 0.11 to 2.79 | 0.20 | open |
| 3394406666569612288 | 15.2 | possible | catalogue | possible | possible | 1579 to 2761 | 0.06 to 25.9 | 13.7 | open |
| 98824865314231040 | 14.1 | possible | catalogue | possible | possible | 2624 to open | 0.34 to 960 | 10.1 | open |
| 4125311144315240448 | 15.8 | possible | images | unresolved | unresolved | 1839 to open | 0.06 to 0.48 | 0.11 | excluded |
| 4097660552872379776 | 13.8 | possible | catalogue | unresolved | none usable | 1748 to open | 0.13 to 47.9 | 1.12 | open |
| 981243385385638656 | 14.2 | possible | catalogue | unresolved | unresolved | 1748 to open | 0.14 to 46.1 | 0.23 | open |
| 133852831875492992 | 13.6 | possible | catalogue | possible | possible | 3744 to open | 0.23 to 69.9 | 4.14 | open |
| 3388809465189364608 | 14.3 | possible | catalogue | possible | possible | 1579 to open | 0.06 to 3556 | 8.98 | open |
| 4065330581689528576 | 13.7 | possible | images | unresolved | none usable | 1579 to open | 0.11 to 67.8 | 0.21 | open |
| 5698135413709100032 | 14.2 | possible | catalogue | possible | ordinary | 2253 to 7622 | 0.04 to 0.67 | 0.25 | excluded |

"Positions" says whether image positions were used. "Heavy dark companion" is "excluded" where the whole allowed range of the mass function is below 1 Msun, "candidate" where it is all above, "open" otherwise. An open period keeps a star's class at "unresolved" even where a heavy companion is excluded.

Warnings from `longarc vet` (each star again without each survey, neighbours, error checks, velocity checks):

- **4557629495620225792 (Gaia BH27)**: star of similar brightness within 6 arcsec; ps1 errors raised 1.2 times: the best orbit does not explain their scatter.
- **482419939396318208 (Gaia BH6)**: none.
- **242038621364388736**: class is ordinary without ztf; neighbour within 4 arcsec less than 4 mag fainter; Gaia errors raised 2.1 times: the best orbit does not explain their scatter; period open; eccentricity at the edge of the grid; class is possible with catalogue positions; on ztf images the star fits a point source 8 times worse than stars of its flux; velocities too imprecise to test the best orbit (scale -0.2 +/- 0.5).
- **4199934925467347584**: neighbour within 4 arcsec less than 4 mag fainter; ztf errors raised 1.1 times: the best orbit does not explain their scatter; period open; velocity errors raised 1.6 times: the orbit does not explain their scatter; velocities too imprecise to test the best orbit (scale 0.1 +/- 1.1).
- **4516395473150771200**: neighbour within 4 arcsec less than 4 mag fainter; orbit is a line on the sky pointing at the neighbour (6 deg off): blend; period open; velocities too imprecise to test the best orbit (scale 4.5 +/- 4.1).
- **3628160055495191424**: class is unresolved without ps1; period open; eccentricity at the edge of the grid; class is unresolved with velocities.
- **2161874301007967104**: none.
- **4590772933608978688**: period open; velocities too imprecise to test the best orbit (scale 1.4 +/- 1.2).
- **3394406666569612288**: eccentricity at the edge of the grid; velocity errors raised 1.4 times: the orbit does not explain their scatter; velocities too imprecise to test the best orbit (scale 0.8 +/- 0.8).
- **98824865314231040**: period open; eccentricity at the edge of the grid; velocities exclude the best astrometric orbit (0.05 +/- 0.05 of its predicted curve).
- **4125311144315240448**: neighbour within 4 arcsec less than 4 mag fainter; orbit is a line on the sky pointing at the neighbour (2 deg off): blend; period open; velocities too imprecise to test the best orbit (scale 0.7 +/- 5.8).
- **4097660552872379776**: period open.
- **981243385385638656**: class is possible without ztf; period open.
- **133852831875492992**: class is unresolved without ztf; period open; velocity errors raised 1.6 times: the orbit does not explain their scatter; velocities too imprecise to test the best orbit (scale -0.8 +/- 1.0).
- **3388809465189364608**: class is unresolved without ps1; period open; velocity errors raised 1.4 times: the orbit does not explain their scatter; velocities too imprecise to test the best orbit (scale 0.8 +/- 2.5).
- **4065330581689528576**: neighbour within 4 arcsec less than 4 mag fainter; Gaia errors raised 1.4 times: the best orbit does not explain their scatter; period open; class is possible with catalogue positions.
- **5698135413709100032**: class is unresolved without ztf; eccentricity at the edge of the grid; class is ordinary with velocities; velocities exclude the best astrometric orbit (0.06 +/- 0.09 of its predicted curve).

## Four orbits

In each figure: a and b, sky offsets against time with the best orbit; c, chi-squared against trial period; d, velocities with the curves of all allowed orbits. Blue is Gaia, orange the surveys, green the velocities.

![Orbit of Gaia BH27](figures/orbit_bh27.png)

Gaia BH27 with image positions. Gaia alone (blue, panel c) leaves the period open above 10 years; the surveys, reaching back to 2000 with SDSS, close it.

![Orbit of Gaia DR4 4199934925467347584](figures/orbit_s4199934925467347584.png)

4199934925467347584 with image positions: what was a 46 Msun candidate is an orbit of 1 mas.

![Orbit of Gaia DR4 5698135413709100032](figures/orbit_s5698135413709100032.png)

5698135413709100032. With velocities (green, panel c) the long periods that positions allow are excluded, and with them the heavy companions.

![Orbit of Gaia DR4 242038621364388736](figures/orbit_s242038621364388736.png)

242038621364388736, the candidate not to be believed. The fit puts periastron of an orbit with eccentricity 0.9 at the end of Gaia's coverage in 2019; the ZTF points after it scatter by more than their errors.

## Positions from the images

**What was measured.** For BH27 and five stars with a neighbour, every star on the Pan-STARRS1 warps, SDSS frames and ZTF science images was fitted with a point-spread function measured on the same image, together with every Gaia source whose light reaches it. A neighbour that Gaia measures is held at the position Gaia predicts for that date and only its brightness is fitted. Images measured: 77 to 233 Pan-STARRS1 warps per star, 300 ZTF exposures (31 for the star with fewest), and 8 SDSS frames each for the two stars SDSS covers.

**Does it remove the pull of a neighbour?** Tested on single stars of the same fields that have a neighbour of their own (17 to 150 per field) and good Gaia astrometry, so their true positions are known. The table gives how far the measured position lies from the Gaia position, along the direction to the neighbour, averaged over stars. The field of BH27 has too few such stars.

| Field of | Survey | Stars | Catalogue positions, mas | Image positions, mas | Image scatter along / across, mas |
|---|---|---|---|---|---|
| 4516395473150771200 | Pan-STARRS1 | 150 | +38.7 +/- 8.3 | -0.1 +/- 0.8 | 21 / 20 |
| 4516395473150771200 | ZTF | 149 | +57.2 +/- 10.6 | +2.0 +/- 2.8 | 55 / 51 |
| 4199934925467347584 | Pan-STARRS1 | 150 | +31.5 +/- 6.4 | +1.0 +/- 1.2 | 23 / 21 |
| 4199934925467347584 | ZTF | 139 | +47.5 +/- 8.7 | -0.3 +/- 7.0 | 51 / 44 |
| 242038621364388736 | Pan-STARRS1 | 17 | +12.6 +/- 14.4 | +1.0 +/- 1.0 | 17 / 16 |
| 242038621364388736 | ZTF | 19 | +37.6 +/- 9.5 | -2.4 +/- 6.2 | 37 / 33 |
| 4065330581689528576 | Pan-STARRS1 | 150 | +31.1 +/- 10.3 | +2.4 +/- 3.9 | 49 / 46 |
| 4065330581689528576 | ZTF | 97 | +75.0 +/- 19.8 | -4.2 +/- 13.6 | 88 / 86 |
| 4125311144315240448 | Pan-STARRS1 | 150 | +31.1 +/- 6.6 | -0.2 +/- 0.9 | 25 / 24 |
| 4125311144315240448 | ZTF | 150 | +55.7 +/- 7.8 | +1.2 +/- 3.6 | 72 / 64 |

Catalogue positions are pulled towards the neighbour by 13 to 75 mas on average. Image positions are consistent with zero in every case, within 2.4 mas where the error is below 4 mas. Their scatter along the neighbour direction is at most 16 per cent larger than across it; for catalogue positions it is 37 to 76 per cent larger.

**The targets themselves.** Catalogue minus image position along the direction to the neighbour, median over exposures:

| Gaia DR4 source | Neighbour | Pan-STARRS1, mas | ZTF, mas |
|---|---|---|---|
| 4557629495620225792 (Gaia BH27) | 5.4 arcsec, 0.1 mag brighter | +11.4 +/- 3.2 | +2.4 +/- 2.0 |
| 4199934925467347584 | 1.9 arcsec, 2.1 mag fainter | +42.5 +/- 5.7 | +79.8 +/- 4.2 |
| 4516395473150771200 | 2.1 arcsec, 2.9 mag fainter | +19.2 +/- 4.4 | +8.2 +/- 1.7 |
| 4125311144315240448 | 2.2 arcsec, 3.2 mag fainter | +13.4 +/- 2.9 | +19.3 +/- 1.3 |
| 4065330581689528576 | 1.4 arcsec, 3.8 mag fainter | +18.5 +/- 4.0 (13 exposures) | -1.7 +/- 10.3 |
| 242038621364388736 | 3.7 arcsec, 1.2 mag brighter | +24.6 +/- 6.9 | -28.5 +/- 4.4 |

The change of sign for the last star is one reason its ZTF image positions are not trusted: there the star fits the point-spread function 8 times worse than stars of the same brightness, with two brighter stars within 5.3 arcsec, and its errors were raised by the square root of that ratio. For 4065330581689528576 the larger gain is in coverage: the Pan-STARRS1 catalogue lists the star at 13 epochs, the images give 44.

| Gaia DR4 source | Image surveys | Catalogue positions | Image positions |
|---|---|---|---|
| 4557629495620225792 (Gaia BH27) | Pan-STARRS1 SDSS ZTF | candidate; period 5481 to 5942 d; mass function 6.22 to 8.90, best 7.49 | candidate; period 5880 to 6126 d; mass function 5.95 to 7.82, best 6.85 |
| 242038621364388736 | Pan-STARRS1 SDSS ZTF | possible; period 3056 to open d; mass function 0.89 to 9.55, best 3.26 | candidate; period 3744 to open d; mass function 2.70 to 15.8, best 7.93 |
| 4199934925467347584 | Pan-STARRS1 ZTF | unresolved; period 1662 to open d; mass function 0.11 to 18.1, best 0.41 | unresolved; period 1662 to open d; mass function 0.10 to 1.69, best 0.23 |
| 4516395473150771200 | Pan-STARRS1 ZTF | unresolved; period 5620 to open d; mass function 0.16 to 32.3, best 1.30 | unresolved; period 4097 to open d; mass function 0.06 to 0.43, best 0.13 |
| 4125311144315240448 | Pan-STARRS1 ZTF | unresolved; period 3382 to open d; mass function 0.07 to 0.86, best 0.21 | unresolved; period 1935 to open d; mass function 0.06 to 0.43, best 0.11 |
| 4065330581689528576 | Pan-STARRS1 ZTF | possible; period 1662 to open d; mass function 0.00 to 272, best 4.45 | unresolved; period 1579 to open d; mass function 0.11 to 67.8, best 0.21 |

**What it cannot do.** For 4516395473150771200 and 4125311144315240448 the best orbit with image positions is still a thin ellipse pointing within 6 and 2 degrees of the neighbour, 7 and 3 mas in size. Part of that signal may still be the neighbour. Both stars have a heavy companion excluded in any case. Next to a brighter star closer than about 3 arcsec, ZTF image positions are unbiased on average but scatter by about 110 mas. The Pan-STARRS1 mask files are not used (only empty pixels and a saturation level). No images were measured for the other 11 stars; none of them has a Gaia source within 6 arcsec less than 4 mag fainter.

## Velocities

**Sources.** Gaia DR4 RVS spectra give a chi-squared curve over velocity for every transit; the fit uses the mean and width of each curve. Public surveys (LAMOST, APOGEE, BOSS, SEGUE, GALAH, RAVE, Gaia-ESO) were searched and gave three LAMOST low-resolution and one medium-resolution velocity for two stars. DESI could not be queried.

**How they enter.** One orbit is fitted to positions and velocities together. The astrometric orbit fixes the velocity curve of a dark companion except for its sign and the star's mean velocity, so velocities add two free numbers and no freedom of shape. Flagged transits are dropped, a transit more than 4.5 sigma from the best joint orbit is left out, and where the orbit still does not explain the scatter the velocity errors are raised.

| Gaia DR4 source | Velocities | Median error, km/s | Positions only | With velocities | Gain | Verdict | Errors raised |
|---|---|---|---|---|---|---|---|
| 4557629495620225792 (Gaia BH27) | none: too faint for RVS | | candidate, 5.95 to 7.82 | | | | |
| 482419939396318208 (Gaia BH6) | none: too hot (22000 K) | | candidate, 7.43 to 10.5 | | | | |
| 242038621364388736 | 22 | 68 | candidate, 2.70 to 15.8 | candidate, 2.38 to 14.2 | -1.9 | no decision | no |
| 4199934925467347584 | 26 | 110 | unresolved, 0.10 to 1.69 | unresolved, 0.10 to 1.88 | -0.7 | no decision | 1.6 times |
| 4516395473150771200 | 52 | 66 | unresolved, 0.06 to 0.43 | unresolved, 0.06 to 0.43 | +0.5 | no decision | no |
| 3628160055495191424 | 28 | 49 | possible, 0.03 to 456 | unresolved, 0.03 to 225 | -0.4 | narrows | no |
| 2161874301007967104 | 40 | 11 | ordinary, 0.16 to 0.68 | ordinary, 0.16 to 0.59 | +13.7 | confirms | no |
| 4590772933608978688 | 53 | 49 | unresolved, 0.11 to 5.17 | unresolved, 0.11 to 2.79 | +1.2 | no decision | no |
| 3394406666569612288 | 37 | 90 | possible, 0.05 to 26.0 | possible, 0.06 to 25.9 | +0.9 | no decision | 1.4 times |
| 98824865314231040 | 29 | 18 | possible, 0.35 to 816 | possible, 0.34 to 960 | -0.0 | no decision | no |
| 4125311144315240448 | 30 | 103 | unresolved, 0.06 to 0.43 | unresolved, 0.06 to 0.48 | +0.0 | no decision | no |
| 4097660552872379776 | none: too hot (8000 K) | | unresolved, 0.13 to 47.9 | | | | |
| 981243385385638656 | 40 | 48 | unresolved, 0.14 to 316 | unresolved, 0.14 to 46.1 | +1.8 | narrows | no |
| 133852831875492992 | 31 | 17 | possible, 0.00 to 92.8 | possible, 0.23 to 69.9 | +0.6 | narrows | 1.6 times |
| 3388809465189364608 | 28 | 28 | possible, 0.00 to 2604200 | possible, 0.06 to 3556 | +0.3 | narrows | 1.4 times |
| 4065330581689528576 | none: too hot (7500 K) | | unresolved, 0.11 to 67.8 | | | | |
| 5698135413709100032 | 53 | 20 | possible, 0.03 to 16.8 | ordinary, 0.04 to 0.67 | +1.9 | narrows | no |

"Gain" is the chi-squared of the best orbit from positions plus that of a constant velocity, minus the chi-squared of the best orbit fitted to both: what the orbit explains of the velocities, less what it costs the positions. At 9 or more the velocities confirm an allowed orbit; at -9 or less no orbit fits both.

- **Decided.** 5698135413709100032: the best orbit from positions alone predicted a swing that the velocities do not show (they follow 0.06 +/- 0.09 of it), and the joint fit settles on a lighter one. The result holds with Gaia and velocities alone (mass function 0.02 to 0.65 Msun, no survey positions), and for eccentricities up to 0.99, beyond the scan's limit of 0.95.
- **Confirmed.** 2161874301007967104: the orbit predicts a semi-amplitude of 7 km/s and the velocities show 1.25 +/- 0.33 of it. A test that scrambles the transit order gives this agreement by chance in 1 of 100 cases.
- **Narrowed.** 3628160055495191424 (best mass function from 70 to 0.71 Msun; the best orbit from positions predicts a semi-amplitude of 140 km/s and the velocities show -0.05 +/- 0.48 of it), 981243385385638656 (upper limit from 316 to 46 Msun), 133852831875492992 (lower limit from 0 to 0.23 Msun) and 3388809465189364608 (upper limit from 2.6 million to 3556 Msun).
- **No decision at good precision.** 98824865314231040 has transit errors of 18 km/s. They exclude the best orbit from positions alone (0.05 +/- 0.05 of its predicted curve), but another allowed orbit fits them at no cost, and the range of the mass function hardly changes.
- **Unexplained scatter.** For five stars the velocity errors had to be raised 1.4 to 1.6 times. For 133852831875492992 LAMOST gives 24, 53 and 42 km/s in 2013, 2015 and 2017 with errors of 4 to 8 km/s, and Gaia transits within one month differ by up to 79 km/s at errors near 10. No orbit as long as the astrometric one explains changes that fast; the cause is open.
- **Not usable.** Gaia BH6, 4097660552872379776 and 4065330581689528576 are hotter than 7000 K. Their RVS window holds little but broad hydrogen lines, and template velocities for two such stars were off Gaia's own mean by 43 and 128 km/s, so they are left out. BH27 is too faint for RVS.

The error scale of the transit velocities was checked on six stars of constant velocity brighter than G_RVS 13.2: their scatter is 0.97 of the quoted errors, with 1 per cent outliers. It is not checked for fainter stars, which is why the two safeguards above are in the fit.

## The error model

The December error model had the per-exposure errors right (control stars held out of the frame tie set their scale) but nothing for errors that many exposures share, except within a ZTF season. Three were found by asking why injected orbits were not recovered within their error bars.

1. **An offset between a survey and Gaia for one star.** The frame tie removes what the stars of an exposure share. What belongs to one star and is the same in all its exposures stays: its colour and brightness against the reference stars, the detector near saturation, light of a neighbour. Over the 17 fields the mean position of a control star was off its Gaia prediction by 3.5 mas per coordinate beyond its own error of 2 to 3 mas, in Pan-STARRS1 (110 stars) and in ZTF (159 stars) alike, and one star in eight by more than three times its error. The fit now gives the target one free offset per survey with a prior of that width.
2. **An error shared by a Pan-STARRS1 season.** Seasonal means of control stars in the 17 fields scatter 1.18 times their errors, which 2.7 mas per season accounts for. The bands of a survey do not disagree beyond what the refraction term already takes out.
3. **Errors that are simply too small.** One control star of G = 13.9 with a normal Gaia quality number (RUWE 1.11) has transits that scatter 1.6 times their quoted errors about any orbit. The scan now raises the errors of a data set whose best orbit leaves more scatter than chance allows at the 1 per cent level: Gaia against its own best orbit, each survey against the joint one. Among the 17 stars this raised Gaia's errors for two (2.1 and 1.4 times) and a survey's for two (1.2 and 1.1 times).

A fourth correction concerns fits with velocities only: at high eccentricity the velocity curve is a spike at periastron, the chi-squared surface has many narrow minima in phase, and the phase grid was too coarse to find them all. It is now denser there and each row is searched again around its best phase.

## Recovery of injected orbits

Orbits of a dark companion were added to the real Gaia and survey data of 12 single stars near the targets (G = 13.9 to 16.6; 1 Msun star, eccentricity 0 to 0.6, random orientation; 5 of the 17 fields have no matched single star with epoch astrometry). Each was fitted three times: positions only; with 30 velocities of 18 km/s spread over the Gaia years, like Gaia RVS for a star of G near 14; and with those plus three spectra of 1 km/s taken in 2027, 2028 and 2029.

| | December error model: positions | + Gaia-like velocities | + three new spectra | Final error model: positions | + Gaia-like velocities | + three new spectra |
|---|---|---|---|---|---|---|
| True mass function inside the allowed range | 101 of 108 | 101 of 108 | 101 of 108 | 108 of 108 | 108 of 108 | 108 of 108 |
| True period inside the allowed range | 97 of 108 | 95 of 108 | 97 of 108 | 102 of 108 | 105 of 108 | 108 of 108 |
| Black hole (5 or 10 Msun) classed candidate | 33 of 72 | 34 of 72 | 49 of 72 | 28 of 72 | 29 of 72 | 44 of 72 |
| Black hole classed candidate or possible | 68 of 72 | 69 of 72 | 70 of 72 | 66 of 72 | 65 of 72 | 68 of 72 |
| Black hole wrongly excluded (upper limit below 1 Msun) | 0 of 72 | 0 of 72 | 0 of 72 | 0 of 72 | 0 of 72 | 0 of 72 |
| 0.6 Msun companion classed candidate | 0 of 36 | 0 of 36 | 0 of 36 | 0 of 36 | 0 of 36 | 0 of 36 |
| 0.6 Msun companion classed possible | 17 of 36 | 12 of 36 | 3 of 36 | 14 of 36 | 11 of 36 | 4 of 36 |
| 0.6 Msun companion: heavy companion excluded | 6 of 36 | 6 of 36 | 6 of 36 | 5 of 36 | 6 of 36 | 7 of 36 |
| Nothing injected: no orbit found | 11 of 12 | 12 of 12 | 12 of 12 | 11 of 12 | 12 of 12 | 12 of 12 |
| Nothing injected: candidate or possible | 1 of 12 | 0 of 12 | 0 of 12 | 1 of 12 | 0 of 12 | 0 of 12 |

- **The ranges now hold.** The true mass function is inside the allowed range in every fit. The true period is outside in 9 of 324: five are one control star (G = 15.3) that shows a signal of its own with nothing injected, the one "possible" in the last row; the other four miss by 3 to 8 per cent, within two steps of the period grid.
- **Honest ranges cost candidates.** 28 of 72 black holes are classed candidate from positions alone, against 33 with the December error model. None was ever excluded, and no 0.6 Msun companion was ever classed candidate, in either version.
- **Velocities like Gaia's add little to recovery and more to rejection.** At 18 km/s per transit they add one candidate, but cut the 0.6 Msun companions left as possible from 14 to 11 and narrow the typical range of the mass function a thousandfold.
- **Three good spectra add the most.** Candidates rise from 28 to 44 of 72, closed periods from 20 to 45 of 108, and the 0.6 Msun companions left as possible fall to 4 of 36.

Black holes by period, final error model:

| Period of the injected orbit | Positions: candidate | Positions: period closed | + Gaia-like velocities: candidate | + three new spectra: candidate | + three new spectra: period closed |
|---|---|---|---|---|---|
| 10 yr | 16 of 24 | 15 | 17 | 20 | 24 |
| 20 yr | 10 of 24 | 1 | 11 | 17 | 10 |
| 30 yr | 2 of 24 | 0 | 1 | 7 | 2 |

## What new spectra would decide

For three spectra of 1 km/s taken now and one and two years on. "Detect" is the share of the allowed orbits whose velocity change the three would show at 3 sigma. "Decide" is the share of pairs of one heavy (mass function at least 1 Msun) and one light allowed orbit that they would tell apart. Both use only differences between the new spectra.

| Gaia DR4 source | Class now | Allowed orbits, heavy / light | Change over two years, heavy, km/s | Change over two years, light, km/s | Detect | Decide |
|---|---|---|---|---|---|---|
| 4557629495620225792 (Gaia BH27) | candidate | 301 / 0 | 6.7 to 8.5 |  | 1.00 |  |
| 482419939396318208 (Gaia BH6) | candidate | 301 / 0 | 7.9 to 18.3 |  | 1.00 |  |
| 242038621364388736 | candidate | 301 / 0 | 0.0 to 13.2 |  | 0.01 |  |
| 4199934925467347584 | unresolved | 3 / 298 | 1.0 to 1.3 | 0.1 to 23.3 | 0.88 | 0.85 |
| 4516395473150771200 | unresolved | 0 / 301 |  | 0.1 to 8.0 | 0.72 |  |
| 3628160055495191424 | unresolved | 153 / 148 | 0.4 to 19.8 | 0.0 to 13.6 | 0.83 | 0.59 |
| 2161874301007967104 | ordinary | 0 / 300 |  | 4.1 to 19.3 | 0.99 |  |
| 4590772933608978688 | unresolved | 4 / 297 | 1.3 to 2.6 | 0.2 to 26.5 | 0.87 | 0.82 |
| 3394406666569612288 | possible | 233 / 68 | 2.8 to 122.0 | 0.1 to 29.6 | 0.98 | 0.90 |
| 98824865314231040 | possible | 300 / 1 | 0.1 to 22.0 | 15.6 to 15.6 | 0.07 | 0.98 |
| 4125311144315240448 | unresolved | 0 / 301 |  | 0.1 to 17.0 | 0.64 |  |
| 4097660552872379776 | unresolved | 206 / 95 | 0.0 to 30.0 | 0.0 to 21.6 | 0.46 | 0.52 |
| 981243385385638656 | unresolved | 68 / 233 | 0.0 to 19.8 | 0.0 to 26.8 | 0.78 | 0.68 |
| 133852831875492992 | possible | 284 / 16 | 0.0 to 16.3 | 0.0 to 4.6 | 0.18 | 0.05 |
| 3388809465189364608 | possible | 273 / 28 | 0.1 to 183.5 | 0.2 to 42.5 | 0.72 | 0.67 |
| 4065330581689528576 | unresolved | 57 / 244 | 0.7 to 34.6 | 0.0 to 25.2 | 0.86 | 0.79 |
| 5698135413709100032 | ordinary | 0 / 301 |  | 0.0 to 18.6 | 0.55 |  |

- **Best targets for spectra:** 3394406666569612288 (closed period, heavy and light orbits both allowed, decided in 90 per cent of cases), 98824865314231040 (98 per cent, though only one light orbit is left in its sample), 4065330581689528576 (79 per cent; no usable Gaia velocity), 4590772933608978688 and 4199934925467347584 (82 and 85 per cent; nearly all their allowed orbits are light already).
- **Poor targets:** 242038621364388736 (its allowed orbits passed periastron in 2019 and now change by less than 1 km/s a year in most cases) and 133852831875492992 (5 per cent).
- **The two known systems** would show 7 to 18 km/s over two years. BH27 is a magnetic white dwarf, for which 1 km/s is hard to reach.

## Limits

- **Only the short list was redone.** The other 260 targets of the December search were fitted with the old error model and the old neighbour warning. Their upper limits, and so the count of 200 stars with a black hole ruled out, should be redone with this version before they are relied on. Limits can move either way: for 4125311144315240448 the upper mass function fell from 19.9 to 0.86 Msun before any image position was used.
- **Gaia RVS reaches few of these stars.** Useful transit errors (11 to 28 km/s) exist for five of the 17. For the rest a decision needs new spectra.
- **A velocity fit assumes a dark companion and one set of lines.** Light from a companion shrinks the photocentre orbit and can add a second set of lines. The fit reports when the velocities are larger than the orbit predicts; it cannot say why.
- **Image positions were measured for six stars**, with 300 ZTF exposures each at most, and without DECam or CFHT. The period of BH27 is therefore less precise than the paper's.
- **Long periods remain hard.** A black hole on a 30-year orbit is classed candidate in 2 of 24 trials from positions and in 7 of 24 with three new spectra; the rest stay possible or unresolved. On a 20-year orbit it is 10 and 17 of 24.
- **One candidate is left that the data cannot settle.** 242038621364388736 has a neighbour problem that image positions did not resolve on ZTF, velocities too coarse to test it (68 km/s per transit) and a forecast that says new spectra will not help soon. Gaia DR5, with twice the baseline, is the realistic test.
- **The eccentricity scan stops at 0.95.** Six stars have their best fit at or near that limit. For the one case where it mattered for the conclusion (5698135413709100032) a finer search to 0.99 gave the same answer.

## What went differently from the plan

- **The error model was revised late.** The injection test with velocities was run to measure what velocities add, and showed instead that the allowed ranges of the December method missed the truth in 7 of 108 trials. Finding the cause took the per-star offsets of 269 control stars. All fits, checks, figures and the injection test were then redone with the final code.
- **Fresh fits differ from December for some stars before any new method.** 2161874301007967104 now has 30 Pan-STARRS1 epochs where the December run had none, and comes out ordinary instead of possible. In this run's own download the ZTF server refused 5 to 39 exposures per star for 15 of the 17; all but one were fetched afterwards.
- **Two stars were added to the image work.** Listing every Gaia source near each star showed that the December warning (within 4 arcsec, less than 3 mag fainter) passed two neighbours that pull catalogue positions by 13 to 19 mas. The warning now reaches 4 mag, and an equally bright star within 6 arcsec is reported too.
- **A colour term per ZTF exposure, as the paper uses, was tried and left off.** On five fields it did not lower the scatter of control stars, and for the two blue targets it raised the error of an exposure from about 30 to 50 mas.
- **One late edit of mine broke the mass-function range and was caught.** While making the phase grid denser I deleted the function that adds the error of the linear terms to that range, and the scan skipped the failed step without a message. A coverage check over 16 noise realisations showed it (truth inside the range in 6 of 16; 16 of 16 after the fix). The scan no longer hides such errors, a test covers the step, and every number here is from after the fix.
- **The first design of the velocity verdict was replaced.** Judging the velocities against the best astrometric orbit alone called a star "contradicted" where the joint fit found another allowed orbit at no cost. The verdict now rests on the chi-squared of the whole fit.
- **DESI velocities are missing.** The NOIRLab Data Lab service returned errors.

## Files

In `docs/tables/`:

- `results.csv`: one row per star, final fits (image positions where measured): class from positions, class with velocities, ranges, error factors, velocity checks.
- `results_catalogue.csv`: the same with catalogue positions for every star.
- `vetting.csv`: every vetting value: class without each survey, with catalogue positions, with Gaia and velocities alone, neighbours, flags.
- `forecast.csv`: what new spectra would show, per star.
- `injection_tests.csv`, `injection_tests_before.csv`: every injection trial with the final and with the December error model.
- `blend_controls.csv`: the neighbour test of image against catalogue positions.
- `target_catalogue_minus_image.csv`: each measured target's catalogue position against its image position, along each neighbour.
- `control_offsets.csv`: the offset of every control star from its Gaia prediction, per survey.

In `docs/figures/`: `orbit_<name>.png`, one per star: sky offsets against time, period scan, velocities.

The package: `src/longarc/joint.py` (positions and velocities in one fit), `rvdata.py` (Gaia RVS transits and survey velocities), `imaging.py` (positions from images), `forecast.py`, `plots.py`; the error model is in `frames.py`, `orbit.py` and `periodscan.py`. 64 tests pass.
