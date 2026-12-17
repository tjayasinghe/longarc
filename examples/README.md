# Examples

`bh27_targets.csv` lists Gaia BH27, the star of arXiv:2612.05617. To reproduce its orbit:

```
longarc run examples/bh27_targets.csv --workdir work
longarc summarize examples/bh27_targets.csv --workdir work --out bh27.csv
longarc mcmc bh27 examples/bh27_targets.csv --workdir work
```

Expected: class `candidate`, best period near 5590 d (allowed range about 5440 to 5750 d), mass function near 7.7 Msun, about 13 survey epochs removed
as outliers. About two minutes, nearly all of it downloads.
