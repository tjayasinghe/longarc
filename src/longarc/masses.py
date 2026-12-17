"""From a mass function to a companion mass."""
from __future__ import annotations

import numpy as np

# Mann et al. 2019, ApJ 871, 63, Eq. 4 with n = 5: log10(M / Msun) as a polynomial in (M_Ks - 7.5).
# Valid for 4.0 < M_Ks < 11.0 (about 0.075 to 0.70 Msun), 2 to 3 per cent for single stars.
MANN_COEFFS = (-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4)
MANN_RANGE = (4.0, 11.0)


def abs_mag(m, parallax_mas):
    return np.asarray(m, float) - 5 * np.log10(1000.0 / np.asarray(parallax_mas, float)) + 5


def mann_mass(M_Ks):
    """M-dwarf mass (Msun) from the absolute 2MASS Ks magnitude; NaN outside the relation's range."""
    M_Ks = np.asarray(M_Ks, float)
    m = 10 ** sum(a * (M_Ks - 7.5) ** i for i, a in enumerate(MANN_COEFFS))
    return np.where((M_Ks > MANN_RANGE[0]) & (M_Ks < MANN_RANGE[1]), m, np.nan)


def m2_from_fm(fm, m1, n_iter=200):
    """Mass of a dark companion from the astrometric mass function fm = m2^3 / (m1 + m2)^2.

    If the companion shines, the photocentre orbit is smaller than the primary's and this is a lower limit.
    """
    fm, m1 = np.broadcast_arrays(np.asarray(fm, float), np.asarray(m1, float))
    m2 = np.maximum(fm, 1e-4).astype(float)
    for _ in range(n_iter):
        m2 = (fm * (m1 + m2) ** 2) ** (1.0 / 3.0)
    return m2


def fm_from_masses(m1, m2):
    return np.asarray(m2, float) ** 3 / (np.asarray(m1, float) + np.asarray(m2, float)) ** 2


def mass_class(m2, m1=None):
    """Plain label for a dark-companion mass in solar masses."""
    if not np.isfinite(m2):
        return "unknown"
    if m2 >= 3.0:
        return "black-hole mass"
    if m2 >= 1.4:
        return "neutron-star mass"
    if m1 is not None and np.isfinite(m1) and m2 >= m1:
        return "heavier than primary"
    return "brown-dwarf mass" if m2 < 0.075 else "low-mass star"
