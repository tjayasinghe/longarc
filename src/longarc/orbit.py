"""Keplerian photocentre orbits with every linear term solved analytically.

The model of arXiv:2612.05617: three non-linear parameters (period, eccentricity, phase) and up to
thirteen linear ones (position offset, proper motion, parallax, the Thiele-Innes constants A B F G and
one refraction coefficient per band).  For fixed non-linear parameters the linear ones follow from a
least-squares solve, so chi-squared is a function of three numbers only.

Rows of the model are, in this order: Gaia along-scan offsets, ground east offsets, ground north offsets.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

T_REF = 2017.5  # Gaia DR4 reference epoch, Julian year
LINEAR = ["dra0", "ddec0", "pmra", "pmdec", "parallax"]
ORBIT = ["A", "B", "F", "G"]
BANDS = ("g", "r", "i", "z")
TWO_PI = 2.0 * np.pi


def kepler_E(M, e, tol=1e-11, itmax=60):
    """Eccentric anomaly for mean anomaly ``M`` (any shape) and eccentricity ``e`` (0 <= e < 1; one value, or an array
    that broadcasts against ``M``)."""
    if np.size(e) > 1:
        return _kepler_many(M, e)
    M = np.mod(np.asarray(M, float), TWO_PI); e = float(np.ravel(e)[0])
    if M.size == 0:
        return M
    E = M + e * np.sin(M) if e < 0.8 else np.full_like(M, np.pi)
    for _ in range(itmax):
        d = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E = E - d
        if np.max(np.abs(d)) < tol:
            break
    return E


def _kepler_many(M, e):
    """``kepler_E`` for many eccentricities at once, without iteration (Markley 1995, CeMDA 63, 101)."""
    M = np.mod(np.asarray(M, float), TWO_PI); far = M > np.pi; m = np.where(far, TWO_PI - M, M); m2 = m * m
    k = (3 * np.pi ** 2 + 1.6 * np.pi * (np.pi - m) / (1.0 + e)) / (np.pi ** 2 - 6.0); d = 3.0 * (1.0 - e) + k * e
    r, q = m * (3.0 * k * d * (d - 1.0 + e) + m2), 2.0 * k * d * (1.0 - e) - m2; q2 = q * q
    w = np.cbrt(r + np.sqrt(q2 * q + r * r)); w *= w
    E = (2.0 * r * w / (w * w + w * q + q2) + m) / d                            # good to 0.02 percent ...
    s, c = e * np.sin(E), e * np.cos(E); f, f1 = E - s - m, 1.0 - c             # ... and one step of fifth order
    x = -f / (f1 - 0.5 * f * s / f1); x = -f / (f1 + 0.5 * x * s + x * x * c / 6.0)
    E = E - f / (f1 + 0.5 * x * s + x * x * c / 6.0 - x ** 3 * s / 24.0)
    return np.where(far, TWO_PI - E, E)


def thiele_innes(a0, omega, Omega, cosi):
    """Thiele-Innes constants (A, B, F, G) from orbit size, argument of periastron, node and cos(inclination)."""
    co, so, cO, sO = np.cos(omega), np.sin(omega), np.cos(Omega), np.sin(Omega)
    return (a0 * (co * cO - so * sO * cosi), a0 * (co * sO + so * cO * cosi),
            a0 * (-so * cO - co * sO * cosi), a0 * (-so * sO + co * cO * cosi))


def campbell(A, B, F, G):
    """Orbit size (same unit as the input) and inclination in degrees from the Thiele-Innes constants."""
    u = (A * A + B * B + F * F + G * G) / 2.0
    v = A * G - B * F
    a = np.sqrt(u + np.sqrt(np.clip((u + v) * (u - v), 0, None)))
    return a, np.degrees(np.arccos(np.clip(v / np.where(a > 0, a, 1.0) ** 2, -1, 1)))


def mass_function(a0_mas, parallax_mas, period_yr):
    """Astrometric mass function (a0 / parallax)^3 / P^2 in solar masses; NaN where the parallax is not positive."""
    plx = np.where(np.asarray(parallax_mas, float) > 0, parallax_mas, np.nan)
    return (np.asarray(a0_mas, float) / plx) ** 3 / np.asarray(period_yr, float) ** 2


def orbit_offsets(t, period_yr, e, tau, A, B, F, G, t_ref=T_REF):
    """Photocentre offsets (east, north) at Julian years ``t`` for the given elements."""
    E = kepler_E(TWO_PI * ((np.asarray(t, float) - t_ref) / period_yr - tau), e)
    X, Y = np.cos(E) - e, np.sqrt(1.0 - e * e) * np.sin(E)
    return B * X + G * Y, A * X + F * Y


class OrbitModel:
    """Linear-marginalised orbit model for one star.

    Parameters
    ----------
    gaia : DataFrame or None
        One row per transit with columns ``t`` (Julian year), ``theta`` (scan position angle, deg),
        ``pf_al`` (along-scan parallax factor), ``eta`` (along-scan offset, mas) and ``sig`` (mas).
    ground : DataFrame or None
        One row per exposure with columns ``t``, ``x``, ``y`` (east and north offsets, mas), ``sig``,
        ``pa``, ``pd`` (parallax factors), ``survey``, ``band``, ``zx``, ``zy`` (refraction terms).  An optional
        column ``off`` (mas) gives each survey a free offset in x and y, the same for all its exposures, with a
        Gaussian prior of that width about zero (``frames.offset_floor``); 0 or absent: no offset.

    The chi-squared of ``solve`` and ``null_chi2`` include the penalty of the offset priors.
    """

    def __init__(self, gaia=None, ground=None, t_ref=T_REF, bands=BANDS, min_per_band=3):
        t, ca, cd, par, y, sig, lab = [], [], [], [], [], [], []
        if gaia is not None and len(gaia):
            th = np.radians(gaia["theta"].to_numpy(float))
            t.append(gaia["t"].to_numpy(float)); ca.append(np.sin(th)); cd.append(np.cos(th))
            par.append(gaia["pf_al"].to_numpy(float)); y.append(gaia["eta"].to_numpy(float))
            sig.append(gaia["sig"].to_numpy(float)); lab.append(np.full(len(gaia), "gaia", dtype=object))
        n_gr = 0
        if ground is not None and len(ground):
            q = ground; n_gr = len(q); one, zero = np.ones(n_gr), np.zeros(n_gr)
            tt, ss, sv = q["t"].to_numpy(float), q["sig"].to_numpy(float), q["survey"].to_numpy(object)
            t += [tt, tt]; ca += [one, zero]; cd += [zero, one]
            par += [q["pa"].to_numpy(float), q["pd"].to_numpy(float)]
            y += [q["x"].to_numpy(float), q["y"].to_numpy(float)]; sig += [ss, ss]; lab += [sv, sv]
        if not t:
            raise ValueError("no data: give Gaia transits, ground epochs or both")
        self.t = np.concatenate(t); self.dt = self.t - t_ref
        self.ca, self.cd = np.concatenate(ca), np.concatenate(cd)
        self.y, self.sig, self.lab = np.concatenate(y), np.concatenate(sig), np.concatenate(lab)
        self.n, self.n_ground, self.t_ref = len(self.t), n_gr, t_ref
        cols = [self.ca, self.cd, self.dt * self.ca, self.dt * self.cd, np.concatenate(par)]
        names = list(LINEAR)
        if n_gr:
            n0, band = self.n - 2 * n_gr, ground["band"].to_numpy(object)
            zx, zy = ground["zx"].to_numpy(float), ground["zy"].to_numpy(float)
            for b in bands:
                m = band == b
                if m.sum() >= min_per_band:
                    k = np.zeros(self.n); k[n0:n0 + n_gr] = np.where(m, zx, 0.0); k[n0 + n_gr:] = np.where(m, zy, 0.0)
                    cols.append(k); names.append("kappa_" + b)
        prior = []
        if n_gr and "off" in ground:
            off, sv = ground["off"].to_numpy(float), ground["survey"].to_numpy(object)
            for s in dict.fromkeys(sv):
                m = (sv == s) & np.isfinite(off) & (off > 0)
                if m.any():
                    for half, nm in ((0, "off_x_"), (1, "off_y_")):
                        k = np.zeros(self.n); k[n0 + half * n_gr:n0 + (half + 1) * n_gr] = m
                        cols.append(k); names.append(nm + str(s)); prior.append(float(np.median(off[m])) ** -2)
        self.fixed_names, self.names = names, names + ORBIT
        w = 1.0 / self.sig
        self.Fw = np.column_stack(cols) * w[:, None]
        self.yw, self.caw, self.cdw = self.y * w, self.ca * w, self.cd * w
        Gff = self.Fw.T @ self.Fw
        if prior:                                         # Gaussian priors about zero on the survey offsets
            i = np.arange(len(names) - len(prior), len(names)); Gff[i, i] += prior
        self.Gff = Gff
        try:
            cf = cho_factor(Gff)
            self.Gff_inv = cho_solve(cf, np.eye(len(Gff)))
            self.logdet_ff = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
        except np.linalg.LinAlgError:
            self.Gff_inv = np.linalg.pinv(Gff)
            self.logdet_ff = float(np.linalg.slogdet(Gff + 1e-12 * np.eye(len(Gff)))[1])
        self.bf = self.Fw.T @ self.yw
        self.xf0 = self.Gff_inv @ self.bf
        self.yy = float(self.yw @ self.yw)
        self.null_chi2 = self.yy - float(self.bf @ self.xf0)  # single-star fit: no orbit

    # -- core solve, vectorised over phase ---------------------------------------------------------
    def _cols(self, period_yr, e, taus):
        if np.size(period_yr) > 1 or np.size(e) > 1:      # one orbit per phase
            period_yr, e = np.reshape(period_yr, (-1, 1)), np.reshape(e, (-1, 1))
        E = kepler_E(TWO_PI * (self.dt[None, :] / period_yr - taus[:, None]), e)
        X, Y = np.cos(E) - e, np.sqrt(1.0 - e * e) * np.sin(E)
        return np.stack([self.cdw * X, self.caw * X, self.cdw * Y, self.caw * Y], axis=2)  # (J, N, 4)

    def solve(self, period_yr, e, taus):
        """Best linear terms for one period and eccentricity at every phase in ``taus``, or for one orbit per phase when
        ``period_yr`` and ``e`` are arrays as long as ``taus``.

        Returns ``chi2 (J,)``, ``xf (J, n_fixed)``, ``xo (J, 4)`` and the Schur pieces ``S, W``.
        """
        taus = np.atleast_1d(np.asarray(taus, float))
        C = self._cols(period_yr, e, taus)
        Ct = C.transpose(0, 2, 1)
        Gfo = self.Fw.T @ C                               # (J, n_fixed, 4)
        W = self.Gff_inv @ Gfo
        S = Ct @ C - Gfo.transpose(0, 2, 1) @ W           # (J, 4, 4)
        r = Ct @ self.yw - W.transpose(0, 2, 1) @ self.bf
        try:
            xo = np.linalg.solve(S, r[..., None])[..., 0]
        except np.linalg.LinAlgError:
            xo = np.stack([np.linalg.lstsq(S[j], r[j], rcond=None)[0] for j in range(len(S))])
        chi2 = self.null_chi2 - np.einsum("jk,jk->j", r, xo)
        xf = self.xf0[None, :] - np.einsum("jfk,jk->jf", W, xo)
        return chi2, xf, xo, S, W

    def chi2(self, period_yr, e, tau):
        return float(self.solve(period_yr, e, [tau % 1.0])[0][0])

    def fit(self, period_yr, e, tau, cov=False):
        """Chi-squared and named linear terms at one point; with ``cov`` also the covariance of
        (parallax, A, B, F, G)."""
        chi2, xf, xo, S, W = self.solve(period_yr, e, [tau % 1.0])
        x = dict(zip(self.fixed_names, xf[0])); x.update(zip(ORBIT, xo[0]))
        if not cov:
            return float(chi2[0]), x
        Si = np.linalg.pinv(S[0]); w = W[0][4]            # row of W for the parallax
        c = np.empty((5, 5)); c[1:, 1:] = Si
        c[0, 0] = self.Gff_inv[4, 4] + w @ Si @ w
        c[0, 1:] = c[1:, 0] = -(w @ Si)
        return float(chi2[0]), x, c

    def residuals(self, period_yr, e, tau):
        """Residuals in units of the errors, in row order."""
        chi2, xf, xo, S, W = self.solve(period_yr, e, [tau % 1.0])
        return self.yw - self.Fw @ xf[0] - self._cols(period_yr, e, np.array([tau % 1.0]))[0] @ xo[0]

    def chi2_by_set(self, period_yr, e, tau):
        r = self.residuals(period_yr, e, tau)
        return {str(k): [float(np.sum(r[self.lab == k] ** 2)), int(np.sum(self.lab == k))] for k in dict.fromkeys(self.lab)}

    def draw_linear(self, period_yr, e, tau, rng):
        """One random draw of the linear terms given the non-linear ones, as a named dict."""
        chi2, xf, xo, S, W = self.solve(period_yr, e, [tau % 1.0])
        try:
            Ls = np.linalg.cholesky(S[0])
            o = xo[0] + np.linalg.solve(Ls.T, rng.standard_normal(4))
            Lf = np.linalg.cholesky(self.Gff_inv)
            f = self.xf0 - W[0] @ o + Lf @ rng.standard_normal(len(self.xf0))
        except np.linalg.LinAlgError:
            o, f = xo[0], xf[0]
        x = dict(zip(self.fixed_names, f)); x.update(zip(ORBIT, o))
        return x

    def lnL(self, period_yr, e, tau):
        """Log-likelihood with the linear terms integrated out under flat priors."""
        try:
            chi2, xf, xo, S, W = self.solve(period_yr, e, [tau % 1.0])
            sign, ld = np.linalg.slogdet(S[0])
        except Exception:
            return -np.inf
        if sign <= 0 or not np.isfinite(chi2[0]):
            return -np.inf
        return -0.5 * float(chi2[0]) - 0.5 * (self.logdet_ff + float(ld))
