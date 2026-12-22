"""The best orbits at any period, from days to decades, and samples of the orbits the data allow about them.

``search`` finds the minima of chi-squared along the lines of the OpenOrbit catalogue (arXiv:2612.30798, section 2.5):
circular orbits at every period the data can tell apart, eccentric orbits at the periods that look best, and least
squares from the best of those.  It tries more phases at high eccentricity than the catalogue does, where the minima
are narrow, and starts the least squares from every candidate period.  ``explore`` then draws orbits about the minima.

Both work on a ``Surface``: chi-squared at many orbits at once, for positions or for positions and velocities.
"""
from __future__ import annotations

from copy import copy
from dataclasses import replace

import numpy as np
import pandas as pd

from .joint import FACE_ON, IP, KAPPA, _halves, rv_slopes, semi_amplitude
from .orbit import TWO_PI, OrbitModel, campbell, kepler_E, mass_function

COLUMNS = ["P_d", "e", "tau", "chi2", "parallax", "A", "B", "F", "G"]
E_PHASES = ((0.2, 36), (0.4, 36), (0.6, 36), (0.8, 72), (0.95, 144))      # eccentricities tried, each with its number of phases
WIDEST = np.diag([1 / 0.5 ** 2, 1 / 0.4 ** 2, 1 / 0.4 ** 2])               # added to a curvature: no kernel is wider than these steps in ``coordinates``


def coordinates(period_d, e, tau):
    """Orbits as the least squares and the sampler move them: rows of (ln period in years, e cos phi, e sin phi), phi = 2 pi tau."""
    P, e, tau = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (period_d, e, tau)))
    return np.column_stack([np.log(P / 365.25), e * np.cos(TWO_PI * tau), e * np.sin(TWO_PI * tau)])


def elements(th):
    """Period in years, eccentricity and phase of rows of ``coordinates``."""
    return np.exp(th[:, 0]), np.hypot(th[:, 1], th[:, 2]), np.arctan2(th[:, 2], th[:, 1]) / TWO_PI


class Surface:
    """Chi-squared of the positions at many orbits at once, with the linear terms solved at each.

    ``OrbitModel.solve`` spends its time on one row per datum.  Here the sums over the data are folded onto the
    distinct times: east and north of a survey epoch share theirs.
    """

    has_rv = False

    def __init__(self, mod: OrbitModel):
        ng = mod.n_ground; n0 = mod.n - 2 * ng; a, b = mod.cdw, mod.caw

        def fold(k):
            return np.vstack([k[:n0], k[n0:n0 + ng] + k[n0 + ng:]]) if ng else k

        self.mod, self.nf, self.dt = mod, mod.Fw.shape[1], mod.dt[:n0 + ng]
        self.span = float(np.ptp(self.dt))
        self.Ka, self.Kb = fold(mod.Fw * a[:, None]), fold(mod.Fw * b[:, None])
        self.Ky, self.K2 = fold(np.column_stack([a, b]) * mod.yw[:, None]), fold(np.column_stack([a * a, a * b, b * b]))
        self.K1 = np.hstack([self.Ka, self.Kb, self.Ky])
        self.Gff, self.Gi, self.bf, self.xf0 = mod.Gff, mod.Gff_inv, mod.bf, mod.xf0
        self.null = float(getattr(mod, "null_ast", mod.null_chi2))     # a model with velocities adds theirs to null_chi2

    def solve(self, X, Y):
        """Chi-squared, fixed terms and orbit constants for orbits whose ``X`` and ``Y`` are given at the distinct times."""
        nf = self.nf; u, v = X @ self.K1, Y @ self.K1
        xx, xy, yy = (X * X) @ self.K2, (X * Y) @ self.K2, (Y * Y) @ self.K2
        S = np.empty((len(X), 4, 4))
        S[:, 0, 0], S[:, 1, 1], S[:, 2, 2], S[:, 3, 3] = xx[:, 0], xx[:, 2], yy[:, 0], yy[:, 2]
        S[:, 0, 1] = S[:, 1, 0] = xx[:, 1]; S[:, 2, 3] = S[:, 3, 2] = yy[:, 1]
        S[:, 0, 2] = S[:, 2, 0] = xy[:, 0]; S[:, 1, 3] = S[:, 3, 1] = xy[:, 2]
        S[:, 0, 3] = S[:, 3, 0] = S[:, 1, 2] = S[:, 2, 1] = xy[:, 1]
        CC = S.copy()
        Gfo = np.stack([u[:, :nf], u[:, nf:2 * nf], v[:, :nf], v[:, nf:2 * nf]], axis=2)     # (J, nf, 4)
        W = self.Gi @ Gfo
        S -= Gfo.transpose(0, 2, 1) @ W
        r = np.column_stack([u[:, -2:], v[:, -2:]]) - np.einsum("jfk,f->jk", W, self.bf)
        try:
            xo = np.linalg.solve(S, r[..., None])[..., 0]
        except np.linalg.LinAlgError:                     # one orbit the data cannot tell from a straight line spoils the batch
            xo = np.full(r.shape, np.nan)
        gain = np.einsum("jk,jk->j", r, xo)
        bad = ~((gain >= 0) & (gain <= self.null * (1 + 1e-9)))        # no least-squares fit does this: a matrix that is singular to rounding
        if bad.any():
            xo[bad] = np.einsum("jkl,jl->jk", np.linalg.pinv(np.nan_to_num(S[bad]), rcond=1e-12, hermitian=True), np.nan_to_num(r[bad]))
            gain[bad] = np.clip(np.einsum("jk,jk->j", r[bad], xo[bad]), 0.0, self.null)
        return self.null - gain, self.xf0 - np.einsum("jfk,jk->jf", W, xo), xo, dict(S=S, W=W, Gfo=Gfo, CC=CC)

    def xy(self, period_yr, e, tau):
        """``X = cos E - e`` and ``Y = sqrt(1 - e^2) sin E`` of each orbit (rows) at the distinct times (columns)."""
        P, e, tau = (np.atleast_1d(np.asarray(v, float))[:, None] for v in (period_yr, e, tau))
        E = kepler_E(TWO_PI * (self.dt[None, :] / P - tau), e)
        return np.cos(E) - e, np.sqrt(1.0 - e * e) * np.sin(E)

    def _terms(self, period_yr, e, tau):
        """Chi-squared, parallax and orbit constants, and the inverse covariance of those five, at each orbit."""
        chi2, xf, xo, k = self.solve(*self.xy(period_yr, e, tau))
        return chi2, np.column_stack([xf[:, IP], xo]), k

    def at(self, period_yr, e, tau, chunk=2000, spread=False):
        """Rows of ``COLUMNS`` (period in days) for any number of orbits; with ``spread`` also the covariances of their
        (parallax, A, B, F, G), shape (J, 5, 5)."""
        P, e, tau = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (period_yr, e, tau)))
        out, cov = [np.empty((0, len(COLUMNS)))], [np.empty((0, 5, 5))]
        for i in range(0, len(P), chunk):
            s = slice(i, i + chunk); chi2, p, k = self._terms(P[s], e[s], tau[s])
            out.append(np.column_stack([P[s] * 365.25, e[s], tau[s] % 1.0, chi2, p]))
            if spread:
                cov.append(self._spread(k))
        return (np.vstack(out), np.concatenate(cov)) if spread else np.vstack(out)

    def _spread(self, k):
        """Covariance of (parallax, A, B, F, G) from what ``_terms`` returns with them."""
        Si = np.linalg.pinv(k["S"], rcond=1e-12, hermitian=True); w = k["W"][:, IP]
        c = np.empty((len(Si), 5, 5)); c[:, 1:, 1:] = Si; c[:, 0, 1:] = c[:, 1:, 0] = -np.einsum("jk,jkl->jl", w, Si)
        c[:, 0, 0] = self.Gi[IP, IP] + np.einsum("jk,jkl,jl->j", w, Si, w)
        return c

    def _information(self, k):
        """The inverse of ``_spread``, not by inverting it."""
        u = np.insert(k["W"][:, IP], 0, 1.0, axis=1); L = u[:, :, None] * u[:, None, :] / self.Gi[IP, IP]; L[:, 1:, 1:] += k["S"]
        return L

    def _ends(self, p, k, rise):
        """``mass_ends`` from what ``_terms`` returns."""
        return mass_ends(p, rise, ellipsoids(p, self._spread(k), self._information(k), rise))

    def masses(self, period_yr, e, tau, limit, chunk=2000):
        """The orbits with a chi-squared below ``limit``, as rows of ``COLUMNS``, and the lowest and the highest mass function that each gives
        when its linear terms are moved from their best values as far as that limit allows."""
        P, e, tau = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (period_yr, e, tau)))
        out, ends = [np.empty((0, len(COLUMNS)))], [np.empty((0, 2))]
        for i in range(0, len(P), chunk):
            s = slice(i, i + chunk); chi2, p, k = self._terms(P[s], e[s], tau[s]); ok = np.isfinite(chi2) & (chi2 < limit) & (p[:, 0] > 0)
            if ok.any():
                out.append(np.column_stack([P[s] * 365.25, e[s], tau[s] % 1.0, chi2, p])[ok]); k = {n: v[ok] for n, v in k.items()}
                ends.append(np.exp(3.0 * self._ends(p[ok], k, limit - chi2[ok])) / P[s][ok, None] ** 2)
        return np.vstack(out), np.vstack(ends)

    def draw(self, period_yr, e, tau, rng):
        """(parallax, A, B, F, G) at each orbit, drawn from the Gaussian that the data leave of them."""
        r, cov = self.at(period_yr, e, tau, spread=True); v, V = np.linalg.eigh(cov)
        return r[:, 4:] + np.einsum("jkl,jl->jk", V, np.sqrt(np.clip(v, 0, None)) * rng.standard_normal(v.shape))

    def circular(self, periods_d, chunk=1000):
        """Chi-squared of the best circular orbit at each period."""
        out = []
        for i in range(0, len(periods_d), chunk):
            M = TWO_PI * self.dt[None, :] / (np.asarray(periods_d[i:i + chunk], float)[:, None] / 365.25)
            out.append(self.solve(np.cos(M), np.sin(M))[0])
        return np.concatenate(out)

    def eccentric(self, periods_d, e, n_tau, n_table=4096, chunk=2000):
        """Chi-squared at ``n_tau`` phases of each period for one eccentricity, shape (periods, phases); the orbit is read off a table."""
        E = kepler_E(np.linspace(0.0, TWO_PI, n_table + 1), e); x, y = np.cos(E) - e, np.sqrt(1.0 - e * e) * np.sin(E)
        dx, dy = np.append(np.diff(x), 0.0), np.append(np.diff(y), 0.0)
        P = np.repeat(np.asarray(periods_d, float) / 365.25, n_tau); tau = np.tile(np.arange(n_tau) / n_tau, len(periods_d))
        out = []
        for i in range(0, len(P), chunk):
            s = slice(i, i + chunk); u = ((self.dt[None, :] / P[s][:, None] - tau[s][:, None]) % 1.0) * n_table
            k = u.astype(np.intp); u -= k
            out.append(self.solve(x[k] + u * dx[k], y[k] + u * dy[k])[0])
        return np.concatenate(out).reshape(len(periods_d), n_tau)

    # -- least squares --------------------------------------------------------------------------------
    def _products(self, th, linear):
        """The normal equations of the positions at rows of ``coordinates``, before the linear terms are eliminated.

        ``linear(X, Y)`` gives ``chi2, xf, xo, k`` as ``solve`` does.  Returns those and the products of the derivatives in the
        three coordinates with themselves (DD), the fixed columns (FD), the orbit columns (CD) and the residuals.
        """
        P, e, tau = elements(th); P, e = P[:, None], np.maximum(e, 1e-7)[:, None]; phi = TWO_PI * tau[:, None]
        cp, sp = np.cos(phi), np.sin(phi); w = TWO_PI * self.dt[None, :] / P
        E = kepler_E(w - phi, e); sE, cE = np.sin(E), np.cos(E)
        root = np.sqrt(1.0 - e * e); q = 1.0 / (1.0 - e * cE); X, Y = cE - e, root * sE
        chi2, xf, xo, k = linear(X, Y)
        Xe, Ye = -sE * sE * q - 1.0, root * cE * sE * q - e / root * sE           # derivatives in eccentricity ...
        Xp, Yp = sE * q, -root * cE * q                                            # ... and in the phase of periastron
        dX = np.stack([Xp * w, cp * Xe - sp / e * Xp, sp * Xe + cp / e * Xp], 2)
        dY = np.stack([Yp * w, cp * Ye - sp / e * Yp, sp * Ye + cp / e * Yp], 2)   # (J, times, 3)
        A, B, F, G = (xo[:, i][:, None] for i in range(4)); K2 = self.K2
        aa, ab, bb = K2[:, 0][None, :], K2[:, 1][None, :], K2[:, 2][None, :]
        w1, w2, w3 = A * A * aa + 2 * A * B * ab + B * B * bb, A * F * aa + (A * G + B * F) * ab + B * G * bb, F * F * aa + 2 * F * G * ab + G * G * bb
        dXt, dYt = dX.transpose(0, 2, 1), dY.transpose(0, 2, 1)                    # (J, 3, times)
        DD = (dXt * w1[:, None]) @ dX + (dYt * w3[:, None]) @ dY; m = (dXt * w2[:, None]) @ dY; DD += m + m.transpose(0, 2, 1)
        FD = (dXt @ self.Ka) * A[:, None] + (dXt @ self.Kb) * B[:, None] + (dYt @ self.Ka) * F[:, None] + (dYt @ self.Kb) * G[:, None]
        yD = np.einsum("jik,jk->ji", dXt @ self.Ky, xo[:, :2]) + np.einsum("jik,jk->ji", dYt @ self.Ky, xo[:, 2:])
        CD = np.empty((len(th), 3, 4))
        for col, (Z, u, v) in enumerate(((X, aa, ab), (X, ab, bb), (Y, aa, ab), (Y, ab, bb))):
            CD[:, :, col] = (dXt @ (Z * (A * u + B * v))[..., None] + dYt @ (Z * (F * u + G * v))[..., None])[..., 0]
        rD = yD - np.einsum("jif,jf->ji", FD, xf) - np.einsum("jik,jk->ji", CD, xo)
        return chi2, k, DD, FD, CD, rD

    def normal(self, th):
        """Chi-squared at rows of ``coordinates``, with half its gradient and half its curvature: the normal equations of a
        least-squares fit in which the linear terms follow along (variable projection)."""
        chi2, k, DD, FD, CD, rD = self._products(th, self.solve)
        rest = CD - FD @ k["W"]
        try:
            z = np.linalg.solve(k["S"], rest.transpose(0, 2, 1))
        except np.linalg.LinAlgError:
            z = np.linalg.pinv(k["S"], rcond=1e-12, hermitian=True) @ rest.transpose(0, 2, 1)
        return chi2, -rD, DD - FD @ self.Gi @ FD.transpose(0, 2, 1) - rest @ z

    def descend(self, th, p_min_d, p_max_d, e_max=0.99, n_iter=60, tol=1e-4, hold_period=False):
        """Levenberg-Marquardt from every row of ``coordinates`` at once, inside the limits; ``hold_period`` keeps the periods.

        An orbit at the highest eccentricity that would fit better beyond it moves along the limit.  Returns the end
        points, their chi-squared and half the curvature there (their inverse covariance).
        """
        lo, hi = np.log(p_min_d / 365.25), np.log(p_max_d / 365.25)

        def inside(t):
            t = t.copy(); t[:, 0] = np.clip(t[:, 0], lo, hi); e = np.hypot(t[:, 1], t[:, 2])
            t[:, 1:] *= np.where(e > e_max, e_max / np.maximum(e, 1e-12), 1.0)[:, None]
            return t

        th = inside(np.atleast_2d(np.asarray(th, float))); c, g, H = self.normal(th)
        lam = np.full(len(th), 1e-2); live = np.isfinite(c) & np.isfinite(H).all((1, 2))
        for _ in range(n_iter):
            i = np.where(live)[0]
            if not len(i):
                break
            e = np.hypot(th[i, 1], th[i, 2]); u = np.where(e[:, None] > 1e-9, th[i, 1:] / np.maximum(e, 1e-9)[:, None], [1.0, 0.0])
            R = np.zeros((len(i), 3, 3)); R[:, 0, 0] = 1.0; R[:, 1, 1:] = u; R[:, 2, 1] = -u[:, 1]; R[:, 2, 2] = u[:, 0]
            a, M = np.einsum("jkl,jl->jk", R, g[i]), R @ H[i] @ R.transpose(0, 2, 1)          # along ln period, eccentricity and phase
            held = np.column_stack([np.full(len(i), hold_period), (e > e_max * (1.0 - 1e-9)) & (a[:, 1] < 0), np.zeros(len(i), bool)])
            M[:, 2, 2] -= np.where(held[:, 1], a[:, 1] / np.maximum(e, 1e-9), 0.0)             # the limit is a circle
            d = np.maximum(np.einsum("jkk->jk", M), 1e-12); a[held] = 0.0; M[held] = 0.0; M.transpose(0, 2, 1)[held] = 0.0
            M[:, range(3), range(3)] = d * (1.0 + lam[i][:, None])
            step = -np.einsum("jlk,jl->jk", R, np.einsum("jkl,jl->jk", np.linalg.pinv(M, hermitian=True), a))
            # no step may move the far end of the data by more than a tenth of a cycle: beyond that the derivative says nothing
            cap = np.minimum(0.1 * np.exp(th[i, 0]) / max(self.span, 1e-6), 0.3)
            step *= np.minimum(1.0, np.minimum(cap / np.maximum(np.abs(step[:, 0]), 1e-15), 0.3 / np.maximum(np.hypot(step[:, 1], step[:, 2]), 1e-15)))[:, None]
            new = inside(th[i] + step); step = new - th[i]
            hope = -2.0 * np.einsum("jk,jk->j", g[i], step) - np.einsum("jk,jkl,jl->j", step, H[i], step)    # what the step promises to gain
            cn, gn, Hn = self.normal(new); ok = np.isfinite(cn) & (cn < c[i]) & np.isfinite(Hn).all((1, 2))
            j = i[ok]; th[j], c[j], g[j], H[j] = new[ok], cn[ok], gn[ok], Hn[ok]
            lam[i] = np.where(ok, np.maximum(lam[i] * 0.2, 1e-9), lam[i] * 6.0)
            live[i] = (lam[i] < 1e9) & (hope > tol)
        return th, c, H


class JointSurface(Surface):
    """``Surface`` of a model with velocities (``joint.JointModel``).

    ``at``, ``normal`` and ``descend`` fit both together.  ``circular`` and ``eccentric`` fit each on its own and add the two
    chi-squared, which is quicker and a lower limit on that of the joint fit: enough to tell which periods are worth a try.
    """

    has_rv = True

    def __init__(self, mod):
        super().__init__(mod); self.span = float(np.ptp(np.concatenate([self.dt, mod.rv_dt])))

    def quick(self, period_yr, e, tau, steps=4):
        """Chi-squared after the first steps of the joint fit at each orbit: an upper limit, close enough to rank orbits."""
        sf = copy(self); sf.mod = copy(self.mod); sf.mod.max_iter = steps
        return sf.at(period_yr, e, tau)[:, 3]

    def _velocities(self, periods_d, e, tau, chunk=2000):
        """Chi-squared of the velocities alone at each orbit, with an amplitude and a zero point of their own."""
        P = np.asarray(periods_d, float) / 365.25
        return np.concatenate([self.mod._rv_terms(P[i:i + chunk], e, tau[i:i + chunk])[3] for i in range(0, len(P), chunk)])

    def circular(self, periods_d, chunk=1000):
        return super().circular(periods_d, chunk) + self._velocities(periods_d, 0.0, np.zeros(len(periods_d)))

    def eccentric(self, periods_d, e, n_tau, **kw):
        c = super().eccentric(periods_d, e, n_tau, **kw)
        return c + self._velocities(np.repeat(periods_d, n_tau), e, np.tile(np.arange(n_tau) / n_tau, len(periods_d))).reshape(c.shape)

    def _terms(self, period_yr, e, tau):
        r = self._both(period_yr, e, tau, self.xy(period_yr, e, tau))
        return r["chi2"], r["p"], r

    def _both(self, period_yr, e, tau, xy):
        """The joint solution of the model, from this class's faster one for the positions."""
        chi2, xf, xo, k = self.solve(*xy); r = self.mod._joint(period_yr, e, tau, positions=(chi2, xf, xo, k["S"], k["W"]))
        return dict(r, Gfo=k["Gfo"], CC=k["CC"])

    def _spread(self, k):
        return k["dp"] @ k["cov"] @ k["dp"].transpose(0, 2, 1)

    def _ends(self, p, k, rise):
        return mass_ends(p, rise, self.mod.systems(k, rise), self.mod.far(k, rise))

    def draw(self, period_yr, e, tau, rng, chunk=2000):
        """As above, from a Gaussian in the coordinates of the joint fit (``JointModel.drawn``)."""
        s = [slice(i, i + chunk) for i in range(0, len(period_yr), chunk)]
        return np.vstack([self.mod.drawn(self._terms(period_yr[i], e[i], tau[i])[2], rng)[0] for i in s])

    def normal(self, th):
        mod, nf = self.mod, self.nf; r = {}

        def linear(X, Y):                                 # the normal equations of the positions, at the linear terms of the joint fit
            r.update(self._both(*elements(th), (X, Y)))
            return r["chi2"], r["xf"], r["xo"], r

        chi2, k, DD, FD, CD, rD = self._products(th, linear); g, n = r["g"], len(th)
        N = np.zeros((n, 7 + nf, 7 + nf)); N[:, :3, :3] = DD; N[:, :3, 3:3 + nf] = FD; N[:, :3, 3 + nf:] = CD
        N[:, 3:3 + nf, 3:3 + nf] = self.Gff; N[:, 3:3 + nf, 3 + nf:] = k["Gfo"]; N[:, 3 + nf:, 3 + nf:] = k["CC"]
        N[:, 3:, :3] = N[:, :3, 3:].transpose(0, 2, 1); N[:, 3 + nf:, 3:3 + nf] = N[:, 3:3 + nf, 3 + nf:].transpose(0, 2, 1)
        i = np.r_[0:3, 3 + IP, 3 + nf:7 + nf]             # parallax and orbit constants enter through the coordinates of the joint fit ...
        N[:, :, i[3:]] = N[:, :, i[3:]] @ r["dp"]; N[:, i[3:], :] = r["dp"].transpose(0, 2, 1) @ N[:, i[3:], :]
        dX, dY = rv_slopes(mod.rv_dt, *elements(th)); V = np.zeros((n, mod.n_rv, 8))
        V[:, :, 6:] = r["D"][:, :, ::-1]                  # ... in which the velocities are linear
        V[:, :, :3] = KAPPA * (dX * g[:, :1, None] + dY * g[:, 1:, None]); V = mod.rv_R @ V; N[np.ix_(range(n), i, i)] += V.transpose(0, 2, 1) @ V
        s = 1.0 / np.sqrt(np.maximum(np.einsum("jkk->jk", N[:, 3:, 3:]), 1e-300)); L = N[:, 3:, 3:] * s[:, :, None] * s[:, None, :]
        Q = N[:, :3, 3:] * s[:, None, :]
        H = N[:, :3, :3] - Q @ np.linalg.pinv(L, rcond=1e-12, hermitian=True) @ Q.transpose(0, 2, 1)
        res = mod.rv_Rv - np.einsum("jnk,jk->jn", r["D"], g) @ mod.rv_R.T
        return chi2, -rD - np.einsum("jni,jn->ji", V[:, :, :3], res), H


def _ln_size(p, soft=0.0):
    """ln(a0 / parallax) of terms (parallax, A, B, F, G) along the last axis, and its derivative in them; NaN where the parallax is not positive.

    The size has a kink at orbits seen face-on, where one of ``_halves`` is zero.  ``soft`` rounds it off for the derivative, over that fraction
    of the size.
    """
    z1, z2 = _halves(p); a, b = np.abs(z1), np.abs(z2); plx = np.where(p[..., 0] > 0, p[..., 0], np.nan); s = soft * (a + b)
    u, v = z1 / np.hypot(a, s), z2 / np.hypot(b, s)
    d = np.stack([-(a + b) / plx, u.real + v.real, u.imag - v.imag, -u.imag - v.imag, u.real - v.real], axis=-1)
    return np.log((a + b) / (2.0 * plx)), d / (a + b)[..., None]


def ellipsoids(p, cov, Lam, rise):
    """Where the positions allow the terms (parallax, A, B, F, G), for ``mass_ends``: an ellipsoid about ``p``, and its two slices of orbits seen
    face-on.  The smallest orbit is often one of these, and the size has a kink there.  ``Lam`` is the inverse of the covariance ``cov``."""
    def about(centre, c, k):
        return c, k, lambda x: (x - centre, None), lambda q: (centre[:, None] + q, np.zeros(q.shape[:2]))

    out = [about(p, cov, np.sqrt(rise))]
    for Q in FACE_ON:
        M = Q.T @ Lam @ Q; s = 1.0 / np.sqrt(np.maximum(np.einsum("jkk->jk", M), 1e-300)); s = s[:, :, None] * s[:, None, :]
        c = Q @ (np.linalg.pinv(M * s, rcond=1e-12, hermitian=True) * s) @ Q.T; centre = np.einsum("jkl,jl->jk", c @ Lam, p); d = centre - p
        left = rise - np.einsum("jk,jkl,jl->j", d, Lam, d); out.append(about(centre, c, np.sqrt(np.where(left >= 0, left, np.nan))))
    return out


WAY = np.concatenate([2.0 ** np.arange(-6, -2), np.arange(2, 9) / 8.0])      # places tried on the way to a point on the ellipsoid


def mass_ends(p, rise, systems, start=None, steps=6):
    """The lowest and the highest ln(a0 / parallax) that linear terms give whose chi-squared is at most ``rise`` above the least: shape (J, 2).

    ``p`` are the best (parallax, A, B, F, G) at each orbit and ``systems`` tell where to look: see ``ellipsoids`` for the positions alone and
    ``JointModel.systems`` with velocities.  ``start`` (2, J, 5) are allowed terms to begin with for either end.

    The slope of ln(a0 / parallax) at the terms reached tells which point of each ellipsoid should be the end.  The best allowed one of some
    places on the way there is the next (the method of Frank and Wolfe).  One step along the slope at the best terms, which is what error
    propagation does, passes through the smallest orbit where the size is known to a few sigma.  The highest is infinite where the parallax
    may be zero.
    """
    j, out = np.arange(len(p)), []
    with np.errstate(all="ignore"):
        for i, sign in enumerate((-1.0, 1.0)):
            x, best = p.copy(), sign * _ln_size(p)[0]
            if start is not None:
                f = sign * _ln_size(start[i])[0]; better = f > best; x[better], best[better] = start[i][better], f[better]
            for n in range(steps):
                slope, tried = _ln_size(x, 0.5 ** (n + 1))[1], []
                for cov, k, into, back in systems:
                    q, dp = into(x); d = slope if dp is None else np.einsum("jkl,jk->jl", dp, slope); to = np.einsum("jkl,jl->jk", cov, d)
                    to = to * (sign * k / np.sqrt(np.einsum("jk,jk->j", d, to)))[:, None]
                    q = q[:, None] + WAY[:, None] * (to - q)[:, None]; tried.append(back(q))
                    for _ in range(0 if start is None else 2):        # no ellipsoid with velocities: the same directions, out to the limit
                        q = q * np.clip(np.sqrt(0.998 * rise[:, None] / tried[-1][1]), 0.3, 3.0)[..., None]; tried.append(back(q))
                terms, up = (np.concatenate(v, axis=1) for v in zip(*tried)); ok = up <= rise[:, None] * (1.0 + 1e-9)
                f = np.where(ok, sign * _ln_size(terms)[0], -np.inf); f = np.where(np.isfinite(f), f, -np.inf)
                if sign > 0:
                    f[ok & (terms[..., 0] <= 0)] = np.inf
                m = np.argmax(f, axis=1); better = f[j, m] > best; x[better], best[better] = terms[j, m][better], f[j, m][better]
            out.append(sign * best)
    return np.column_stack(out)


def with_limits(cfg, mod: OrbitModel):
    """``cfg`` with the shortest period to look for chosen for the star, where ``p_min_d`` leaves it open (None).

    That is 10 d, or 1 d where the parallax of the single-star fit exceeds 2 mas and five times its error: an orbit of a
    few days is too small to be seen from further away (arXiv:2612.30798, section 2.5).
    """
    if cfg.p_min_d is not None:
        return cfg
    near = mod.xf0[IP] > max(2.0, 5.0 * float(np.sqrt(mod.Gff_inv[IP, IP])))
    return replace(cfg, p_min_d=1.0 if near else 10.0)


def surface(mod: OrbitModel) -> Surface:
    """The ``Surface`` for a model, with its velocities if it has any."""
    return (JointSurface if getattr(mod, "has_rv", False) else Surface)(mod)


def period_grid(span_yr, p_min_d, p_max_d, per_cycle=5, max_step=0.02):
    """Trial periods (days, rising): ``per_cycle`` steps in frequency for each cycle over the data, and none longer than ``max_step``."""
    f, end, df = 1.0 / p_max_d, 1.0 / p_min_d, 1.0 / (per_cycle * max(span_yr, 0.1) * 365.25)
    n = int(np.ceil(np.log(max(min(df / max_step, end), f) / f) / np.log1p(max_step)))
    low = f * (1.0 + max_step) ** np.arange(n + 1); high = np.arange(low[-1] + df, end, df)
    return 1.0 / np.unique(np.clip(np.concatenate([low, high, [end]]), f, end))[::-1]


def dips(y):
    """Indices of the local minima of a curve, deepest first."""
    z = np.concatenate([[np.inf], np.where(np.isfinite(y), y, np.inf), [np.inf]])
    i = np.where((z[1:-1] <= z[:-2]) & (z[1:-1] < z[2:]))[0]
    return i[np.argsort(y[i])]


def search(mod: OrbitModel | Surface, p_min_d=10.0, p_max_d=20000.0, e_max=0.99, n_dips=12, n_long=40, n_start=120) -> pd.DataFrame:
    """Distinct minima of chi-squared between two periods, best first.

    One row per minimum with ``COLUMNS``, the orbit size ``a0``, inclination and mass function, the errors
    ``P_err`` and ``e_err`` from the curvature at the minimum, and ``dchi2`` above the best.

    With velocities the periods worth a try come from the positions alone and from both.  A few precise velocities make
    chi-squared so spiky in period and phase that a grid steps over the right place: until the least squares start, their
    errors are widened by a third of their scatter.
    """
    sf = mod if isinstance(mod, Surface) else surface(mod); T = sf.span * 365.25; periods = period_grid(sf.span, p_min_d, p_max_d)
    curves, guide = [Surface.circular(sf, periods)], sf
    if sf.has_rv:
        guide = JointSurface(sf.mod.widened(1 / 3)); curves.append(guide.circular(periods))
    cand, tops = [np.exp(np.linspace(np.log(max(p_min_d, min(T / 4, 0.5 * p_max_d))), np.log(p_max_d), n_long))], []
    for c in curves:
        top = periods[dips(c)[:n_dips]]; tops.append(top); f = 1.0 / top[:4]
        near = np.concatenate([f + k / T for k in (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)]) if len(f) else np.array([])
        cand += [top, 1.0 / near[near > 1.0 / p_max_d], 2 * top[:4], 3 * top[:4]]
    cand = np.unique(np.concatenate(cand)); cand = cand[(cand >= p_min_d) & (cand <= p_max_d)]; top = np.concatenate(tops)
    starts = [np.column_stack([top, np.full(len(top), 1e-3), np.zeros(len(top))])]
    for e, n in E_PHASES:
        if e > e_max:
            continue
        c = guide.eccentric(cand, e, n)
        for i in np.argsort(np.nanmin(c, axis=1))[:n_long]:             # the two best separate phases of each of the best periods
            starts += [[[cand[i], e, (j % n) / n]] for j in dips(np.concatenate([c[i], c[i][:1]]))[:2]]
    P, e, tau = np.vstack(starts).T; c = guide.at(P / 365.25, e, tau)[:, 3]
    return descend_from(sf, np.column_stack([P, e, tau])[np.argsort(c)[:n_start]], p_min_d, p_max_d, e_max)


def descend_from(sf: Surface, starts, p_min_d, p_max_d, e_max=0.99) -> pd.DataFrame:
    """The distinct minima that least squares reach from orbits given as rows of (period in days, eccentricity, phase); see ``search``."""
    th, c, H = sf.descend(coordinates(*np.asarray(starts, float).T), p_min_d, p_max_d, e_max)
    o = np.argsort(c); o = o[np.isfinite(c[o])]; th, H = th[o], H[o]
    if not len(o):
        raise ValueError("no orbit can be fitted to these data")
    g = sf.at(*elements(th)); d = pd.DataFrame(g, columns=COLUMNS)
    cov = np.linalg.pinv(H, hermitian=True); u = th[:, 1:] / np.maximum(g[:, 1], 1e-7)[:, None]
    d["P_err"] = d.P_d * np.sqrt(np.clip(cov[:, 0, 0], 0, None)); d["e_err"] = np.sqrt(np.clip(np.einsum("ji,jik,jk->j", u, cov[:, 1:, 1:], u), 0, None))
    P, e, near = d.P_d.to_numpy(), d.e.to_numpy(), np.maximum(2e-3, np.minimum(2 * (d.P_err / d.P_d).to_numpy(), 0.05)); keep = []
    for i in range(len(d)):                               # the same minimum reached from another start is dropped
        k = np.array(keep, int)
        if np.isfinite(g[i, 3]) and not (np.isclose(np.log(P[i] / P[k]), 0.0, rtol=0, atol=near[k]) & (np.abs(e[i] - e[k]) < 0.05)).any():
            keep.append(i)
    d = d.iloc[keep].reset_index(drop=True); a0, incl = campbell(d.A, d.B, d.F, d.G)
    with np.errstate(all="ignore"):
        return d.assign(a0=a0, incl=incl, fm=mass_function(a0, d.parallax, d.P_d / 365.25), dchi2=d.chi2 - d.chi2.iloc[0])


class Samples:
    """Weighted samples of period, eccentricity and phase, and every orbit that was evaluated to get them.

    ``rows`` holds ``COLUMNS`` for each sample and ``weight`` its share of the posterior (they sum to one);
    ``seen`` holds the rows of all orbits evaluated on the way; ``n_eff`` is the effective number of samples.
    """

    def __init__(self, rows, weight, seen):
        self.rows, self.weight, self.seen = rows, weight, seen
        self.n_eff = float(1.0 / np.sum(weight ** 2)) if len(weight) else 0.0

    def table(self, sf: Surface, seed=0) -> pd.DataFrame:
        """The samples with parallax and orbit constants drawn at each orbit (``Surface.draw``) and what follows from them: ``a0``,
        ``incl``, ``fm`` and the velocity semi-amplitude ``K`` of a dark companion."""
        P, e, tau = self.rows[:, 0] / 365.25, self.rows[:, 1], self.rows[:, 2]; p = sf.draw(P, e, tau, np.random.default_rng(seed))
        x = dict(zip(("parallax", "A", "B", "F", "G"), p.T))
        with np.errstate(all="ignore"):                   # a parallax that is not positive gives neither mass nor velocity
            a0, incl = campbell(*p[:, 1:].T); fm = mass_function(a0, p[:, 0], P); K = np.where(p[:, 0] > 0, semi_amplitude(P, e, x), np.nan)
        return pd.DataFrame(dict(P_d=self.rows[:, 0], e=e, tau=tau, **x, a0=a0, incl=incl, fm=fm, K=K, weight=self.weight))


def kernels(M, widen=1.6, least=1e-12):
    """Kernels for sampling about points where the curvature is ``M`` (n, 3, 3): square roots ``L`` of their covariances, which are ``widen``
    times the inverses of ``M + WIDEST``, the inverses of ``L`` and the determinants of those.

    Rounding can leave the curvature of a very narrow minimum, such as one of a few days with velocities, with a negative
    eigenvalue.  Each matrix is therefore scaled to a unit diagonal and such eigenvalues are set to zero.
    """
    M = np.where(np.isfinite(M).all((1, 2))[:, None, None], M, 0.0); d = np.sqrt(np.maximum(np.einsum("cii->ci", M), 0.0) + np.diag(WIDEST))
    D = d[:, :, None] * d[:, None, :]; v, V = np.linalg.eigh(M / D); M = (V * np.maximum(v, 0.0)[:, None, :]) @ V.transpose(0, 2, 1) + WIDEST / D
    v, V = np.linalg.eigh(M); v = np.sqrt(np.maximum(v, least) / widen)
    return V / v[:, None, :] / d[:, :, None], (V * v[:, None, :] * d[:, :, None]).transpose(0, 2, 1), np.prod(v * d, axis=1)


def explore(sf: Surface, start, minima, p_min_d, p_max_d, e_max=0.99, n=1500, n_final=4000, rounds=8, n_kernels=150, seed=0) -> Samples:
    """Adaptive importance sampling of the orbits the data allow, from rows ``start`` and ``minima`` of ``COLUMNS``.

    The density is ``exp(-chi2 / 2)`` with a prior uniform in frequency, eccentricity and phase, the linear terms at
    their best values: the choice of OpenOrbit (section 3.5.1).  Integrating the linear terms out under flat priors
    would favour large orbits as the cube of their size, and samples would pile up at the longest period allowed.
    The proposal is a mixture of kernels shaped by the local curvature, centred on the minima and on samples of the
    round before.

    In the coordinates of the kernels that prior rises as 1 / e towards a circular orbit, and one sample close to e = 0 could
    hold most of the weight.  Where a kernel reaches e = 0, three in ten of its draws therefore have a uniform phase and an
    eccentricity from a half-normal distribution: their density rises in the same way.
    """
    rng = np.random.default_rng(seed); lo, hi = np.log(p_min_d / 365.25), np.log(p_max_d / 365.25)
    start, minima = (np.asarray(v, float) for v in (start, minima)); start = np.vstack([start, minima]); start = start[np.isfinite(start[:, 3])]
    floor = float(start[:, 3].min()); seen = [start]; near = start[start[:, 3] < floor + 30.0]; w = np.exp(-0.25 * (near[:, 3] - floor))
    fixed = coordinates(*minima[minima[:, 3] < floor + 30.0, :3].T); nu = 5.0

    def draw(centre, m):
        centre = np.vstack([centre, fixed]); L, Li, depth = kernels(sf.normal(centre)[2]); k = rng.integers(len(centre), size=m); c = centre[:, 1:]
        z = centre[k] + np.einsum("jkl,jl->jk", L[k], rng.standard_normal((m, 3))) / np.sqrt(rng.chisquare(nu, m) / nu)[:, None]
        # the draws that rise towards e = 0: phase, eccentricity (of scale s), and ln P where the kernel has it at that place, within sp
        ring = np.where(np.sum(np.einsum("ckl,cl->ck", np.linalg.pinv(L[:, 1:]), c) ** 2, axis=1) < 9.0, 0.3, 0.0)     # e = 0 within 3 sigma
        s = np.sqrt(np.sum(c ** 2, axis=1) + 0.5 * np.sum(L[:, 1:] ** 2, axis=(1, 2)))
        Q = np.einsum("ck,ckl->cl", Li[:, :, 0], Li); sp, slope = Q[:, 0] ** -0.5, -Q[:, 1:] / Q[:, :1]
        i = np.where(rng.random(m) < ring[k])[0]; j = k[i]; phi = TWO_PI * rng.random(len(i)); e = np.abs(rng.standard_normal(len(i))) * s[j]
        z[i, 1:] = np.column_stack([e * np.cos(phi), e * np.sin(phi)])
        z[i, 0] = centre[j, 0] + np.sum(slope[j] * (z[i, 1:] - c[j]), axis=1) + sp[j] * rng.standard_t(nu, len(i))
        z = z[(z[:, 0] >= lo) & (z[:, 0] <= hi) & (np.hypot(z[:, 1], z[:, 2]) <= e_max)]; z = z if len(z) else centre
        P, e, tau = elements(z); r = sf.at(P, e, tau); seen.append(r); q = np.empty(len(z)); top = 2.0 * nu / (nu + 1.0) / np.sqrt(TWO_PI) / (s * sp)
        for i in range(0, len(z), 1000):                  # density of the mixture at every draw, times its eccentricity
            d, ei = z[i:i + 1000, None, :] - centre[None], e[i:i + 1000, None]; u = np.einsum("cij,mcj->mci", Li, d)
            v = (d[:, :, 0] - np.sum(slope * d[:, :, 1:], axis=2)) / sp
            q[i:i + 1000] = np.mean((1.0 - ring) * ei * depth * (1.0 + np.sum(u * u, axis=2) / nu) ** (-0.5 * (nu + 3))
                                    + ring * top * np.exp(-0.5 * (ei / s) ** 2) * (1.0 + v * v / nu) ** (-0.5 * (nu + 1)), axis=1)
        lw = -0.5 * (r[:, 3] - floor) - z[:, 0] - np.log(np.maximum(q, 1e-300)); lw[~np.isfinite(lw)] = -np.inf
        w = np.exp(lw - lw.max()) if np.isfinite(lw).any() else np.ones(len(lw))
        return r, z, w / w.sum()

    size = min(n_kernels, 4 * len(near)); r, z, w = draw(coordinates(*near[rng.choice(len(near), size=size, p=w / w.sum()), :3].T), n)
    for _ in range(rounds):
        n_eff, b = 1.0 / np.sum(w ** 2), 1.0
        if n_eff > 0.35 * n:
            break
        while n_eff < min(100, 0.1 * n) and b > 0.05:      # a few samples hold all the weight: flatten it before drawing new centres
            b *= 0.7; v = w ** b; v /= v.sum(); n_eff = 1.0 / np.sum(v ** 2)
        v = w ** b; r, z, w = draw(np.vstack([z[rng.choice(len(z), size=n_kernels, p=v / v.sum())], z[[np.argmin(r[:, 3])]]]), n)
    r, z, w = draw(np.vstack([z[rng.choice(len(z), size=n_kernels, p=w)], z[[np.argmin(r[:, 3])]]]), n_final)
    return Samples(r, w, np.vstack(seen))
