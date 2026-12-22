"""Astrometry and radial velocities fitted together.

Astrometry gives the orbit of the photocentre on the sky.  If the companion is dark the photocentre is the
visible star, so the same elements also give the star's motion along the line of sight: with the orbit size
in au (a0 / parallax) the radial velocity is fixed up to its sign and a constant.  Velocities therefore add
no free shape parameter, and they test two things astrometry cannot:

* which of the orbits that the astrometry allows is the true one.  On a given arc of sky a heavy companion on
  a long orbit and a light one on a short orbit look alike, but their velocity curves differ several-fold;
* whether the companion is dark.  Light from the companion shrinks the photocentre orbit but not the velocity
  of the star, so the velocities then come out larger than the astrometry predicts (``rv_scale`` above 1).

The model.  With ``X = cos E - e`` and ``Y = sqrt(1 - e^2) sin E`` the star's line-of-sight offset is
``C X + H Y`` where ``H + iC = +-sqrt(((A + G) + i(B - F)) ((A - G) - i(B + F)))`` follows from the four
Thiele-Innes constants of the sky orbit; the sign is the one thing astrometry leaves open (which node is the
ascending one).  The velocity is ``gamma + 4.7405 (C dX/dt + H dY/dt) / parallax`` km/s for constants in mas,
parallax in mas and time in years.

The fit.  For fixed period, eccentricity and phase the astrometric chi-squared is an exact quadratic in the
linear terms, so it reduces to a 5 x 5 quadratic in ``p = (parallax, A, B, F, G)``.  The velocity chi-squared
is an exact quadratic in ``g = (C, H) / parallax`` once the systemic velocity is profiled out.  The sum is
minimised by a damped Gauss-Newton iteration with analytic derivatives, in coordinates in which the velocities
are linear (``_chart``).  It starts from the solution of the positions, on both signs, and from terms that match
the velocities, and the best end is kept: with weak positions or precise velocities a single start often ended in
the wrong one of several minima.  Everything is vectorised over the phase grid like the astrometric solve.

Velocity zero points.  Every instrument has its own offset.  Each is given a Gaussian prior (``zp_sig``) about
the catalogue value and one systemic velocity is left free, which is the same as adding a common error to
all velocities of an instrument; a single epoch from a second survey then still carries weight.
"""
from __future__ import annotations

from copy import copy

import numpy as np
import pandas as pd

from .orbit import ORBIT, TWO_PI, T_REF, OrbitModel, kepler_E

KAPPA = 4.740470463533349          # km/s for 1 au/yr
IP = 4                             # index of the parallax among the fixed linear terms
RV_COLUMNS = ("t", "rv", "sig", "inst")


def rv_basis(dt, period_yr, e, taus):
    """Time derivatives of ``X = cos E - e`` and ``Y = sqrt(1 - e^2) sin E`` in 1/yr, shape (len(taus), len(dt)).

    ``period_yr`` and ``e`` are single values, or arrays with one orbit per phase.
    """
    taus = np.atleast_1d(np.asarray(taus, float))
    if np.size(period_yr) > 1 or np.size(e) > 1:
        period_yr, e = np.reshape(period_yr, (-1, 1)), np.reshape(e, (-1, 1))
    E = kepler_E(TWO_PI * (np.asarray(dt, float)[None, :] / period_yr - taus[:, None]), e)
    Edot = (TWO_PI / period_yr) / (1.0 - e * np.cos(E))
    return -np.sin(E) * Edot, np.sqrt(1.0 - e * e) * np.cos(E) * Edot


def rv_slopes(dt, period_yr, e, tau):
    """Derivatives of the two parts of ``rv_basis`` in ln period, e cos phi and e sin phi, with phi = 2 pi tau: two arrays (J, len(dt), 3).

    One orbit per element of the arrays ``period_yr``, ``e`` and ``tau``.
    """
    P, e, phi = (np.asarray(v, float)[:, None] for v in (period_yr, np.maximum(e, 1e-7), TWO_PI * np.asarray(tau))); n = TWO_PI / P
    w = TWO_PI * np.asarray(dt, float)[None, :] / P; E = kepler_E(w - phi, e); s, c = np.sin(E), np.cos(E)
    root, q, cp, sp = np.sqrt(1.0 - e * e), 1.0 / (1.0 - e * c), np.cos(phi), np.sin(phi); out = []
    for f, f_M, f_e in ((-s * q, (e - c) * q ** 3, -s * c * q ** 2), (root * c * q, -root * s * q ** 3, root * c * c * q ** 2 - e / root * c * q)):
        f_e = f_e + s * f_M                               # f_e: in eccentricity, f_M: in mean anomaly
        out.append(n[..., None] * np.stack([-f - w * f_M, cp * f_e + sp / e * f_M, sp * f_e - cp / e * f_M], axis=2))
    return out


def _halves(p):
    """``z1 = (A + G) + i (B - F)`` and ``z2 = (A - G) - i (B + F)`` from (parallax, A, B, F, G) along the last axis; ``(H + iC)^2`` is their product.

    With the Campbell elements they are ``a (1 + cos i) exp i(omega + Omega)`` and ``a (1 - cos i) exp i(omega - Omega)``.
    """
    return (p[..., 1] + p[..., 4]) + 1j * (p[..., 2] - p[..., 3]), (p[..., 1] - p[..., 4]) - 1j * (p[..., 2] + p[..., 3])


def _whole(parallax, z1, z2):
    """(parallax, A, B, F, G), along the first axis, from the parallax and the two of ``_halves``."""
    return np.stack([parallax, (z1 + z2).real / 2, (z1 - z2).imag / 2, -(z1 + z2).imag / 2, (z1 - z2).real / 2])


def _chart(p, g, one=None):
    """The coordinates of the joint fit at each row, and the derivative (J, 5, 5) of ``p`` = (parallax, A, B, F, G) in them.

    They are the parallax, the larger of z1 and z2 (``a``) and eta = (H + iC) / parallax, whose parts ``g`` holds; the smaller is
    (parallax eta)^2 / a.  The velocities are linear in eta.  In A, B, F, G their slope is infinite for an orbit seen face-on.
    Returns whether z1 is the larger, ``a``, eta and the derivative.  With ``one`` given ``a`` is z1 where that is true and z2 elsewhere.
    """
    plx, eta = p[:, 0], g[:, 1] + 1j * g[:, 0]; z1, z2 = _halves(p); one = np.abs(z1) >= np.abs(z2) if one is None else one; o = np.zeros(len(p))
    a, b = np.where(one, z1, z2), np.where(one, z2, z1); a = np.where(np.abs(a) > 1e-12, a, 1e-12); r = 2 * plx ** 2 * eta / a
    da, db = np.stack([o, o + 1, o + 1j, o, o], axis=1), np.stack([2 * b / plx, -b / a, -1j * b / a, r, 1j * r], axis=1)
    first = np.tile(np.eye(5)[0], (len(p), 1)); one5 = one[:, None]
    return one, a, eta, np.moveaxis(_whole(first, np.where(one5, da, db), np.where(one5, db, da)), 0, 1)


def _moved(p, one, a, eta, q):
    """Rows of ``p`` and of ``g`` after a step ``q`` (J, 5) in the coordinates of ``_chart``, whose first three answers are the middle arguments."""
    plx, a, eta = p[:, 0] + q[:, 0], a + q[:, 1] + 1j * q[:, 2], eta + q[:, 3] + 1j * q[:, 4]; b = (plx * eta) ** 2 / a
    return _whole(plx, np.where(one, a, b), np.where(one, b, a)).T, np.column_stack([eta.imag, eta.real])


# (parallax, A, B, F, G) of an orbit seen face-on, where z2 or z1 is zero, from (parallax, real and imaginary part of the other one)
FACE_ON = tuple(np.array([[1, 0, 0], [0, 0.5, 0], [0, 0, 0.5 * s], [0, 0, -0.5], [0, 0.5 * s, 0]]) for s in (1, -1))


def line_of_sight(A, B, F, G):
    """Thiele-Innes constants (C, H) of the line of sight from those of the sky plane, on one of the two signs.

    The other solution is (-C, -H).  Units follow the input.
    """
    h = np.sqrt(((A + G) + 1j * (B - F)) * ((A - G) - 1j * (B + F)))
    return h.imag, h.real


def rv_curve(t, period_yr, e, tau, x, sign=1.0, t_ref=T_REF):
    """Radial velocity (km/s, systemic velocity not included) at Julian years ``t`` for linear terms ``x``."""
    Xd, Yd = rv_basis(np.atleast_1d(np.asarray(t, float)) - t_ref, period_yr, e, [tau % 1.0])
    C, H = line_of_sight(x["A"], x["B"], x["F"], x["G"])
    return sign * KAPPA * (C * Xd[0] + H * Yd[0]) / x["parallax"]


def semi_amplitude(period_yr, e, x):
    """Velocity semi-amplitude K (km/s) of the visible star for a dark companion."""
    C, H = line_of_sight(x["A"], x["B"], x["F"], x["G"])
    return KAPPA * TWO_PI * np.hypot(C, H) / (abs(x["parallax"]) * period_yr * np.sqrt(1.0 - e * e))


def prepare_rv(rv: pd.DataFrame | None, error_scale=None, error_floor=None, zp_sigma_default=2.0, sig_max=150.0,
               drop_inst=()):
    """The velocity table as the fit uses it: usable rows only, offsets applied, errors scaled and floored.

    Expects the columns of ``rvdata``: ``t`` (Julian year), ``rv``, ``sig`` (km/s), ``inst`` and optionally
    ``zp`` (offset to add), ``zp_sig`` (its uncertainty), ``flag`` (non-empty rows are left out).  Returns a
    DataFrame with ``t, v, sig, inst, zp_sig`` or None when fewer than two rows remain.
    """
    if rv is None or not len(rv):
        return None
    d = rv.copy()
    if "flag" in d:
        d = d[d["flag"].isna() | (d["flag"].astype(str).str.strip().isin(["", "nan", "0"]))]
    d = d[np.isfinite(d.t) & np.isfinite(d.rv) & np.isfinite(d.sig) & (d.sig > 0) & ~d.inst.astype(str).isin(set(drop_inst))]
    if not len(d):
        return None
    inst = d.inst.astype(str).to_numpy()
    scale = np.array([(error_scale or {}).get(k, 1.0) for k in inst], float)
    floor = np.array([(error_floor or {}).get(k, 0.0) for k in inst], float)
    zp = d.zp.fillna(0.0).to_numpy(float) if "zp" in d else np.zeros(len(d))
    zs = d.zp_sig.to_numpy(float) if "zp_sig" in d else np.full(len(d), np.nan)
    out = pd.DataFrame(dict(t=d.t.to_numpy(float), v=d.rv.to_numpy(float) + zp, sig=np.hypot(scale * d.sig.to_numpy(float), floor),
                            inst=inst, zp_sig=np.where(np.isfinite(zs), zs, zp_sigma_default),
                            key=d.key.astype(str).to_numpy() if "key" in d else np.arange(len(d)).astype(str)))
    out = out[out.sig < sig_max].sort_values("t").reset_index(drop=True)
    return out if len(out) >= 2 else None


class JointModel(OrbitModel):
    """``OrbitModel`` with radial velocities of the visible star, for a dark companion.

    ``rv`` is the table returned by ``prepare_rv`` (or None, which gives the astrometric model unchanged).
    The interface is that of ``OrbitModel``; chi-squared values include the velocities, and ``null_chi2`` is
    the single-star fit with a constant velocity.
    """

    def __init__(self, gaia=None, ground=None, rv=None, t_ref=T_REF, max_iter=30, **kw):
        super().__init__(gaia, ground, t_ref=t_ref, **kw)
        self.has_rv = rv is not None and len(rv) >= 2
        self.n_rv, self.max_iter = (len(rv) if self.has_rv else 0), max_iter
        self.null_ast = self.null_chi2
        if not self.has_rv:
            return
        iq = [i for i in range(len(self.fixed_names)) if i != IP]
        self._iq = np.array(iq, int)
        self._Nqq_inv = np.linalg.pinv(self.Gff[np.ix_(iq, iq)])
        self._Npq0 = self.Gff[IP, iq]
        self._set_rv(rv.reset_index(drop=True))

    def _set_rv(self, rv):
        self.rv = rv; self.rv_dt, v, sig = rv.t.to_numpy(float) - self.t_ref, rv.v.to_numpy(float), rv.sig.to_numpy(float)
        cov = np.diag(sig ** 2)
        for k in pd.unique(rv.inst):                      # a zero-point error is common to an instrument
            m = (rv.inst == k).to_numpy(); zs = float(rv.zp_sig[m].iloc[0])
            cov[np.ix_(m, m)] += zs ** 2
        one = np.ones(len(v)); self.rv_W1 = np.linalg.inv(cov) @ one; self.rv_1W1 = float(one @ self.rv_W1)
        R = np.linalg.inv(np.linalg.cholesky(cov)); u = R @ one       # brings velocities to units of their errors, the systemic velocity taken out:
        self.rv_logdet = -2.0 * float(np.log(np.diag(R)).sum())       # of the covariance: with chi-squared it compares fits with different errors
        self.rv_R = R - np.outer(u, u @ R) / (u @ u)
        self.rv_v, self.rv_sig, self.rv_Rv = v, sig, self.rv_R @ v
        self.rv_c0 = float(self.rv_Rv @ self.rv_Rv)       # chi-squared of a constant velocity
        self.null_chi2 = self.null_ast + self.rv_c0

    def with_jitter(self, s):
        """A copy in which a scatter ``s`` (km/s) joins the error of every velocity, in quadrature."""
        new = copy(self); new._set_rv(self.rv.assign(sig=np.hypot(self.rv_sig, s)))
        return new

    def widened(self, share):
        """A copy in which the errors of the velocities are widened by ``share`` of their scatter."""
        return self.with_jitter(share * np.std(self.rv_v))

    # -- pieces ------------------------------------------------------------------------------------
    @staticmethod
    def _los(p, sign):
        """g = sign (C, H) / parallax and its derivative with respect to p, with (C, H) as ``line_of_sight`` gives them."""
        plx, A, B, F, G = p.T; C, H = line_of_sight(A, B, F, G); h = H + 1j * C; hs = np.where(np.abs(h) < 1e-9, 1e-9, h); s = sign / plx
        g = np.stack([C, H], axis=1) * s[:, None]
        dh = np.stack([A - 1j * F, B - 1j * G, -F - 1j * A, -G - 1j * B], axis=1) / hs[:, None]
        Jg = np.empty((len(plx), 2, 5))
        Jg[:, :, 0] = -g / plx[:, None]
        Jg[:, 0, 1:] = dh.imag * s[:, None]; Jg[:, 1, 1:] = dh.real * s[:, None]
        return g, Jg

    def _rv_terms(self, period_yr, e, taus):
        """The velocity chi-squared for each phase as a sum of squares in g: |T g - t|^2 + rest, with T upper triangular.

        Returns the basis D (J, n, 2), T, t and rest.  Written out as a quadratic form the same sum is a small difference of
        large terms where the orbit is short and the velocities are precise, and rounding made it negative there.
        """
        D = KAPPA * np.stack(rv_basis(self.rv_dt, period_yr, e, taus), axis=2)
        x, y = (D[:, :, k] @ self.rv_R.T for k in (0, 1)); T, t = np.zeros((len(D), 2, 2)), np.empty((len(D), 2))
        T[:, 0, 0] = np.sqrt(np.einsum("jn,jn->j", x, x)); x = x / np.maximum(T[:, 0, 0], 1e-300)[:, None]; size = np.sqrt(np.einsum("jn,jn->j", y, y))
        for _ in range(2):                                # twice, for the digits that the first pass leaves
            c = np.einsum("jn,jn->j", x, y); y = y - c[:, None] * x; T[:, 0, 1] += c
        r = np.sqrt(np.einsum("jn,jn->j", y, y)); r = np.where(r > 1e-10 * size, r, 0.0)       # two columns alike to rounding count as one
        T[:, 1, 1] = r; y = np.where(r[:, None] > 0, y / np.where(r > 0, r, 1.0)[:, None], 0.0)
        t[:, 0] = x @ self.rv_Rv; left = self.rv_Rv - t[:, :1] * x
        t[:, 1] = np.einsum("jn,jn->j", y, left); left = left - t[:, 1:] * y
        return D, T, t, np.einsum("jn,jn->j", left, left)

    @staticmethod
    def _matching(p0, Lam, T, t, g, R):
        """Linear terms that match the velocities, one set per row, with their ``g``: another place to start the joint fit from.

        ``g`` is the prediction of the positions' solution ``p0`` on one sign and ``R R'`` its covariance.  It is moved to where the
        velocities want it, by the two covariances.  That fixes the product z1 z2 / parallax^2 (``_halves``) and leaves the node, the
        inclination and the scale open.  Of many ways to share it out the one that suits the positions best is taken, each with its
        best parallax: z1 or z2 of ``p0`` kept, the best orbit seen face-on in either direction, and a grid.
        """
        u, s, v = np.linalg.svd(T @ R, full_matrices=False); q = np.einsum("jkl,jk->jl", u, t - np.einsum("jkl,jl->jk", T, g)) * s / (1.0 + s * s)
        g = g + np.einsum("jkm,jlm,jl->jk", R, v, q)
        eta = g[:, 1] + 1j * g[:, 0]; eta = np.where(np.abs(eta) < 1e-12, 1e-12, eta)[:, None]; keep = []
        for z in _halves(p0):
            keep.append((z / np.maximum(p0[:, 0], 1e-3))[:, None])
        for Q in FACE_ON:
            x = np.einsum("jkl,jl->jk", np.linalg.pinv(Q.T @ Lam @ Q, hermitian=True), np.einsum("jkl,jl->jk", Q.T @ Lam, p0))
            keep.append(((x[:, 1] + 1j * x[:, 2]) / np.where(np.abs(x[:, 0]) > 1e-6, x[:, 0], 1e-6))[:, None])
        keep = [np.where(np.abs(z) < 1e-12, 1e-12, z) for z in keep]; x, a = (v.ravel() for v in np.meshgrid(np.arange(-2.0, 3.0), TWO_PI * np.arange(12) / 12))
        z1 = np.hstack([keep[0], eta ** 2 / keep[1], keep[2], eta ** 2 / keep[3], np.abs(eta) * np.exp(x + 1j * a)[None]])
        S = np.moveaxis(_whole(np.ones(z1.shape), z1, eta ** 2 / z1), 0, 2); LS = S @ Lam                                   # everything over the parallax
        b, c = np.maximum(np.einsum("jmk,jk->jm", LS, p0), 0.0), np.einsum("jmk,jmk->jm", LS, S); fine = np.isfinite(c) & (c > 0); c = np.where(fine, c, 1.0)
        k = np.argmax(np.where(fine, b * b / c, -1.0), axis=1); j = np.arange(len(k))
        return S[j, k] * np.maximum(b[j, k] / c[j, k], 1e-3)[:, None], np.column_stack([eta.imag, eta.real])

    def _joint(self, period_yr, e, taus, positions=None):
        """The joint minimum at each phase.  Returns a dict of arrays over the phases.

        ``positions`` is the solution for the positions alone where it is known: ``(chi2, xf, xo, S, W)``.
        """
        taus = np.atleast_1d(np.asarray(taus, float)); J = len(taus)
        if positions is None:
            chi2a, xf, xo, S, W = OrbitModel.solve(self, period_yr, e, taus)
            chi2a = chi2a - self.rv_c0                      # the base solve starts from null_chi2, which holds the velocities too
        else:
            chi2a, xf, xo, S, W = positions
        out = dict(chi2_ast_min=chi2a, xf_ast=xf, xo_ast=xo, S=S, W=W)
        Gfo = self.Gff @ W                                  # (J, n_fixed, 4)
        Npp = np.empty((J, 5, 5))
        Npp[:, 0, 0] = self.Gff[IP, IP]; Npp[:, 0, 1:] = Gfo[:, IP, :]; Npp[:, 1:, 0] = Gfo[:, IP, :]
        Npp[:, 1:, 1:] = S + Gfo.transpose(0, 2, 1) @ W
        Npq = np.empty((J, 5, len(self._iq)))
        Npq[:, 0, :] = self._Npq0; Npq[:, 1:, :] = Gfo[:, self._iq, :].transpose(0, 2, 1)
        K = Npq @ self._Nqq_inv                             # (J, 5, nq)
        Lam = Npp - K @ Npq.transpose(0, 2, 1)              # information on p, the other terms profiled out
        Lam = 0.5 * (Lam + Lam.transpose(0, 2, 1)); Lam = np.where(np.isfinite(Lam), Lam, 0.0)
        s = np.sqrt(np.maximum(np.einsum("jii->ji", Lam), 1e-300)); v, V = np.linalg.eigh(Lam / (s[:, :, None] * s[:, None, :]))
        U = (V * np.sqrt(np.clip(v, 0.0, None))[:, None, :]).transpose(0, 2, 1) * s[:, None, :]      # its square root: Lam = U'U
        Ui = V / np.sqrt(np.where(v > 1e-12 * v[:, -1:], v, np.inf))[:, None, :] / s[:, :, None]      # and one of its inverse, Ui Ui'
        p0 = np.column_stack([xf[:, IP], xo])
        D, T, t, rest = self._rv_terms(period_yr, e, taus); Nr = T.transpose(0, 2, 1) @ T

        # four starts for each orbit: the positions' own solution on either sign, and from each of these one that matches the velocities
        L2, U2, N2, T2, t2, ph = (np.concatenate([a] * 4) for a in (Lam, U, Nr, T, t, p0)); m = slice(2 * J)

        def left(p, g, i=slice(None)):                      # what remains of the positions and of the velocities, in units of the errors
            return np.einsum("jkl,jl->jk", U2[i], p - ph[i]), np.einsum("jkl,jl->jk", T2[i], g) - t2[i]

        def cost(p, g, i=slice(None)):
            u, w = left(p, g, i); F = np.einsum("jk,jk->j", u, u) + np.einsum("jk,jk->j", w, w)
            return np.where(np.isfinite(F), F, np.inf)

        p = ph.copy(); ok0 = p[:, 0] > 1e-6
        p[~ok0, 0] = 1e-3                                   # no line of sight is defined without a positive parallax
        g, Jg = self._los(p[m], np.repeat([1.0, -1.0], J)); pm, gm = self._matching(ph[m], L2[m], T2[m], t2[m], g, np.nan_to_num(Jg @ np.concatenate([Ui, Ui])))
        p[2 * J:] = pm; g = np.vstack([g, gm]); Fv = cost(p, g); w = left(p, g)[1]
        Fv[3 * J:][np.sum((w[2 * J:3 * J] - w[3 * J:]) ** 2, axis=1) < 1.0] = np.inf      # the last two starts agree: one will do
        lam = np.full(4 * J, 1e-3); i = np.where(np.isfinite(Fv))[0]           # i: the rows still on their way
        for _ in range(self.max_iter):
            u, w = left(p[i], g[i], i); one, a, eta, dp = _chart(p[i], g[i])
            Ju = U2[i] @ dp; Hm = Ju.transpose(0, 2, 1) @ Ju; Hm[:, 3:, 3:] += N2[i][:, ::-1, ::-1]      # g holds eta's parts in the other order
            grad = np.einsum("jki,jk->ji", Ju, u); grad[:, 3:] += np.einsum("jki,jk->ji", T2[i], w)[:, ::-1]
            s = 1.0 / np.sqrt(np.maximum(np.einsum("jii->ji", Hm), 1e-300)); Hm = Hm * s[:, :, None] * s[:, None, :] + lam[i][:, None, None] * np.eye(5)
            Hm = np.where(np.isfinite(Hm).all((1, 2))[:, None, None], Hm, np.eye(5)); grad = np.where(np.isfinite(grad), grad, 0.0)
            try:
                q = -s * np.linalg.solve(Hm, (s * grad)[..., None])[..., 0]
            except np.linalg.LinAlgError:                 # one matrix that is singular to the last digit spoils the batch
                q = -s * np.einsum("jkl,jl->jk", np.linalg.pinv(Hm, hermitian=True), s * grad)
            with np.errstate(all="ignore"):
                pn, gn = _moved(p[i], one, a, eta, q); Fn = np.where(pn[:, 0] > 1e-6, cost(pn, gn, i), np.inf)
            better = Fn < Fv[i]; done = better & (Fv[i] - Fn < 1e-5); j = i[better]
            p[j], g[j], Fv[j] = pn[better], gn[better], Fn[better]
            lam[i] = np.where(better, lam[i] * 0.2, lam[i] * 8.0)
            i = i[~(done | (lam[i] > 1e9))]
            if not len(i):
                break
        pick = np.argmin(Fv.reshape(4, J), axis=0) * J + np.arange(J)
        p, g, Fv = p[pick], g[pick], Fv[pick]; u, w = np.einsum("jkl,jl->jk", U, p - p0), np.einsum("jkl,jl->jk", T, g) - t
        C, H = line_of_sight(*p[:, 1:].T); sign = np.where(g[:, 0] * C + g[:, 1] * H < 0, -1.0, 1.0)       # relative to what line_of_sight() returns
        Jg = self._los(p, sign)[1]; Hm = Lam + Jg.transpose(0, 2, 1) @ Nr @ Jg
        dp = np.nan_to_num(_chart(p, g)[3]); Ju = U @ dp; Hq = Ju.transpose(0, 2, 1) @ Ju; Hq[:, 3:, 3:] += Nr[:, ::-1, ::-1]
        s = 1.0 / np.sqrt(np.maximum(np.einsum("jii->ji", Hq), 1e-300)); s = s[:, :, None] * s[:, None, :]
        cov = np.linalg.pinv(Hq * s, rcond=1e-12, hermitian=True) * s       # of the coordinates of the fit; dp takes it to p
        xfj = xf.copy(); xfj[:, IP] = p[:, 0]
        xfj[:, self._iq] = xf[:, self._iq] - np.einsum("jpq,jp->jq", K, p - p0)
        out.update(chi2=chi2a + Fv + rest, xf=xfj, xo=p[:, 1:].copy(), p=p, g=g, sign=sign, H=Hm, cov=cov, dp=dp, Lam=Lam, K=K, D=D, U=U, p0=p0, T=T, t=t,
                   chi2_rv=np.einsum("jk,jk->j", w, w) + rest, chi2_ast=chi2a + np.einsum("jk,jk->j", u, u))
        return out

    @staticmethod
    def drawn(r, rng):
        """Rows of ``p`` and of ``g`` drawn from what the data leave of them at each orbit of ``r``, the answer of ``_joint``.

        The draws are from a Gaussian in the coordinates of ``_chart``.  In the parallax, A, B, F and G precise velocities leave a
        curved surface, and most draws from a Gaussian there would miss the velocities by far more than their errors.
        """
        v, V = np.linalg.eigh(r["cov"]); q = np.einsum("jkl,jl->jk", V, np.sqrt(np.clip(v, 0.0, None)) * rng.standard_normal(v.shape))
        with np.errstate(all="ignore"):
            return _moved(r["p"], *_chart(r["p"], r["g"])[:3], q)

    @staticmethod
    def systems(r, rise):
        """Two sets of coordinates about the best terms at each orbit of ``r``, the answer of ``_joint``, for ``search.mass_ends``.

        One is the parallax, A, B, F and G themselves, in which the positions leave an ellipsoid; the other that of ``_chart``, for precise
        velocities.  Each is the covariance of steps from the best terms, how many times its ellipsoid is to be searched, a function that
        takes terms (J, 5) to steps and the derivative of the terms in them, and one that takes steps (J, M, 5) to terms and to the rise
        of chi-squared there, on the better sign of the velocities.  ``rise`` is the largest that is allowed.
        """
        p, best = r["p"], r["p"][:, None]; one, a, eta, _ = _chart(p, r["g"]); U, T = r["U"].transpose(0, 2, 1), r["T"].transpose(0, 2, 1)

        def eta_of(x):                                      # x: terms (J, M, 5)
            z1, z2 = _halves(x); h = np.sqrt(z1 * z2) / x[..., 0]; w = np.stack([h.imag, h.real], axis=-1) @ T
            return np.where(np.einsum("jmk,jk->jm", w, r["t"]) < 0, -h, h)

        def cost(x):
            h = eta_of(x); u, w = (x - r["p0"][:, None]) @ U, np.stack([h.imag, h.real], axis=-1) @ T - r["t"][:, None]
            return np.einsum("jmk,jmk->jm", u, u) + np.einsum("jmk,jmk->jm", w, w)

        def into(x):
            h = eta_of(x[:, None])[:, 0]; _, b, _, dp = _chart(x, np.column_stack([h.imag, h.real]), one)
            return np.column_stack([x[:, 0] - p[:, 0], (b - a).real, (b - a).imag, (h - eta).real, (h - eta).imag]), dp

        def out(q):
            plx = p[:, :1] + q[..., 0]; b = a[:, None] + q[..., 1] + 1j * q[..., 2]
            c = (plx * (eta[:, None] + q[..., 3] + 1j * q[..., 4])) ** 2 / b; larger = one[:, None]
            x = np.moveaxis(_whole(plx, np.where(larger, b, c), np.where(larger, c, b)), 0, 2); return x, cost(x) - least

        least = cost(best); k = 1.3 * np.sqrt(rise); straight = r["dp"] @ r["cov"] @ r["dp"].transpose(0, 2, 1)
        return (straight, k, lambda x: (x - p, None), lambda q: (best + q, cost(best + q) - least)), (r["cov"], k, into, out)

    @staticmethod
    def far(r, rise):
        """The terms with the smallest and with the largest a0 / parallax found at each orbit of ``r``, the answer of ``_joint``, that keep the
        velocities of the best ones and have a chi-squared at most ``rise`` above theirs: shape (2, J, 5), the best terms where none are found.

        What is left open is how z1 and z2 (``_halves``) share their product: the size and the angle of one of them over the parallax, with
        ``x`` the logarithm of the size, lowest for an orbit seen edge-on.  They are looked for on a grid, for either of the two, which is
        then narrowed about the best place, the one with the most room below the limit where several have the same size.  The parallax is
        the best one for each.
        """
        p, p0, Lam, J = r["p"], r["p0"], r["Lam"], len(r["p"]); j = np.arange(J); one, a, eta, _ = _chart(p, r["g"])
        u = np.einsum("jkl,jl->jk", r["U"], p - p0); Lp = np.einsum("jkl,jl->jk", Lam, p0); edge = np.log(np.abs(eta) + 1e-12)[:, None]
        need = np.einsum("jk,jk->j", p0, Lp) - np.einsum("jk,jk->j", u, u) - rise

        def tried(first, x, angle):                         # first: the size and the angle are those of z1
            z = np.exp(x + 1j * angle); y = eta[:, None] ** 2 / z
            S = np.moveaxis(_whole(np.ones(z.shape), np.where(first, z, y), np.where(first, y, z)), 0, 2)
            b, c = np.einsum("jmk,jk->jm", S, Lp), np.einsum("jmk,jmk->jm", S @ Lam, S); room = (b * b / c - need[:, None]) / rise[:, None]
            return np.where((b > 0) & (room >= 0), np.clip(room, 0.0, 1.0), np.nan), S * (b / c)[..., None]      # NaN: not allowed

        def best(sign, X, room):
            key = np.where(np.isfinite(room), sign * X + 0.9 * np.nan_to_num(room), -np.inf); m = np.argmax(key, axis=1); return m, np.isfinite(key[j, m])

        err = np.sqrt(np.abs(np.einsum("jii->ji", r["cov"]))); low = np.maximum(p[:, 0] - 4 * err[:, 0], 0.02 * p[:, 0])
        dx = np.maximum(np.log((np.abs(a) + 4 * np.hypot(err[:, 1], err[:, 2])) / low)[:, None] - edge, 0.1) / 13
        turn = np.array([0.02, 0.06, 0.15, 0.35, 0.8, 1.6]); X, T = (v.ravel() for v in np.meshgrid(np.arange(14), np.concatenate([-turn, [0.0, np.pi], turn])))
        X, z1, z2 = np.tile(X, 2), *_halves(p0); first = np.repeat(np.column_stack([one, ~one]), len(T), axis=1); x = edge + dx * X
        angle = np.column_stack([np.angle(a)[:, None] + T, np.angle(np.where(one, z2, z1))[:, None] + T]); room = tried(first, x, angle)[0]
        Xn, T = (v.ravel() for v in np.meshgrid(np.arange(-3, 4), np.arange(-2, 3) / 2)); out = []
        for sign in (-1, 1):
            k, found = best(sign, X, room); f, y, w = (v[j, k][:, None] for v in (first, x, angle)); terms = p.copy(); d, s = dx / 3, 0.3
            for _ in range(4):
                xn, wn = np.maximum(y + d * Xn, edge), w + s * T; r_, S = tried(f, xn, wn); m, hit = best(sign, Xn, r_); hit &= found
                terms[hit] = S[j, m][hit]; y[hit], w[hit] = xn[j, m][hit][:, None], wn[j, m][hit][:, None]; d, s = d / 3, s / 2.5
            out.append(terms)
        return np.stack(out)

    # -- OrbitModel interface ----------------------------------------------------------------------
    def solve(self, period_yr, e, taus):
        if not self.has_rv:
            return super().solve(period_yr, e, taus)
        r = self._joint(period_yr, e, taus)
        return r["chi2"], r["xf"], r["xo"], r["S"], r["W"]

    def gamma(self, D, g):
        """Systemic velocity that goes with one solution."""
        return float(self.rv_W1 @ (self.rv_v - D @ g) / self.rv_1W1)

    def fit(self, period_yr, e, tau, cov=False):
        if not self.has_rv:
            return super().fit(period_yr, e, tau, cov=cov)
        r = self._joint(period_yr, e, [tau % 1.0])
        x = dict(zip(self.fixed_names, r["xf"][0])); x.update(zip(ORBIT, r["xo"][0]))
        x.update(gamma=self.gamma(r["D"][0], r["g"][0]), rv_sign=float(r["sign"][0]))
        if not cov:
            return float(r["chi2"][0]), x
        return float(r["chi2"][0]), x, r["dp"][0] @ r["cov"][0] @ r["dp"][0].T

    def chi2_by_set(self, period_yr, e, tau):
        if not self.has_rv:
            return super().chi2_by_set(period_yr, e, tau)
        r = self._joint(period_yr, e, [tau % 1.0])
        res = self.yw - self.Fw @ r["xf"][0] - self._cols(period_yr, e, np.array([tau % 1.0]))[0] @ r["xo"][0]
        out = {str(k): [float(np.sum(res[self.lab == k] ** 2)), int(np.sum(self.lab == k))] for k in dict.fromkeys(self.lab)}
        out["rv"] = [float(r["chi2_rv"][0]), int(self.n_rv)]
        return out

    def residuals(self, period_yr, e, tau):
        """Astrometric residuals in units of the errors at the joint solution, in row order."""
        if not self.has_rv:
            return super().residuals(period_yr, e, tau)
        r = self._joint(period_yr, e, [tau % 1.0])
        return self.yw - self.Fw @ r["xf"][0] - self._cols(period_yr, e, np.array([tau % 1.0]))[0] @ r["xo"][0]

    def rv_residuals(self, period_yr, e, tau):
        """Velocity table with the model, the residual and the systemic velocity at the joint solution."""
        r = self._joint(period_yr, e, [tau % 1.0])
        m = r["D"][0] @ r["g"][0]; gam = self.gamma(r["D"][0], r["g"][0])
        return self.rv.assign(model=m + gam, resid=self.rv_v - m - gam, gamma=gam)

    def lnL(self, period_yr, e, tau):
        """Log-likelihood with the linear terms integrated out (Gaussian approximation for the five that the
        velocities depend on; exact for the rest)."""
        if not self.has_rv:
            return super().lnL(period_yr, e, tau)
        try:
            r = self._joint(period_yr, e, [tau % 1.0])
            s1, ld_s = np.linalg.slogdet(r["S"][0]); s2, ld_l = np.linalg.slogdet(r["Lam"][0]); s3, ld_h = np.linalg.slogdet(r["H"][0])
        except Exception:
            return -np.inf
        if min(s1, s2, s3) <= 0 or not np.isfinite(r["chi2"][0]):
            return -np.inf
        return -0.5 * float(r["chi2"][0]) - 0.5 * (self.logdet_ff + float(ld_s) - float(ld_l) + float(ld_h))

    def draw_linear(self, period_yr, e, tau, rng):
        if not self.has_rv:
            return super().draw_linear(period_yr, e, tau, rng)
        r = self._joint(period_yr, e, [tau % 1.0]); p, g = (v[0] for v in self.drawn(r, rng)); xf = r["xf"][0].copy()
        xf[self._iq] -= r["K"][0].T @ (p - r["p"][0]); xf[IP] = p[0]; v, V = np.linalg.eigh(self._Nqq_inv)
        xf[self._iq] += V @ (np.sqrt(np.clip(v, 0.0, None)) * rng.standard_normal(len(v)))
        x = dict(zip(self.fixed_names, xf)); x.update(zip(ORBIT, p[1:])); C, H = line_of_sight(*p[1:])
        x.update(gamma=self.gamma(r["D"][0], g), rv_sign=-1.0 if (g[0] * C + g[1] * H) * p[0] < 0 else 1.0)
        return x

    # -- tests the velocities make possible --------------------------------------------------------
    def rv_scale(self, period_yr, e, tau, joint=False):
        """Is the velocity signal the one a dark companion on this orbit would give?

        The predicted curve is scaled by a free factor ``q`` (and a free constant) and fitted to the
        velocities.  ``|q| = 1`` is a dark companion; ``|q| > 1`` means the star moves more than the
        photocentre, which is light from the companion; ``q = 0`` is no orbital signal.  The sign of ``q`` tells
        the two nodes apart.  By default the curve is that of the astrometry-only solution, so the test is
        independent of the velocities; ``joint=True`` uses the joint solution.

        Returns ``q``, its error, chi-squared for a constant velocity, for a dark companion (better sign) and
        for the free factor, and the predicted semi-amplitude in km/s.
        """
        tau = tau % 1.0
        if joint:
            r = self._joint(period_yr, e, [tau]); p = r["p"][0]
        else:
            c, xf, xo, _, _ = OrbitModel.solve(self, period_yr, e, [tau]); p = np.concatenate([[xf[0, IP]], xo[0]])
        if not p[0] > 0:
            return dict(q=np.nan, q_err=np.nan, chi2_const=self.rv_c0, chi2_dark=np.nan, chi2_free=np.nan, K_pred=np.nan, n=self.n_rv)
        _, T, t, rest = self._rv_terms(period_yr, e, [tau]); t = t[0]
        g = self._los(p[None, :], 1.0)[0][0]; w = T[0] @ g       # the predicted velocities, in units of the errors
        num, den = float(t @ w), float(w @ w)
        K = KAPPA * TWO_PI * float(np.hypot(g[0], g[1])) / (period_yr * np.sqrt(1.0 - e * e))
        if den <= 0:
            return dict(q=np.nan, q_err=np.nan, chi2_const=self.rv_c0, chi2_dark=np.nan, chi2_free=np.nan, K_pred=K, n=self.n_rv)
        q = num / den
        return dict(q=q, q_err=den ** -0.5, chi2_const=self.rv_c0, chi2_dark=float(rest[0] + np.sum((t - np.sign(num) * w) ** 2)),
                    chi2_free=float(rest[0] + np.sum((t - q * w) ** 2)), K_pred=K, n=self.n_rv)


def make_model(gaia, ground, rv=None):
    """``JointModel`` when there are velocities to use, otherwise the plain astrometric model."""
    return JointModel(gaia, ground, rv) if rv is not None and len(rv) >= 2 else OrbitModel(gaia, ground)


def curve_check(curves: pd.DataFrame, period_yr, e, tau, x, error_scale=1.0, q_grid=None, t_ref=T_REF, n_perm=400, seed=0):
    """The orbit against the chi-squared curves of the transits themselves, with no Gaussian summary in between.

    ``curves`` is the long table ``rvdata`` writes: ``transit_id, bjd, velocity, chi2`` on one velocity axis.  For
    a factor ``q`` on the velocity curve that the linear terms ``x`` predict, every transit's curve is read at
    its predicted velocity, the readings are summed, and the sum is minimised over the systemic velocity.
    Returns the chi-squared gained over a constant velocity at q = +1 and q = -1 (the two nodes), the best
    factor and the range where the sum is within 1 of its minimum.  A faint star's transits can each have several
    minima; this uses them as they are, so it checks what the Gaussian summaries (``JointModel.rv_scale``) say.

    Curves with many narrow minima give a gain of ten by chance once the systemic velocity is free, so the
    gain is not read against a chi-squared distribution: ``p_perm`` is the share of ``n_perm`` random
    reassignments of the predicted velocities to the transits that gain at least as much at q = +1 or -1.
    """
    q_grid = np.linspace(-3.0, 3.0, 121) if q_grid is None else np.asarray(q_grid, float)
    v = np.sort(curves.velocity.unique()); ids = curves.transit_id.unique()
    C = curves.pivot_table(index="transit_id", columns="velocity", values="chi2").reindex(index=ids, columns=v).to_numpy(float)
    ok = np.isfinite(C).all(axis=1)
    C, ids = C[ok] / error_scale ** 2, ids[ok]
    if len(C) < 3:
        return dict(n=int(len(C)))
    C = C - C.min(axis=1, keepdims=True)
    t = 2000.0 + (curves.groupby("transit_id").bjd.first().reindex(ids).to_numpy(float) - 2451545.0) / 365.25
    m = rv_curve(t, period_yr, e, tau, x, t_ref=t_ref)
    reach = float(np.abs(q_grid).max() * np.abs(m).max())
    G = v[(v >= v[0] + reach) & (v <= v[-1] - reach)]
    if len(G) < 10:
        return dict(n=int(len(C)), note="the velocity axis is too short for this orbit")
    T = np.array([np.min(sum(np.interp(G + q * mk, v, Ck) for mk, Ck in zip(m, C))) for q in q_grid])
    T0 = float(np.min(C.sum(axis=0)[(v >= G[0]) & (v <= G[-1])])); i = int(np.argmin(T)); near = q_grid[T <= T[i] + 1.0]

    def gain(mm):                                          # best of the two nodes, systemic velocity free
        return T0 - min(float(np.min(sum(np.interp(G + sg * mk, v, Ck) for mk, Ck in zip(mm, C)))) for sg in (1.0, -1.0))

    obs = gain(m); rng = np.random.default_rng(seed)
    null = np.array([gain(rng.permutation(m)) for _ in range(n_perm)]) if n_perm else np.array([])
    return dict(n=int(len(C)), dchi2_plus=T0 - float(np.interp(1.0, q_grid, T)), dchi2_minus=T0 - float(np.interp(-1.0, q_grid, T)),
                q_best=float(q_grid[i]), q_lo=float(near.min()), q_hi=float(near.max()), dchi2_best=T0 - float(T[i]),
                dchi2_dark=obs, p_perm=float((1 + np.sum(null >= obs)) / (n_perm + 1)) if n_perm else None,
                null_median=float(np.median(null)) if n_perm else None, K_pred=float(semi_amplitude(period_yr, e, x)))
