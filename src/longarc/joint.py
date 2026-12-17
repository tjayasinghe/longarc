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
minimised over ``p`` by a damped Gauss-Newton iteration with analytic derivatives, for both signs, and the
better sign is kept.  Everything is vectorised over the phase grid like the astrometric solve.

Velocity zero points.  Every instrument has its own offset.  Each is given a Gaussian prior (``zp_sig``) about
the catalogue value and one systemic velocity is left free, which is the same as adding a common error to
all velocities of an instrument; a single epoch from a second survey then still carries weight.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .orbit import ORBIT, TWO_PI, T_REF, OrbitModel, kepler_E

KAPPA = 4.740470463533349          # km/s for 1 au/yr
IP = 4                             # index of the parallax among the fixed linear terms
RV_COLUMNS = ("t", "rv", "sig", "inst")


def rv_basis(dt, period_yr, e, taus):
    """Time derivatives of ``X = cos E - e`` and ``Y = sqrt(1 - e^2) sin E`` in 1/yr, shape (len(taus), len(dt))."""
    taus = np.atleast_1d(np.asarray(taus, float))
    E = kepler_E(TWO_PI * (np.asarray(dt, float)[None, :] / period_yr - taus[:, None]), e)
    Edot = (TWO_PI / period_yr) / (1.0 - e * np.cos(E))
    return -np.sin(E) * Edot, np.sqrt(1.0 - e * e) * np.cos(E) * Edot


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
        self.rv = rv.reset_index(drop=True)
        self.rv_dt, v, sig = rv.t.to_numpy(float) - t_ref, rv.v.to_numpy(float), rv.sig.to_numpy(float)
        cov = np.diag(sig ** 2)
        for k in pd.unique(rv.inst):                      # a zero-point error is common to an instrument
            m = (rv.inst == k).to_numpy(); zs = float(rv.zp_sig[m].iloc[0])
            cov[np.ix_(m, m)] += zs ** 2
        Wm = np.linalg.inv(cov); one = np.ones(len(v))
        self.rv_W1 = Wm @ one; self.rv_1W1 = float(one @ self.rv_W1)
        self.rv_M = Wm - np.outer(self.rv_W1, self.rv_W1) / self.rv_1W1     # systemic velocity profiled out
        self.rv_v, self.rv_sig = v, sig
        self.rv_Mv = self.rv_M @ v
        self.rv_c0 = float(v @ self.rv_Mv)                # chi-squared of a constant velocity
        self.null_chi2 = self.null_ast + self.rv_c0
        iq = [i for i in range(len(self.fixed_names)) if i != IP]
        self._iq = np.array(iq, int)
        self._Nqq_inv = np.linalg.pinv(self.Gff[np.ix_(iq, iq)])
        self._Npq0 = self.Gff[IP, iq]

    # -- pieces ------------------------------------------------------------------------------------
    @staticmethod
    def _los(p, sign, h_prev=None):
        """g = sign (C, H) / parallax, its derivative with respect to p, and H + iC on a continuous branch."""
        plx = p[:, 0]; A, B, F, G = p[:, 1], p[:, 2], p[:, 3], p[:, 4]
        h = np.sqrt(((A + G) + 1j * (B - F)) * ((A - G) - 1j * (B + F)))
        if h_prev is not None:                            # the square root has a cut: stay on the branch we are on
            h = np.where((h * np.conj(h_prev)).real < 0, -h, h)
        hs = np.where(np.abs(h) < 1e-9, 1e-9, h)
        s = sign / plx
        g = np.stack([h.imag, h.real], axis=1) * s[:, None]
        dh = np.stack([A - 1j * F, B - 1j * G, -F - 1j * A, -G - 1j * B], axis=1) / hs[:, None]
        Jg = np.empty((len(plx), 2, 5))
        Jg[:, :, 0] = -g / plx[:, None]
        Jg[:, 0, 1:] = dh.imag * s[:, None]; Jg[:, 1, 1:] = dh.real * s[:, None]
        return g, Jg, h

    def _rv_terms(self, period_yr, e, taus):
        """Quadratic form of the velocity chi-squared in g for each phase: c0 - 2 b.g + g.N.g."""
        Xd, Yd = rv_basis(self.rv_dt, period_yr, e, taus)
        D = KAPPA * np.stack([Xd, Yd], axis=2)             # (J, n, 2)
        MD = np.matmul(self.rv_M, D)
        return D, np.einsum("jnk,n->jk", D, self.rv_Mv), np.matmul(D.transpose(0, 2, 1), MD)

    def _joint(self, period_yr, e, taus):
        """The joint minimum at each phase.  Returns a dict of arrays over the phases."""
        taus = np.atleast_1d(np.asarray(taus, float)); J = len(taus)
        chi2a, xf, xo, S, W = OrbitModel.solve(self, period_yr, e, taus)
        chi2a = chi2a - self.rv_c0                          # the base solve starts from null_chi2, which holds the velocities too
        out = dict(chi2_ast_min=chi2a, xf_ast=xf, xo_ast=xo, S=S, W=W)
        Gfo = self.Gff @ W                                  # (J, n_fixed, 4)
        Npp = np.empty((J, 5, 5))
        Npp[:, 0, 0] = self.Gff[IP, IP]; Npp[:, 0, 1:] = Gfo[:, IP, :]; Npp[:, 1:, 0] = Gfo[:, IP, :]
        Npp[:, 1:, 1:] = S + Gfo.transpose(0, 2, 1) @ W
        Npq = np.empty((J, 5, len(self._iq)))
        Npq[:, 0, :] = self._Npq0; Npq[:, 1:, :] = Gfo[:, self._iq, :].transpose(0, 2, 1)
        K = Npq @ self._Nqq_inv                             # (J, 5, nq)
        Lam = Npp - K @ Npq.transpose(0, 2, 1)              # information on p, the other terms profiled out
        Lam = 0.5 * (Lam + Lam.transpose(0, 2, 1))
        p0 = np.column_stack([xf[:, IP], xo])
        D, b, Nr = self._rv_terms(period_yr, e, taus)

        # both signs at once: rows 0..J-1 carry +, rows J..2J-1 carry -
        sign = np.concatenate([np.ones(J), -np.ones(J)])
        L2, b2, N2, ph = np.concatenate([Lam, Lam]), np.concatenate([b, b]), np.concatenate([Nr, Nr]), np.concatenate([p0, p0])

        def cost(p, g):
            d = p - ph
            return np.einsum("ji,jik,jk->j", d, L2, d) - 2.0 * np.einsum("jk,jk->j", b2, g) + np.einsum("ji,jik,jk->j", g, N2, g)

        p = ph.copy(); ok0 = p[:, 0] > 1e-6
        p[~ok0, 0] = 1e-3                                   # no line of sight is defined without a positive parallax
        g, Jg, h = self._los(p, sign); Fv = cost(p, g)
        lam = np.full(2 * J, 1e-3); live = np.ones(2 * J, bool); eye = np.eye(5)
        for _ in range(self.max_iter):
            r = np.einsum("jik,jk->ji", N2, g) - b2
            grad = np.einsum("jik,jk->ji", L2, p - ph) + np.einsum("jki,jk->ji", Jg, r)
            Hm = L2 + np.einsum("jki,jkl,jlm->jim", Jg, N2, Jg)
            dg = np.einsum("jii->ji", Hm)
            Hd = Hm + (lam[:, None] * np.maximum(dg, 1e-12))[:, :, None] * eye
            try:
                step = np.linalg.solve(Hd, -grad[..., None])[..., 0]
            except np.linalg.LinAlgError:
                step = np.stack([np.linalg.lstsq(Hd[j], -grad[j], rcond=None)[0] for j in range(2 * J)])
            pn = p + step; bad = ~np.isfinite(pn).all(axis=1) | (pn[:, 0] <= 1e-6)
            pn[bad] = p[bad]
            gn, Jn, hn = self._los(pn, sign, h); Fn = cost(pn, gn)
            better = live & ~bad & np.isfinite(Fn) & (Fn < Fv)
            gain = np.where(better, Fv - Fn, 0.0)
            p[better], g[better], Jg[better], h[better], Fv[better] = pn[better], gn[better], Jn[better], hn[better], Fn[better]
            lam = np.where(better, lam * 0.2, lam * 8.0)
            live &= ~((better & (gain < 1e-5)) | (lam > 1e9))
            if not live.any():
                break
        Hm = L2 + np.einsum("jki,jkl,jlm->jim", Jg, N2, Jg)
        pick = np.where(Fv[:J] <= Fv[J:], np.arange(J), np.arange(J) + J)
        p, g, Fv, Hm, h = p[pick], g[pick], Fv[pick], Hm[pick], h[pick]
        # report the sign relative to the principal square root at the solution, which is what line_of_sight() returns
        hp = np.sqrt(((p[:, 1] + p[:, 4]) + 1j * (p[:, 2] - p[:, 3])) * ((p[:, 1] - p[:, 4]) - 1j * (p[:, 2] + p[:, 3])))
        sign_out = sign[pick] * np.where((h * np.conj(hp)).real < 0, -1.0, 1.0)
        xfj = xf.copy(); dp = p - p0
        xfj[:, IP] = p[:, 0]
        xfj[:, self._iq] = xf[:, self._iq] - np.einsum("jpq,jp->jq", K, dp)
        chi2_rv = self.rv_c0 - 2.0 * np.einsum("jk,jk->j", b, g) + np.einsum("ji,jik,jk->j", g, Nr, g)
        out.update(chi2=chi2a + Fv + self.rv_c0, xf=xfj, xo=p[:, 1:].copy(), p=p, g=g, sign=sign_out, H=Hm, Lam=Lam, K=K, D=D,
                   chi2_rv=chi2_rv, chi2_ast=chi2a + np.einsum("ji,jik,jk->j", dp, Lam, dp))
        return out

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
        return float(r["chi2"][0]), x, np.linalg.pinv(r["H"][0])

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
        r = self._joint(period_yr, e, [tau % 1.0])
        p, xf = r["p"][0].copy(), r["xf"][0].copy()
        try:
            Lh = np.linalg.cholesky(r["H"][0]); dp = np.linalg.solve(Lh.T, rng.standard_normal(5))
            Lq = np.linalg.cholesky(self._Nqq_inv)
            p = p + dp
            xf[self._iq] = xf[self._iq] - r["K"][0].T @ dp + Lq @ rng.standard_normal(len(self._iq))
            xf[IP] = p[0]
        except np.linalg.LinAlgError:
            pass
        x = dict(zip(self.fixed_names, xf)); x.update(zip(ORBIT, p[1:]))
        pj = r["p"][0]; h0 = np.sqrt(((pj[1] + pj[4]) + 1j * (pj[2] - pj[3])) * ((pj[1] - pj[4]) - 1j * (pj[2] + pj[3])))
        g, _, h = self._los(p[None, :], np.array([r["sign"][0]]), np.array([h0]))    # the draw stays on the solution's branch
        hp = np.sqrt(((p[1] + p[4]) + 1j * (p[2] - p[3])) * ((p[1] - p[4]) - 1j * (p[2] + p[3])))
        x.update(gamma=self.gamma(r["D"][0], g[0]), rv_sign=float(r["sign"][0]) * (-1.0 if (h[0] * np.conj(hp)).real < 0 else 1.0))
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
        D, b, Nr = self._rv_terms(period_yr, e, [tau])
        g, _, _ = self._los(p[None, :], np.array([1.0])); g = g[0]
        num, den = float(b[0] @ g), float(g @ Nr[0] @ g)
        K = KAPPA * TWO_PI * float(np.hypot(g[0], g[1])) / (period_yr * np.sqrt(1.0 - e * e))
        if den <= 0:
            return dict(q=np.nan, q_err=np.nan, chi2_const=self.rv_c0, chi2_dark=np.nan, chi2_free=np.nan, K_pred=K, n=self.n_rv)
        q = num / den
        return dict(q=q, q_err=den ** -0.5, chi2_const=self.rv_c0, chi2_dark=self.rv_c0 - 2.0 * abs(num) + den,
                    chi2_free=self.rv_c0 - num * num / den, K_pred=K, n=self.n_rv)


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
