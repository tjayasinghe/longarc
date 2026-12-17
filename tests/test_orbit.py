import numpy as np
import pytest

from longarc.orbit import OrbitModel, campbell, kepler_E, mass_function, orbit_offsets, thiele_innes
from synthetic import make_star


@pytest.mark.parametrize("e", [0.0, 0.3, 0.79, 0.8, 0.94])
def test_kepler_solves_the_equation(e):
    M = np.linspace(-7, 7, 501)
    E = kepler_E(M, e)
    assert np.max(np.abs(np.mod(E - e * np.sin(E) - M + np.pi, 2 * np.pi) - np.pi)) < 1e-9


def test_campbell_inverts_thiele_innes():
    rng = np.random.default_rng(1)
    for _ in range(50):
        a0, cosi = rng.uniform(1, 100), rng.uniform(-1, 1)
        A, B, F, G = thiele_innes(a0, rng.uniform(0, 6.28), rng.uniform(0, 6.28), cosi)
        a, incl = campbell(A, B, F, G)
        assert a == pytest.approx(a0, rel=1e-9)
        assert incl == pytest.approx(np.degrees(np.arccos(cosi)), abs=1e-5)


def test_mass_function_units():
    # 1 au orbit of the photocentre seen at 10 pc in one year: (100 mas / 100 mas)^3 / 1^2 = 1 Msun
    assert mass_function(100.0, 100.0, 1.0) == pytest.approx(1.0)
    assert np.isnan(mass_function(10.0, -1.0, 1.0))


def brute_force(mod, gaia, ground, P, e, tau):
    """Reference solution: build the full design matrix and call a generic least-squares solver."""
    cols = [mod.Fw]
    da, dd = [], []
    for k in range(4):
        el = [0.0, 0.0, 0.0, 0.0]; el[k] = 1.0
        a, d = orbit_offsets(mod.t, P, e, tau, *el)
        cols.append(((mod.ca * a + mod.cd * d) / mod.sig)[:, None])
    M = np.hstack(cols)
    x, *_ = np.linalg.lstsq(M, mod.yw, rcond=None)
    return float(np.sum((mod.yw - M @ x) ** 2)), x


@pytest.mark.parametrize("P,e,tau", [(4.0, 0.2, 0.3), (15.0, 0.6, 0.9), (50.0, 0.9, 0.1)])
def test_schur_solve_matches_brute_force(P, e, tau):
    gaia, ground = make_star(seed=3)
    mod = OrbitModel(gaia, ground)
    chi2, x = mod.fit(P, e, tau)
    ref, xr = brute_force(mod, gaia, ground, P, e, tau)
    assert chi2 == pytest.approx(ref, rel=1e-8, abs=1e-6)
    nf = len(mod.fixed_names)
    assert x["parallax"] == pytest.approx(xr[4], rel=1e-6, abs=1e-8)
    for k, name in enumerate("ABFG"):
        assert x[name] == pytest.approx(xr[nf + k], rel=1e-5, abs=1e-6)
    assert np.sum(mod.residuals(P, e, tau) ** 2) == pytest.approx(chi2, rel=1e-8)
    assert sum(v[0] for v in mod.chi2_by_set(P, e, tau).values()) == pytest.approx(chi2, rel=1e-8)


def test_solve_is_the_same_for_one_phase_or_many():
    gaia, ground = make_star(seed=4)
    mod = OrbitModel(gaia, ground)
    taus = np.linspace(0, 1, 7, endpoint=False)
    many = mod.solve(12.0, 0.4, taus)[0]
    assert np.allclose(many, [mod.chi2(12.0, 0.4, t) for t in taus], rtol=1e-10)
    assert np.isfinite(mod.lnL(12.0, 0.4, 0.2))


def test_gaia_only_and_ground_only_models_build():
    gaia, ground = make_star(seed=5)
    assert OrbitModel(gaia, None).n == len(gaia)
    assert OrbitModel(None, ground).n == 2 * len(ground)
    with pytest.raises(ValueError):
        OrbitModel(None, None)


def test_survey_offsets_with_priors_match_brute_force():
    """A free offset per survey with a Gaussian prior: the solve equals a least-squares fit with the prior as extra rows."""
    gaia, ground = make_star(seed=4, n_ps1=30, n_ztf=60)
    ground = ground.assign(off=np.where(ground.survey == "ps1", 3.5, 5.0))
    ground.loc[ground.survey == "ps1", "x"] += 9.0       # Pan-STARRS1 sits 9 mas east of the Gaia frame for this star
    mod = OrbitModel(gaia, ground); P, e, tau = 9.0, 0.3, 0.4
    names = mod.fixed_names
    assert [n for n in names if n.startswith("off_")] == ["off_x_ps1", "off_y_ps1", "off_x_ztf", "off_y_ztf"]
    chi2, xf, xo, _, _ = mod.solve(P, e, np.array([tau]))
    M = np.hstack([mod.Fw, mod._cols(P, e, np.array([tau]))[0]])
    R = np.zeros((4, M.shape[1])); y = np.concatenate([mod.yw, np.zeros(4)])
    for k, (n, w) in enumerate(zip(["off_x_ps1", "off_y_ps1", "off_x_ztf", "off_y_ztf"], [3.5, 3.5, 5.0, 5.0])):
        R[k, names.index(n)] = 1.0 / w
    A = np.vstack([M, R]); x = np.linalg.lstsq(A, y, rcond=None)[0]
    assert np.isclose(chi2[0], np.sum((y - A @ x) ** 2), rtol=1e-9)
    assert np.allclose(xf[0], x[:len(names)], atol=1e-6) and np.allclose(xo[0], x[len(names):], atol=1e-6)
    assert 5.0 < xf[0][names.index("off_x_ps1")] < 10.0   # found, and shrunk towards zero by the prior
    # without the offset the same 9 mas go into the orbit and the fit is worse by far more than the prior costs
    plain = OrbitModel(gaia, ground.drop(columns="off"))
    assert plain.solve(P, e, np.array([tau]))[0][0] > chi2[0] + 20.0
    assert not [n for n in plain.fixed_names if n.startswith("off_")]
    # the single-star chi-squared carries the same penalty
    A0 = np.vstack([mod.Fw, R[:, :len(names)]]); x0 = np.linalg.lstsq(A0, y, rcond=None)[0]
    assert np.isclose(mod.null_chi2, np.sum((y - A0 @ x0) ** 2), rtol=1e-9)
