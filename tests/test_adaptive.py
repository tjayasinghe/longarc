import numpy as np
import pandas as pd

from longarc.adaptive import rank_epochs
from longarc.orbit import OrbitModel


def _model():
    t = np.linspace(2012, 2022, 18)
    ground = pd.DataFrame(dict(t=t, x=np.sin(t), y=np.cos(t), sig=np.full(len(t), .4),
                              pa=np.zeros(len(t)), pd=np.zeros(len(t)), survey="s", band="r",
                              zx=np.zeros(len(t)), zy=np.zeros(len(t))))
    return OrbitModel(ground=ground)


def _allowed():
    return pd.DataFrame([
        dict(id="h", fm=2., P_d=365.25*8, e=.2, tau=.1, A=2., B=0., F=0., G=1.),
        dict(id="l", fm=.2, P_d=365.25*13, e=.35, tau=.3, A=.1, B=0., F=0., G=.05),
    ])


def test_rank_epochs_keeps_columns_and_cost_penalizes():
    epochs = pd.DataFrame(dict(id=["late", "early"], t=[2030., 2024.], sig=[.2, .2], cost=[1., 20.]))
    ranked = rank_epochs(_model(), _allowed(), epochs, 120., 30.)
    assert set(ranked.id) == {"late", "early"}
    assert set(("score", "n_heavy", "n_light", "method")).issubset(ranked)
    assert (ranked.n_heavy == 1).all() and (ranked.n_light == 1).all()
    assert ranked.method.eq("conditional_pairwise").all()
    raw = rank_epochs(_model(), _allowed(), epochs.assign(cost=1.), 120., 30.).set_index("id").score
    penalized = ranked.set_index("id").score
    assert (raw > 0).all()
    assert np.isclose(penalized["early"], raw["early"] / 20.)


def test_single_family_fallback_is_informative_and_explicit():
    allowed = pd.concat([_allowed().query("fm > 1").copy()] * 2, ignore_index=True)
    allowed.loc[1, "A"] *= 1.4
    r = rank_epochs(_model(), allowed, pd.DataFrame(dict(t=[2024., 2030.], sig=[.2, .2])), 120., 30.)
    assert r.method.eq("single_family_dispersion").all()
    assert (r.score > 0).all()


def test_mean_catalogue_has_no_parallax_phase(monkeypatch):
    from longarc import adaptive

    epochs = pd.DataFrame(dict(t=[2014., 2014.], sig=[1., 1.], no_parallax=[1, np.nan]))
    original = adaptive._predict

    def verify(model, row, t, px, py):
        assert px[0] == py[0] == 0
        assert np.hypot(px[1], py[1]) > 0
        return original(model, row, t, px, py)

    monkeypatch.setattr(adaptive, "_predict", verify)
    rank_epochs(_model(), _allowed(), epochs, 120., 30.)


def test_prediction_matches_direct_linear_refit():
    from synthetic import make_star
    from longarc.frames import par_factors
    from longarc.adaptive import _predict
    from longarc.archive_plan import append_positions

    gaia, ground = make_star(n_ps1=12, n_ztf=20)
    ground["off"] = 3.5
    model = OrbitModel(gaia, ground)
    row = _allowed().iloc[0]
    t = np.array([1998., 2004.5])
    pos, cov = _predict(model, row, t, *par_factors(150., 20., t))
    theta = row.P_d / 365.25, row.e, row.tau
    for k, year in enumerate(t):
        delta = np.array([4., -2.])
        x, y = pos[k] + delta
        extra = pd.DataFrame([dict(id="extra", t=year, sig=2., x=x, y=y)])
        augmented = OrbitModel(gaia, append_positions(ground, extra, 150., 20.))
        change = augmented.chi2(*theta) - model.chi2(*theta)
        np.testing.assert_allclose(change, delta @ np.linalg.solve(cov[k] + 4*np.eye(2), delta),
                                   rtol=1e-6, atol=1e-7)
