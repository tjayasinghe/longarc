import pandas as pd
import pytest

from longarc.archive_plan import append_positions


def test_append_positions_creates_independent_astrometry_set():
    ground = pd.DataFrame({"id": ["a", "b"], "survey": ["ps1", "ztf"], "band": ["g", "r"],
                          "t": [2000., 2001.], "sig": [1., 1.], "x": [0., 0.], "y": [0., 0.]})
    p = pd.DataFrame({"id": ["a"], "t": [2002.], "sig": [2.], "x": [3.], "y": [-4.]})
    out = append_positions(ground, p, 120., 30.)
    assert len(out) == 3 and len(ground) == 2
    row = out.iloc[-1]
    assert row.x == 3 and row.y == -4 and row.sig == 2
    assert row.band == "other" and row.off == row.zx == row.zy == 0
    assert row.survey not in set(ground.survey)
    assert row.pa != 0
    with pytest.raises(ValueError, match="duplicate"):
        append_positions(out, p, 120., 30.)


@pytest.mark.parametrize("ids", [[" "], ["a", "a"], [None]])
def test_append_positions_rejects_invalid_ids(ids):
    ground = pd.DataFrame({"id": ["a"], "survey": ["ps1"], "band": ["g"]})
    p = pd.DataFrame({"id": ids, "t": [2000.] * len(ids), "sig": [1.] * len(ids),
                      "x": [0.] * len(ids), "y": [0.] * len(ids)})
    with pytest.raises(ValueError):
        append_positions(ground, p, 1., 2.)


def test_append_positions_rejects_nonpositive_errors():
    ground = pd.DataFrame({"id": ["a"], "survey": ["ps1"], "band": ["g"]})
    p = pd.DataFrame({"id": ["a"], "t": [2000.], "sig": [0.], "x": [0.], "y": [0.]})
    with pytest.raises(ValueError):
        append_positions(ground, p, 1., 2.)


def test_archive_replays_saved_scan_and_refits_only_measured_rows(tmp_path, monkeypatch, capsys):
    import json
    from longarc import Config, Workdir, scan_with_clipping
    from longarc.cli import main
    from longarc.pipeline import _summary, load_data
    from longarc import periodscan
    from synthetic import make_star

    wd = Workdir(tmp_path)
    target = dict(ra=150., dec=20., source_id=11, name="t")
    targets = tmp_path / "targets.csv"
    pd.DataFrame([target]).to_csv(targets, index=False)
    gaia, ground = make_star(n_ps1=12, n_ztf=40)
    gaia.assign(ra0=150., dec0=20.).to_csv(wd.path("t", "gaia_transits.csv"), index=False)
    ground.loc[1, "x"] += 400.
    for survey, subset in ground.groupby("survey"):
        subset.to_csv(wd.path("t", f"ground_{survey}.csv"), index=False)
    cfg = Config(n_period=12, n_tau=6, n_cloud=30, e_grid=(0., .4), n_profile_iter=16)
    g, q = load_data("t", target, wd, cfg)
    fit, dropped, kept = scan_with_clipping(g, q, cfg)
    assert dropped
    saved = json.dumps(dict(source_id=11, config=cfg.as_dict(), prep={}, surveys=["ps1", "ztf"], joint=_summary(fit, kept, dropped)))
    wd.path("t", "result.json").write_text(saved)
    fit.allowed.to_csv(wd.path("t", "allowed.csv"), index=False)
    epochs = tmp_path / "epochs.csv"
    epochs.write_text("name,id,t,sig\nt,001,2000,50\nt,002,2006,2\n")
    obs, out, summary = (tmp_path / f"{k}.csv" for k in ("obs", "ranked", "summary"))
    args = ["archive", str(targets), "--workdir", str(tmp_path), "--epochs", str(epochs),
            "--out", str(out), "--measurements", str(obs), "--refit-out", str(summary)]
    obs.write_text("name,id,x,y\nt,003,100,20\n")
    with pytest.raises(SystemExit):
        main(args)
    assert "longarc archive: t: unknown measurement IDs ['003']" in capsys.readouterr().err
    obs.write_text("name,id,x,y\nt,001,-87,53\n")
    def rescan(g, q, _):
        assert len(q) == len(ground) + 1
        assert q.iloc[-1].key == "001"
        return scan_with_clipping(g, q, cfg)
    monkeypatch.setattr(periodscan, "scan_with_clipping", rescan)
    main(args)
    assert pd.read_csv(out, dtype={"id": str}).id.tolist() == ["002"]
    assert pd.read_csv(summary).used.tolist() == [1]
    assert wd.path("t", "result.json").read_text() == saved
    stale = fit.allowed.assign(chi2=fit.allowed.chi2 + 1)
    stale.to_csv(wd.path("t", "allowed.csv"), index=False)
    with pytest.raises(SystemExit):
        main(args)
    assert "longarc archive: t: cached data, weights or allowed solutions differ" in capsys.readouterr().err


def test_replay_scores_both_mass_families_and_preserves_unplayed(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from longarc import Config, periodscan, OrbitModel
    from longarc.archive_plan import _replay
    from synthetic import make_star

    g, q = make_star(n_ztf=20)
    model = OrbitModel(g, q)
    options = pd.DataFrame(dict(id=["a", "b", "c"], t=[2001., 2002., 2003.], sig=4., cost=1.))
    allowed = pd.DataFrame(dict(P_d=[3000., 5400.], tau=[.4, .1], e=[.3, .2], fm=[2., .3]))
    calls = []
    def scan(g, table, cfg):
        calls.append(table.key.iloc[-1])
        heavy = len(calls) <= 2
        drops = ["archive_position:a"] if calls[-1] == "a" else []
        return SimpleNamespace(fm_hi=2. if heavy else .1), drops, table
    monkeypatch.setattr(periodscan, "scan_with_clipping", scan)
    monkeypatch.setattr(periodscan, "classify", lambda s, cfg: "candidate" if s.fm_hi > 1 else "ordinary")
    result = _replay(options, model, allowed, g, q, 150., 20., Config(), 1, 2)
    assert calls == ["a", "b", "a", "b"]
    assert list(result.id) == ["b", "a", "c"]
    assert result.replay_score.iloc[0] == 1 and np.isnan(result.replay_score.iloc[-1])


def test_archive_ranks_epochs_for_a_target_scanned_on_gaia_alone(tmp_path):
    """Fewer than five tied epochs: the saved scan used Gaia only, and the archive command must load it that way."""
    import json
    from longarc import Config, OrbitModel, Workdir, scan
    from longarc.cli import main
    from longarc.pipeline import _summary, load_data
    from synthetic import make_star

    wd = Workdir(tmp_path)
    target = dict(ra=150., dec=20., source_id=11, name="t")
    targets = tmp_path / "targets.csv"
    pd.DataFrame([target]).to_csv(targets, index=False)
    gaia, ground = make_star(n_ps1=3, n_ztf=0)
    gaia.assign(ra0=150., dec0=20.).to_csv(wd.path("t", "gaia_transits.csv"), index=False)
    ground.to_csv(wd.path("t", "ground_ps1.csv"), index=False)                         # tied, but too few to be used
    cfg = Config(n_period=12, n_tau=6, n_cloud=30, e_grid=(0., .4), n_profile_iter=16)
    g, none = load_data("t", target, wd, cfg, use=("gaia",))                           # as run_target scans such a target
    assert none is None
    fit = scan(OrbitModel(g, None), cfg)
    saved = dict(source_id=11, config=cfg.as_dict(), prep=dict(epochs=dict(ps1=3)), surveys=["ps1", "sdss", "ztf"], joint=_summary(fit))
    wd.path("t", "result.json").write_text(json.dumps(saved))
    fit.allowed.to_csv(wd.path("t", "allowed.csv"), index=False)
    epochs, out = tmp_path / "epochs.csv", tmp_path / "ranked.csv"
    epochs.write_text("id,t,sig\nold,2000,5\nnew,2028,2\n")
    main(["archive", str(targets), "--workdir", str(tmp_path), "--epochs", str(epochs), "--out", str(out)])
    ranked = pd.read_csv(out)
    assert set(ranked.id) == {"old", "new"} and (ranked.score > 0).all()
