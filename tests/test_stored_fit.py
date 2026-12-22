"""A result states the settings and version that made it, the commands that start from it use them, and a failed fit is made again."""
import inspect
import json
import re
from argparse import Namespace
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from longarc import Config, OrbitModel, Workdir, __version__, cli, frames, pipeline
from longarc.pipeline import finished_result, load_fitted, prepare, run_target, stored_config
from synthetic import make_rv, write_field

FAST = Config(n_period=12, n_tau=6, n_cloud=30, e_grid=(0.0, 0.4), n_profile_iter=16)


@pytest.fixture
def star(tmp_path, monkeypatch):
    """A downloaded field, and ``longarc`` with a coarse scan: ``(longarc, work folder, target)``."""
    monkeypatch.setattr(cli, "Config", lambda: FAST)
    wd = Workdir(tmp_path / "work"); target, _ = write_field(wd, "t")
    pd.DataFrame([target]).to_csv(tmp_path / "targets.csv", index=False)

    def longarc(command, *options, name=()):
        cli.main([command, *name, str(tmp_path / "targets.csv"), "--workdir", str(wd.root), *options])

    return longarc, wd, target


def test_settings_read_back_from_json():
    cfg = replace(FAST, extra_surveys=("ptf",), offset_default=(("ps1", 3.5), ("ptf", 2.0)), set_inflate_p=None, use_rv=False)
    stored = json.loads(json.dumps(cfg.as_dict()))
    assert Config.from_dict(stored) == cfg and hash(Config.from_dict(stored)) == hash(cfg)
    assert Config.from_dict(dict(stored, a_setting_of_a_later_version=1)) == cfg
    assert Config.from_dict({}) == Config()
    odd = replace(FAST, e_grid=np.array([0.0, 0.4]), n_period=np.int64(12))              # from Python: must not fail when the fit is saved
    assert Config.from_dict(json.loads(json.dumps(odd.as_dict()))) == FAST


def test_a_failed_star_is_run_again(star, capsys):
    longarc, wd, target = star
    epochs = wd.path("t", "epoch.csv").read_bytes(); wd.path("t", "epoch.csv").unlink()
    longarc("run", "--no-download")
    out = capsys.readouterr().out
    assert "1 to do" in out and "t failed" in out and "1 of 1 failed" in out
    assert json.loads(wd.path("t", "result.json").read_text())["failed"] and finished_result(wd, "t") is None
    wd.path("t", "epoch.csv").write_bytes(epochs)                                        # what was missing has arrived
    longarc("run", "--no-download")
    out = capsys.readouterr().out
    assert "1 targets, 1 to do (1 failed last time)" in out and "1 of 1 failed" not in out
    assert finished_result(wd, "t")["class_final"] == "no orbit"
    longarc("run", "--no-download")                                                      # and a finished star is left alone
    assert "1 targets, 0 to do\n" in capsys.readouterr().out


@pytest.mark.parametrize("content", ['{"name": "t", "errors": ["FileNotFoundError epoch.csv"], "seconds": 0.1}', '{"name": "t", "joi'])
def test_failures_of_earlier_versions_and_files_cut_short_are_run_again(star, content):
    longarc, wd, target = star
    wd.path("t", "result.json").write_text(content)
    assert run_target("t", target, wd, FAST)["joint"]


def test_a_failure_in_the_velocity_fit_is_not_a_finished_star(star, monkeypatch):
    longarc, wd, target = star
    v = make_rv(np.linspace(2015.0, 2019.5, 12), 9.0, 0.3, 0.4, 0.0, 0.0, 0.0, 0.5, 2.0, sig=2.0)
    v.rename(columns=dict(v="rv")).to_csv(wd.path("t", "rv.csv"), index=False)
    with monkeypatch.context() as m:
        m.setattr(pipeline, "scan_rv", lambda *a, **k: 1 / 0)
        r = run_target("t", target, wd, FAST)
    assert r["joint"] and "rv" not in r and "ZeroDivisionError" in r["errors"][-1]        # the positions were fitted, the velocities not
    assert list(pipeline.summarize({"t": target}, wd).status) == ["failed"]
    assert run_target("t", target, wd, FAST)["rv"]
    assert list(pipeline.summarize({"t": target}, wd).status) == ["ok"]


def test_a_result_states_its_version_and_settings(star):
    longarc, wd, target = star
    longarc("run", "--no-download", "--extra", "tmass", "--images", "ps1", "--no-rv", "--no-season-floor")
    r = json.loads(wd.path("t", "result.json").read_text())
    asked = replace(FAST, extra_surveys=("tmass",), image_surveys=("ps1",), use_rv=False, season_floor=False)
    assert r["version"] == __version__ and stored_config(r) == asked
    # a result from before settings were stored: what it shows of them, what version 0.2.0 did, and the rest from the caller
    for k in ("version", "config"):
        del r[k]
    assert stored_config(r, FAST) == replace(FAST, surveys=("ps1", "sdss", "ztf", "tmass"), image_surveys=("ps1",), use_rv=False, gaia_error_inflation=1.14,
                                             parallax_bias=None, exposure_inflate_p=None, gaia_clip_max=0, night_clip_max=0, p_min_d=1000.0, e_max=0.949, rv_jitter_p=None,
                                             orbit_scatter_max=None, scan_angle_min=None)
    r["joint"]["positions"]["ps1"] = "catalogue"                                         # image positions prepared, but not fitted
    assert stored_config(r, FAST).image_surveys == ()


@pytest.fixture
def fitted(star):
    """A star fitted with an optional survey, image positions and no seasonal floor, and a check on the data given to a model.

    The commands below are given none of these options.  The stored chi-squared comes back only from the same data
    with the same errors.
    """
    longarc, wd, target = star
    longarc("run", "--no-download", "--extra", "tmass", "--images", "ps1", "--no-season-floor")
    r = json.loads(wd.path("t", "result.json").read_text()); best = r["joint"]["best"]
    assert set(r["joint"]["ground"]) == {"ps1", "tmass"} and r["joint"]["positions"]["ps1"] == "images"

    def check(gaia, ground):
        m = OrbitModel(gaia, ground)
        assert m.n == r["joint"]["n_values"] and m.chi2(best["P_d"] / 365.25, best["e"], best["tau"]) == pytest.approx(best["chi2"], abs=1e-6)

    return longarc, r, check


def test_vet_repeats_the_stored_fit_without_each_of_its_surveys(fitted, tmp_path):
    longarc, r, _ = fitted
    longarc("vet", "--classes", r["class_scan"], "--out", str(tmp_path / "vet.csv"))
    vet = pd.read_csv(tmp_path / "vet.csv").iloc[0]
    assert {"no_ps1_class", "no_tmass_class", "catalogue_class"} <= set(vet.index) and vet.image_surveys == "ps1"


def test_mcmc_samples_the_stored_fit(fitted, monkeypatch, capsys):
    longarc, r, check = fitted; seen = []

    def sampler(gaia, ground, cfg, **kw):
        check(gaia, ground); seen.append(cfg)
        return pd.DataFrame({k: [1.0] for k in ("P_d", "e", "a0", "incl", "parallax", "fm", "K")})

    monkeypatch.setattr("longarc.mcmc.run_mcmc", sampler)
    longarc("mcmc", name=["t"])
    assert seen == [stored_config(r)] and "60 Gaia transits, positions from ps1 (12), tmass (1), 0 velocities" in capsys.readouterr().out


@pytest.mark.parametrize("command, file", [("plot", "orbit_t.png"), ("skyplot", "sky_t.png")])
def test_plot_shows_the_stored_fit(fitted, tmp_path, monkeypatch, command, file):
    pytest.importorskip("matplotlib")
    from longarc import plots
    longarc, r, check = fitted; seen = []; real = plots.JointModel

    def model(gaia, ground, rv):
        check(gaia, ground); seen.append(len(ground))
        return real(gaia, ground, rv)

    monkeypatch.setattr(plots, "JointModel", model)
    longarc(command, "--out", str(tmp_path))
    assert seen == [13] and (tmp_path / file).stat().st_size > 10000


def test_archive_ranks_epochs_for_a_fit_with_other_weights(star, tmp_path):
    """The command refuses data that differ from the saved scan, so it must load them with the settings of that scan."""
    longarc, wd, target = star
    run_target("t", target, wd, replace(FAST, gaia_error_inflation=1.5))
    (tmp_path / "epochs.csv").write_text("id,t,sig\nold,2000,5\nnew,2028,2\n")
    longarc("archive", "--epochs", str(tmp_path / "epochs.csv"), "--out", str(tmp_path / "ranked.csv"))
    assert set(pd.read_csv(tmp_path / "ranked.csv").id) == {"old", "new"}


def test_the_seasonal_floor_can_be_left_out_of_a_stored_fit(star):
    longarc, wd, target = star
    r = run_target("t", target, wd, FAST)
    _, with_floor = load_fitted("t", target, wd, r); _, without = load_fitted("t", target, wd, r, replace(FAST, season_floor=False))
    assert r["prep"]["floor"]["ps1"] == 2.7 and (with_floor.sig > without.sig + 0.5).all()


def test_a_star_fitted_on_gaia_alone_is_loaded_that_way(star):
    """Fewer than five survey epochs are not used in the fit, so nothing that starts from it may use them."""
    longarc, wd, target = star
    det = pd.read_csv(wd.path("t", "ps1_det.csv")); det[det.imageID < 3].to_csv(wd.path("t", "ps1_det.csv"), index=False)
    r = run_target("t", target, wd, FAST)
    assert r["prep"]["epochs"]["ps1"] == 3 and not r["joint"]["ground"]
    assert load_fitted("t", target, wd, r)[1] is None


def test_options_given_replace_the_stored_settings():
    stored = replace(FAST, extra_surveys=("ptf",), image_surveys=("ps1", "ztf"), frame_model="gp")
    given = lambda **kw: cli._config(Namespace(**{**dict(images=None, no_rv=False, no_season_floor=False), **kw}), stored)
    assert given() == stored
    assert given(images=["ztf"]) == replace(stored, image_surveys=("ztf",)) and given(images=[]).image_surveys == ()
    assert given(no_rv=True, no_season_floor=True) == replace(stored, use_rv=False, season_floor=False)
    assert cli._config(Namespace(extra=[], gp=False, irsa_connections=None, images=None)) == Config()


def test_other_settings_make_the_preparation_again(star):
    longarc, wd, target = star
    made = lambda cfg, **kw: prepare("t", target, wd, cfg, **kw)
    plain = made(FAST); wd.path("t", "ground_ps1.csv").unlink()
    assert made(replace(FAST, n_period=20, use_rv=False)) == plain                        # not settings of the frame tie: nothing is redone
    assert not wd.has("t", "ground_ps1.csv")
    more = made(replace(FAST, extra_surveys=("tmass",), frame_model="gp"))
    assert more["epochs"] == dict(plain["epochs"], tmass=1) and more["settings"]["frame_model"] == "gp" and wd.has("t", "ground_ps1.csv")
    assert made(FAST, reuse=True) == more and made(FAST)["epochs"] == plain["epochs"]
    # a file that does not state its settings: taken for the default tie, with the surveys it lists
    old = {k: v for k, v in plain.items() if k != "settings"}

    def left_alone(cfg):
        wd.path("t", "prep.json").write_text(json.dumps(old))
        return made(cfg) == old

    assert left_alone(FAST)
    for asked in (dict(frame_model="gp"), dict(season_floor=False), dict(extra_surveys=("tmass",)), dict(image_surveys=("ps1",))):
        assert not left_alone(replace(FAST, **asked)), asked


def test_no_setting_of_the_frame_tie_is_overlooked():
    """Whatever ``frames`` and ``prepare`` read from the settings must be compared before a stored preparation is used."""
    read = set(re.findall(r"cfg\.([a-z_0-9]+)", inspect.getsource(frames) + inspect.getsource(prepare)))
    assert len(read) > 25 and read <= set(pipeline.frame_settings(Config()))
