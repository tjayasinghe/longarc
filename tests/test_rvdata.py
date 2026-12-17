"""Offline tests of the radial-velocity module: curve summaries, the table schema, user files, fail-soft queries."""
import json

import numpy as np
import pandas as pd
import pytest

from longarc import rvdata
from longarc.workdir import Workdir

AXIS = np.arange(-250.0, 250.01, 1.0)


def test_parabola_recovers_velocity_and_sigma():
    s = rvdata.summarize_curve(AXIS, ((AXIS - 37.3) / 4.0) ** 2 + 812.0)
    assert s["rv"] == pytest.approx(37.3, abs=0.01)
    assert s["sig"] == pytest.approx(4.0, rel=0.01)
    assert s["v_mode"] == pytest.approx(37.0)
    assert s["n_modes"] == 1 and s["dchi2"] > 100


def test_flat_curve_gives_wide_sigma():
    rng = np.random.default_rng(1)
    s = rvdata.summarize_curve(AXIS, 900.0 + 0.05 * rng.standard_normal(AXIS.size))
    assert s["sig"] > 0.9 * 500.0 / np.sqrt(12.0)
    assert abs(s["rv"]) < 20.0
    assert s["dchi2"] < 0.5


def test_two_minima_give_sigma_spanning_both():
    c = np.minimum(((AXIS + 60.0) / 3.0) ** 2, ((AXIS - 40.0) / 3.0) ** 2 + 0.5)
    s = rvdata.summarize_curve(AXIS, c)
    assert s["n_modes"] == 2
    assert -60.0 < s["rv"] < 40.0
    assert s["sig"] > 40.0                              # about half the separation of the two minima


def test_mode_counting_ignores_noise_ripples():
    rng = np.random.default_rng(2)
    c = ((AXIS - 5.0) / 6.0) ** 2 + 0.1 * rng.standard_normal(AXIS.size)
    assert rvdata.summarize_curve(AXIS, c)["n_modes"] == 1


def test_template_choice():
    t = rvdata.choose_template(dict(rv_template_teff=4500.0, rv_template_logg=2.0, rv_template_fe_h=-0.25))
    assert t["library"] == "bosz2024-fgk-rvs" and t["labels"]["logg"] == 3.0 and "logg" in t["clipped"]
    t = rvdata.choose_template({}, dict(teff=3500.0, logg=4.8, mh=0.1))
    assert t["library"] == "bosz2024-cool-rvs" and t["origin"] == "gaia_source"
    t = rvdata.choose_template({}, dict(bp_rp=0.8))
    assert t["origin"] == "bp_rp" and 5500 < t["labels"]["teff"] < 6500 and t["labels"]["logg"] == 4.5
    t = rvdata.choose_template(dict(rv_template_teff=8000.0, rv_template_logg=4.0, rv_template_fe_h=0.0))
    assert t["library"] == "bosz2024-hot-rvs"


def test_zero_point_table():
    for inst, (zp, sig, ref) in rvdata.ZERO_POINTS.items():
        assert abs(zp) < 10.0 and 0.0 < sig <= 3.0 and len(ref) > 20, inst
        assert inst in rvdata.ERROR_FLOORS
    assert rvdata.ZERO_POINTS["apogee"][0] == 0.0
    assert rvdata.ZERO_POINTS["lamost_lrs"][0] == pytest.approx(4.6, abs=0.5)   # LAMOST LRS runs ~4.6 km/s low
    for s in rvdata.SURVEYS:
        assert s in rvdata.ZERO_POINTS and s in rvdata.QUERIES
    assert 0.5 < rvdata.GAIA_RVS_ERROR_SCALE < 3.0


def test_jyear():
    assert rvdata.jyear(2451545.0) == pytest.approx(2000.0)
    assert rvdata.jyear(2451545.0 + 365.25 * 17.5) == pytest.approx(2017.5)


def _stub_failures(monkeypatch):
    def boom(*a, **k):
        raise IOError("service down")
    monkeypatch.setattr(rvdata.archives, "http_get", boom)


def test_survey_queries_fail_soft(monkeypatch):
    _stub_failures(monkeypatch)
    d = rvdata.survey_rvs(10.0, 20.0, source_id=1)
    assert len(d) == 0 and list(d.columns[:len(rvdata.COLUMNS)]) == rvdata.COLUMNS
    assert set(d.attrs["errors"]) == set(rvdata.SURVEYS)
    assert all("service down" in v for v in d.attrs["errors"].values())


def test_fetch_rv_merges_user_file_and_keeps_schema(tmp_path, monkeypatch):
    _stub_failures(monkeypatch)
    wd = Workdir(tmp_path)
    pd.DataFrame(dict(bjd=[2461000.5, 2461400.5], rv=[12.0, 15.5], sig=[0.8, 1.1], inst=["user", "hires"])).to_csv(
        wd.path("star", "rv_user.csv"), index=False)
    pd.DataFrame(dict(t=[2026.5], rv=[3.0], sig=[2.0])).to_csv(tmp_path / "other.csv", index=False)
    info = rvdata.fetch_rv("star", dict(source_id=123, ra=10.0, dec=20.0), wd, which=("surveys",), gaia_row={})
    assert info["user_rows"] == 2 and set(info["survey_errors"]) == set(rvdata.SURVEYS)
    d = rvdata.load_rv("star", wd)
    assert list(d.columns[:len(rvdata.COLUMNS)]) == rvdata.COLUMNS
    assert len(d) == 2 and set(d.inst) == {"user", "hires"} and (d.flag == "").all()
    assert d.t.min() == pytest.approx(rvdata.jyear(2461000.5))
    assert (d.zp_sig > 0).all()
    # a second call is a no-op unless forced
    assert rvdata.fetch_rv("star", dict(source_id=123, ra=10.0, dec=20.0), wd)["time"] == info["time"]
    u = rvdata.read_user_rv(tmp_path / "other.csv")
    assert u.bjd.iloc[0] == pytest.approx(2451545.0 + 26.5 * 365.25) and u.inst.iloc[0] == "user"


def test_asu_parser():
    txt = "#comment\n\nMJD\tRV\te_RV\n d\tkm/s\tkm/s\n-----\t----\t----\n58000\t 12.5\t 1.2\n58010\t\t\n"
    d = rvdata._parse_asu(txt)
    assert list(d.columns) == ["MJD", "RV", "e_RV"] and len(d) == 2
    assert rvdata._num(d, "RV")[0] == 12.5 and np.isnan(rvdata._num(d, "RV")[1])


def test_rv_command_keeps_the_fit_of_a_target_fetched_before(tmp_path, monkeypatch):
    """Running 'longarc rv' again over a list must not throw away the scans of targets it has nothing new for."""
    from longarc.cli import main
    _stub_failures(monkeypatch)
    monkeypatch.setattr(rvdata, "_gaia_rows", lambda ids: {})
    wd = Workdir(tmp_path); targets = tmp_path / "targets.csv"
    pd.DataFrame(dict(name=["star"], source_id=[123], ra=[10.0], dec=[20.0])).to_csv(targets, index=False)
    args = ["rv", str(targets), "--workdir", str(tmp_path), "--which", "surveys"]
    wd.path("star", "result.json").write_text("{}")
    main(args)                                                                        # a first fetch: the fit is out of date
    assert wd.has("star", "rv.json") and not wd.has("star", "result.json")
    assert "fetched" not in json.loads(wd.path("star", "rv.json").read_text())
    wd.path("star", "result.json").write_text("{}")
    main(args)                                                                        # nothing fetched: the fit stays
    assert wd.has("star", "result.json")
    assert rvdata.fetch_rv("star", dict(source_id=123, ra=10.0, dec=20.0), wd)["fetched"] is False
    main(args + ["--force"])                                                          # fetched again: redo the fit
    assert not wd.has("star", "result.json")
