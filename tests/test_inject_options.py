"""``longarc inject`` on raw fields: every option it takes reaches the control star, and those that cannot apply are refused."""
import json

import pandas as pd
import pytest

from longarc import Config, Workdir, cli
from longarc.pipeline import pick_singles, setup_single
from synthetic import write_epochs, write_field

FAST = Config(n_period=12, n_tau=6, n_cloud=30, e_grid=(0.0, 0.4), n_profile_iter=16)


@pytest.fixture
def fields(tmp_path, monkeypatch):
    """Two downloaded fields whose control stars have their epoch astrometry: ``(inject, work folder, names of the control stars)``."""
    monkeypatch.setattr(cli, "Config", lambda: FAST)
    wd = Workdir(tmp_path / "work"); targets, controls = [], []
    for k, name in enumerate(("a", "b")):
        target, _ = write_field(wd, name, seed=k, ra0=150.0 + k); targets.append(target)
        star = pick_singles(name, target, wd, k=1).iloc[0]; controls.append("c%d" % star.source_id)
        write_epochs(wd, controls[-1], star, seed=10 + k)
    pd.DataFrame(targets).to_csv(tmp_path / "targets.csv", index=False)

    def inject(*options):
        cli.main(["inject", str(tmp_path / "targets.csv"), "--workdir", str(wd.root), "--out", str(tmp_path / "out.csv"),
                  "--masses", "5", "--periods", "10", *options])
        return pd.read_csv(tmp_path / "out.csv")

    return inject, wd, controls


def test_options_reach_the_control_star(fields):
    inject, wd, (star, _) = fields
    settings = lambda: json.loads(wd.path(star, "prep.json").read_text())["settings"]
    plain = inject("--fields", "1")
    assert list(plain.surveys) == ["ps1:12"] * 2 and plain.truth_in_range[1]
    assert settings()["frame_model"] == "linear" and settings()["season_floor"]
    full = inject("--fields", "1", "--extra", "tmass", "--images", "ps1", "--gp", "--no-season-floor")
    assert list(full.surveys) == ["ps1_img:12 tmass:1"] * 2
    assert settings()["frame_model"] == "gp" and not settings()["season_floor"]
    pd.testing.assert_frame_equal(inject("--fields", "1"), plain)                       # and nothing of it stays behind


def test_jobs_share_the_fields_and_leave_the_table_as_it_is(fields, capsys):
    inject, _, controls = fields
    one = inject(); two = inject("--jobs", "2")
    pd.testing.assert_frame_equal(one, two)
    assert list(one.field) == ["a", "a", "b", "b"] and capsys.readouterr().out.count("2/2 %s done" % controls[1]) == 2


def test_a_missing_optional_survey_is_named(fields, capsys):
    inject, wd, _ = fields
    wd.path("a", "tmass.csv").unlink()
    assert list(inject("--extra", "tmass").surveys) == ["ps1:12"] * 2 + ["ps1:12 tmass:1"] * 2
    assert "a: no tmass data" in capsys.readouterr().out


@pytest.mark.parametrize("option", [["--no-rv"], ["--irsa-connections", "3"]])
def test_options_that_cannot_apply_are_refused(fields, option):
    with pytest.raises(SystemExit):
        fields[0](*option)


def test_linked_files_are_read_from_the_work_folder(fields, monkeypatch):
    """A link holds the bare file name: one with the folder in it leads nowhere when the work folder is given as a relative path."""
    _, wd, (star, _) = fields; made = []
    monkeypatch.setattr("os.symlink", lambda src, dst: made.append((str(src), dst.name)))
    target = dict(source_id=1000, ra=150.0, dec=20.0, parallax=2.0)
    assert setup_single("a", target, wd, FAST, k=1)[0] == star
    assert made == [("a_gaia_cone.csv", star + "_gaia_cone.csv"), ("a_ps1_det.csv", star + "_ps1_det.csv")]
