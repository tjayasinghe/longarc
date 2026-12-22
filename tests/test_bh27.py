"""The offline example of examples/README.md: Gaia BH27 from the prepared data in examples/bh27, by the documented commands."""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from longarc.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TARGETS = str(EXAMPLES / "bh27_targets.csv")


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """A copy of the example's folder, fitted with positions measured on the images."""
    wd = tmp_path_factory.mktemp("bh27") / "work"; shutil.copytree(EXAMPLES / "bh27", wd)
    main(["run", TARGETS, "--no-download", "--workdir", str(wd), "--images", "ps1", "sdss", "ztf"])
    return wd


def test_the_orbit_of_bh27(work):
    r = json.loads((work / "bh27_result.json").read_text()); j = r["joint"]; b, q = j["best"], j["posterior"]
    assert r["errors"] == [] and r["class_gaia"] == r["class_scan"] == r["class_final"] == "candidate"
    # The first version of arXiv:2612.05617 has 5945 +/- 28 d and 7.03 +/- 0.24 Msun, from its own positions
    assert b["P_d"] == pytest.approx(6017, abs=5) and b["fm"] == pytest.approx(6.65, abs=0.03) and b["e"] == pytest.approx(0.135, abs=0.003)
    assert j["P_lo"] == pytest.approx(5879, abs=15) and j["P_hi"] == pytest.approx(6158, abs=15) and not j["open"]
    assert j["fm_lo"] == pytest.approx(5.82, abs=0.1) and j["fm_hi"] == pytest.approx(7.60, abs=0.1)
    assert j["P_lo"] < q["P_d"][1] < 5985 and 6045 < q["P_d"][3] < j["P_hi"] and j["dropped"] == 5 and j["dropped_gaia"] == 0
    assert r["parallax_bias"] == dict(mas=pytest.approx(-0.0529, abs=1e-4), source="archive")
    g = r["gaia"]; assert g["open"] and g["P_lo"] == pytest.approx(3642, abs=60) and g["fm_lo"] == pytest.approx(1.4, abs=0.1)      # Gaia alone: 9.97 years or more


def test_the_table_and_the_checks_of_bh27(work, capsys):
    main(["summarize", TARGETS, "--workdir", str(work), "--out", str(work / "table.csv")])
    t = pd.read_csv(work / "table.csv").iloc[0]; assert t["name"] == "bh27" and t.class_final == "candidate" and t.positions == "images: ps1 sdss ztf"
    main(["vet", TARGETS, "--workdir", str(work), "--out", str(work / "vet.csv")])
    v = pd.read_csv(work / "vet.csv").iloc[0]; assert v.catalogue_class == "candidate" and v.catalogue_P_best_d == pytest.approx(5697, abs=10)
    assert v["flags"] == ("star of similar brightness within 6 arcsec; ps1 errors raised 1.2 times: the best orbit does not explain their scatter")


def test_the_sky_picture_of_bh27(work, capsys):
    pytest.importorskip("matplotlib"); main(["skyplot", TARGETS, "--workdir", str(work), "--out", str(work), "--title", "--dpi", "80"])
    assert capsys.readouterr().out.strip() == str(work / "sky_bh27.png") and (work / "sky_bh27.png").stat().st_size > 50000      # and no mean is left out
