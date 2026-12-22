"""The command line: wrong input ends in one line that explains it, options exist where they are used, and downloads ask again for what is missing."""
import json
import re
import urllib.error
import urllib.parse
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from longarc import Config, Workdir, __version__, archives, cli
from longarc.workdir import load_targets
from synthetic import write_field

BH27 = 4557629495620225792
NAMES = "name,source_id,ra,dec\nbh27,%d,264.3,24.3\nstar_a,11,10,20\nstar_b,12,11,21\nother,13,12,22\nlast,14,13,23\n" % BH27


@pytest.fixture
def longarc(tmp_path, monkeypatch, capsys):
    """``longarc`` in a new folder with the target list ``list.csv``: ``(exit code, output, errors)``.  No server can be reached."""
    def offline(*args, **options):
        raise AssertionError("a test must not ask a server")

    monkeypatch.chdir(tmp_path); monkeypatch.setattr("urllib.request.urlopen", offline)
    (tmp_path / "list.csv").write_text(NAMES)

    def call(*args):
        code = 0
        try:
            cli.main(list(args))
        except SystemExit as ex:
            code = ex.code or 0
        return (code, *capsys.readouterr())

    return call


def refused(answer, *words):
    """Whether a command ended with exit code 2 and one line that holds all the ``words``."""
    code, out, err = answer
    assert code == 2 and not out and err.count("\n") == 1 and err.startswith("longarc "), answer
    assert all(w in err for w in words), err
    return True


def test_version(longarc):
    assert longarc("--version") == (0, "longarc %s\n" % __version__, "")


# -- wrong input --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("command", ["run", "download", "topup", "rv", "images", "forecast", "plot", "skyplot", "summarize", "inject", "vet", "mcmc x",
                                     "archive --epochs list.csv"])
def test_every_command_names_a_missing_list(longarc, tmp_path, command):
    answer = longarc(*command.split(), "nothere.csv")
    assert refused(answer, "longarc %s: there is no target list" % command.split()[0], "nothere.csv", "source_id, ra and dec")
    assert [f.name for f in tmp_path.iterdir()] == ["list.csv"]                          # and no work folder is left behind


@pytest.mark.parametrize("name, text, why", [
    ("no_id.csv", "star,ra,dec\nbh27,264.3,24.3\n", "has no column source_id; its columns are star, ra, dec"),
    ("no_position.csv", "source_id,g\n1,15\n", "has no column ra and no column dec; its columns are source_id, g"),
    ("semicolons.csv", "source_id;ra;dec\n1;2;3\n", "its columns are source_id;ra;dec"),
    ("rounded.csv", "source_id,ra,dec\n4.55763E+18,264.3,24.3\n", "4.55763E+18, not a whole number (a spreadsheet rounds"),
    ("blank_id.csv", "source_id,ra,dec\n1,2,3\n,264.3,24.3\n", "the source_id of target 2 is missing"),
    ("too_long.csv", "source_id,ra,dec\n45576294956202257920,264.3,24.3\n", "not a whole number"),
    ("blank_ra.csv", "source_id,ra,dec\n1,,24.3\n", "s1 has no ra"),
    ("hours.csv", "source_id,ra,dec\n1,17:37:08,+24:20:24\n", "ra 17:37:08 and dec +24:20:24; a whole number and two numbers in degrees"),
    ("swapped.csv", "source_id,ra,dec\n1,24.3,264.3\n", "dec 264.3; a whole number and two numbers in degrees"),
    ("twice.csv", "name,source_id,ra,dec\na,1,2,3\na,2,2,3\n", "two stars have the name a"),
    ("empty.csv", "", "cannot be read as a CSV file"),
    ("ragged.csv", "source_id,ra,dec\n1,2,3\n1,2,3,4,5\n", "cannot be read as a CSV file"),
    ("broken.json", "{oops", "is not valid JSON"),
    ("list.json", '[{"source_id": 1}]', 'must have the form {"name": {"source_id"'),
    ("no_dec.json", '{"a": {"source_id": 1, "ra": 2}}', "a has no dec"),
    ("rounded.json", '{"a": {"source_id": 4.55763e18, "ra": 2, "dec": 3}}', "a whole number and two numbers in degrees")])
@pytest.mark.parametrize("command", ["run", "download"])
def test_a_list_that_cannot_be_used_is_explained(longarc, tmp_path, command, name, text, why):
    (tmp_path / name).write_text(text)
    assert refused(longarc(command, name), "longarc %s: %s" % (command, name), why) and not (tmp_path / "work").exists()


def test_capitals_and_names_of_a_list(tmp_path):
    def read(text):
        (tmp_path / "t.csv").write_text(text)
        return load_targets(tmp_path / "t.csv")

    star = dict(name="x", source_id=BH27 + 1, ra=264.3, dec=24.3, RA_err=0.1)            # the last digit of an identifier counts
    for head in ("name,source_id,ra,dec,RA_err", "Name,SOURCE_ID, RA,Dec ,RA_err"):
        assert read("%s\nx,%d,264.3,24.3,0.1\n" % (head, BH27 + 1)) == {"x": star}
    assert read("source_id,RA,ra,dec\n1,7,2,3\n") == {"s1": dict(name="s1", source_id=1, RA=7, ra=2, dec=3)}      # the exact name goes first
    assert list(read("name,source_id,ra,dec\n1,11,2,3\n007,12,2,3\n,13,2,3\n")) == ["1", "007", "s13"]
    assert read("source_id,ra,dec\n") == {}


@pytest.mark.parametrize("command", ["run --no-download --only", "images --only", "plot --only", "skyplot --only", "archive --epochs epochs.csv --only", "mcmc"])
def test_an_unknown_name_stops_the_command(longarc, tmp_path, command):
    (tmp_path / "epochs.csv").write_text("id,t,sig\n1,2030,10\n")
    command, *options = command.split()
    call = lambda *names: longarc(command, *names, "list.csv") if command == "mcmc" else longarc(command, "list.csv", *options, *names)
    assert refused(call("nosuchstar"), "no target nosuchstar in list.csv; it has bh27, star_a, star_b, other and 1 more")
    for name in ("BH27", "bh72", str(BH27), "s%d" % BH27):
        assert refused(call(name), "no target %s in list.csv; did you mean bh27?" % name)
    if command != "mcmc":
        assert refused(call("bh27", "star_c", "star_c", "nosuchstar"), "no target star_c and no target nosuchstar in list.csv; it has")
    assert not (tmp_path / "work").exists()                                              # not even the known one is begun


@pytest.mark.parametrize("arguments, why", [
    ("run list.csv --shard 5/4", "a shard is i/n with 1 <= i <= n, such as 1/4, not 5/4"), ("run list.csv --shard x", "not x"),
    ("run list.csv --shard 0/3", "not 0/3"), ("run list.csv --shard 1/2/3", "not 1/2/3"),
    ("inject list.csv --trials 0", "--trials must be at least 1"),
    ("skyplot list.csv --orbits -1", "--orbits must be 0 or more"), ("skyplot list.csv --dpi 5", "--dpi must be between 50 and 1200"),
    ("mcmc bh27 list.csv", "bh27 has no finished fit and no data in work: 'longarc run' comes first"),
    ("archive list.csv --epochs epochs.csv --only bh27", "bh27 has no finished fit in work: 'longarc run' comes first"),
    ("archive list.csv --epochs nothere.csv", "there is no file"), ("archive list.csv --epochs none.csv", "at least one row and the columns id, t, sig"),
    ("archive list.csv --epochs text.csv", "text.csv: t must be a number in every row"),
    ("archive list.csv --epochs zero.csv", "zero.csv: sig must be a positive number in every row"),
    ("select --acc nothere.csv --orb list.csv", "there is no file"),
    ("select --acc list.csv --orb list.csv", "list.csv has no column acceleration_ra: --acc and --orb take the files acc.csv and orb.csv")])
def test_other_wrong_input_is_explained(longarc, tmp_path, arguments, why):
    for name, row in (("epochs", "1,2030,10\n"), ("text", "1,soon,10\n"), ("zero", "1,2030,0\n"), ("none", "")):
        (tmp_path / (name + ".csv")).write_text("id,t,sig\n" + row)
    assert refused(longarc(*arguments.split()), "longarc %s: " % arguments.split()[0], why)


def test_a_server_out_of_reach_ends_in_one_line_and_a_fault_of_the_program_does_not(longarc, monkeypatch):
    def fail(error):
        def fetch():
            raise error
        monkeypatch.setattr("longarc.catalog.fetch_catalogue", fetch)

    fail(urllib.error.URLError("no route to host"))
    assert longarc("catalog") == (1, "", "longarc catalog: <urlopen error no route to host>\n")
    fail(KeyError("a bug"))
    with pytest.raises(KeyError, match="a bug"):
        longarc("catalog")


def test_nothing_to_do_is_said(longarc, tmp_path):
    for command in ("plot", "skyplot"):
        assert longarc(command, "list.csv") == (0, "0 of 5 targets drawn; the others have no finished fit in work\n", "")
    assert "no target of list.csv is downloaded to work" in longarc("inject", "list.csv")[1]
    assert longarc("summarize", "list.csv", "--out", "new/folder/table.csv")[0] == 0 and len(pd.read_csv(tmp_path / "new/folder/table.csv")) == 5


# -- options ------------------------------------------------------------------------------------------------
def test_options_exist_where_they_are_used(longarc, tmp_path):
    (tmp_path / "none.csv").write_text("source_id,ra,dec\n")
    fit = [["--images", "ps1"], ["--no-rv"], ["--no-season-floor"], ["--gp"]]; extra, connections = ["--extra", "nsc"], ["--irsa-connections", "3"]
    for command, takes, refuses in (("download", [extra, connections], fit), ("topup", [connections, ["--min-gap", "0.1"]], fit + [extra]),
                                    ("run", [extra, connections, *fit], [["--min-gap", "0.1"]])):
        assert longarc(command, "none.csv", *sum(takes, []))[0] == 0
        for option in refuses:
            code, _, err = longarc(command, "none.csv", *option)
            assert code == 2 and "unrecognized arguments: " + " ".join(option) in err


def test_run_tells_of_finished_fits_with_other_settings(longarc, tmp_path):
    wd = Workdir(tmp_path / "work")
    for name, config in (("bh27", Config()), ("star_a", replace(Config(), use_rv=False, extra_surveys=("ptf", "nsc"))), ("star_b", None)):
        wd.path(name, "result.json").write_text(json.dumps(dict(name=name, joint=dict(best={}), **(dict(config=config.as_dict()) if config else {}))))
    before = {f.name: f.read_bytes() for f in wd.root.iterdir()}
    run = lambda *options: longarc("run", "list.csv", "--no-download", "--only", *options)
    quiet = (0, "1 targets, 0 to do\n", "")
    assert run("bh27") == run("bh27", "--irsa-connections", "2") == quiet                # how it is downloaded changes no fit
    assert run("star_a", "--no-rv", "--extra", "nsc", "ptf") == quiet                    # nor does the order of the surveys
    told = re.fullmatch(r"1 targets, 0 to do\n1 of 1 finished with other settings \((.*)\); --force fits them again\n", run("star_a")[1])
    assert set(told[1].split(", ")) == {"surveys", "use_rv"}
    assert "(season_floor); --force" in run("bh27", "--no-season-floor")[1]
    told = run("bh27", "star_a", "star_b")[1]                                            # the last one is from before settings were stored
    assert "3 targets, 0 to do\n2 of 3 finished with other settings (" in told and re.search(r" and \d+ more\); --force", told)
    assert {f.name: f.read_bytes() for f in wd.root.iterdir()} == before


def test_a_fit_without_an_optional_survey_says_so(longarc, tmp_path, monkeypatch):
    fast = Config(n_period=12, n_tau=6, n_cloud=30, e_grid=(0.0, 0.4), n_profile_iter=16); monkeypatch.setattr(cli, "Config", lambda: fast)
    wd = Workdir(tmp_path / "work"); target, _ = write_field(wd, "t"); pd.DataFrame([target]).to_csv(tmp_path / "t.csv", index=False)
    f = wd.path("t", "tmass.csv"); rows = f.read_bytes(); f.unlink()
    run = lambda *options: longarc("run", "t.csv", "--no-download", "--extra", "tmass", *options)[1]
    fit = lambda: json.loads(wd.path("t", "result.json").read_text())
    out = run()
    assert "not in the fit, because not downloaded: tmass" in out and "1 of 1 fitted without a survey that was not downloaded (tmass); --force" in out
    assert run() == "1 targets, 0 to do\n1 of 1 finished without a survey that was not downloaded (tmass); --force fits them again\n"
    assert "tmass" not in fit()["joint"]["ground"]
    f.write_bytes(rows)                                                                  # it has arrived
    assert "not downloaded" not in run("--force") and run() == "1 targets, 0 to do\n"
    assert fit()["joint"]["ground"]["tmass"] == 1 and not fit()["errors"]


# -- the NOIRLab Source Catalog -----------------------------------------------------------------------------
BUSY = b'<?xml version="1.0"?>\n<VOTABLE><INFO name="QUERY_STATUS" value="ERROR">PSQLException: FATAL: sorry, too many clients already</INFO></VOTABLE>'
REFUSED = BUSY.replace(b"PSQLException: FATAL: sorry, too many clients already", b"<![CDATA[IllegalArgumentException: no <b>such</b> function]]>")
NSC = Config(extra_surveys=("nsc",))


@pytest.fixture
def nsc(monkeypatch):
    """A stand-in for the service: ``nsc(ra, dec)`` puts measurements around a position and returns their distances from it in degrees.

    It answers a query from the box that the query states, after the answers in ``nsc.first``.  ``nsc.asked`` collects
    the queries, ``nsc.waits`` the pauses between them.
    """
    def fill(ra, dec, n=3000, out_to=0.12):
        rng = np.random.default_rng(1); s, angle = np.radians(rng.uniform(0, out_to, n)), rng.uniform(0, 2 * np.pi, n); d = np.radians(dec)
        y = np.arcsin(np.sin(d) * np.cos(s) + np.cos(d) * np.sin(s) * np.cos(angle))
        x = np.radians(ra) + np.arctan2(np.sin(angle) * np.sin(s) * np.cos(d), np.cos(s) - np.sin(d) * np.sin(y))
        fill.table = pd.DataFrame({c: 1.0 for c in archives.NSC_COLUMNS.split(", ")}, index=range(n)).assign(
            measid=["m%d" % k for k in range(n)], exposure="c4d_1", filter="r", ra=np.degrees(x) % 360.0, dec=np.degrees(y))
        return np.degrees(s)

    def answer(url, timeout=None, tries=None, data=None):
        asked = dict(urllib.parse.parse_qsl(data.decode())); q, t = asked["QUERY"], fill.table; fill.asked.append(q)
        assert url == archives.DATALAB_TAP
        if fill.first:
            return fill.first.pop(0)
        top = int(re.search(r"TOP (\d+) ", q)[1]); assert int(asked["MAXREC"]) == top       # else the service may cut the answer short, unseen
        ra, across, dec = (re.search(p, q) for p in (r"\bra BETWEEN (\S+) AND (\S+)", r"\(ra >= (\S+) OR ra <= (\S+)\)", r"\bdec BETWEEN (\S+) AND (\S+)"))
        t = t[t.dec.between(*map(float, dec.groups()))]
        if ra:
            t = t[t.ra.between(*map(float, ra.groups()))]
        if across:
            t = t[(t.ra >= float(across[1])) | (t.ra <= float(across[2]))]
        return t.head(top).to_csv(index=False).encode()

    fill.first, fill.asked, fill.waits = [], [], []
    monkeypatch.setattr(archives, "http_get", answer); monkeypatch.setattr(archives.time, "sleep", fill.waits.append)
    return fill


@pytest.mark.parametrize("ra, dec", [(264.3, 24.3), (0.02, -30.0), (359.97, 60.0), (0.0, 0.0), (10.0, 85.0), (120.0, 89.96), (200.0, -90.0)])
def test_nsc_takes_the_whole_circle_and_nothing_else(nsc, tmp_path, ra, dec):
    distance = nsc(ra, dec); wd = Workdir(tmp_path)
    info = archives.download_extras("s", dict(ra=ra, dec=dec), wd, NSC)
    got = pd.read_csv(wd.path("s", "nsc_meas.csv.gz"))
    assert list(got) == archives.NSC_COLUMNS.split(", ") and list(got.measid) == ["m%d" % k for k in np.flatnonzero(distance <= NSC.ps1_radius_deg)]
    assert info["nsc_rows"] == len(got) > 1000 and info["nsc_radius"] == NSC.ps1_radius_deg and "nsc_error" not in info
    assert len(nsc.asked) == 1 and not nsc.waits


def test_nsc_shrinks_where_a_field_is_too_full(nsc, tmp_path, monkeypatch):
    distance = nsc(264.3, 24.3); wd = Workdir(tmp_path); monkeypatch.setattr(archives, "NSC_ROWS", 1200)
    info = archives.download_extras("s", dict(ra=264.3, dec=24.3), wd, NSC); r = info["nsc_radius"]
    assert r in (0.0525, 0.0375) and len(nsc.asked) == 2 + (r < 0.05)
    assert len(pd.read_csv(wd.path("s", "nsc_meas.csv.gz"))) == (distance <= r).sum() == info["nsc_rows"] <= 1200
    monkeypatch.setattr(archives, "NSC_ROWS", 10)
    info = archives.download_extras("full", dict(ra=264.3, dec=24.3), wd, NSC)
    assert "more than 10 measurements within 1.0 arcmin" in info["nsc_error"] and not wd.has("full", "nsc_meas.csv.gz")


def test_a_busy_service_is_asked_again_and_a_refusal_is_told(nsc):
    nsc(264.3, 24.3); nsc.first = [BUSY, BUSY]
    assert len(archives.nsc_cone(264.3, 24.3, 0.075)[0]) > 1000 and nsc.waits == [5.0, 10.0]
    nsc.first = [BUSY] * 9; nsc.waits.clear()
    with pytest.raises(OSError, match="the service is busy"):
        archives.nsc_cone(264.3, 24.3, 0.075)
    assert nsc.waits == [5.0, 10.0, 20.0]
    nsc.first = [REFUSED]; nsc.waits.clear()
    with pytest.raises(OSError, match="the service refused the query: IllegalArgumentException: no such function$"):
        archives.nsc_cone(264.3, 24.3, 0.075)
    assert not nsc.waits


def test_download_asks_again_for_a_survey_that_failed(longarc, nsc, tmp_path):
    nsc(264.3, 24.3); wd = Workdir(tmp_path / "work"); (tmp_path / "one.csv").write_text("".join(NAMES.splitlines(True)[:2]))
    wd.path("bh27", "dl.json").write_text('{"name": "bh27"}')
    wd.path("bh27", "dlx.json").write_text('{"name": "bh27", "ptf_rows": 3}')            # from an earlier --extra ptf
    download = lambda: longarc("download", "one.csv", "--extra", "nsc")[1]
    nsc.first = [REFUSED]; out = download()
    assert "1 targets to download" in out and "no such function" in out and not wd.has("bh27", "nsc_meas.csv.gz")
    assert "1/1 bh27" in download() and wd.has("bh27", "nsc_meas.csv.gz")
    info = json.loads(wd.path("bh27", "dlx.json").read_text())
    assert info["ptf_rows"] == 3 and info["nsc_rows"] > 1000 and "nsc_error" not in info
    assert download() == "0 targets to download\n" and len(nsc.asked) == 2
