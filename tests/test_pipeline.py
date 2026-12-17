import json
from dataclasses import replace

import pandas as pd

from longarc import Config, Workdir, classify, scan_with_clipping
from longarc.inject import inject_orbit
from longarc.pipeline import _summary, load_data, summarize, vet_target
from synthetic import make_star

FAST = replace(Config(), n_period=40, n_tau=20, n_cloud=150)


def test_vetting_repeats_the_scan_without_each_survey_and_flags_a_close_neighbour(tmp_path):
    wd = Workdir(tmp_path); target = dict(source_id=1, ra=150.0, dec=20.0, parallax=2.0)
    gaia, ground = make_star(seed=21)
    gaia, ground, truth = inject_orbit(gaia, ground, m2=10.0, period_yr=12.0, parallax_mas=2.0, seed=4)
    gaia.assign(ra0=150.0, dec0=20.0).to_csv(wd.path("t", "gaia_transits.csv"), index=False)
    for sv in ("ps1", "ztf"):
        ground[ground.survey == sv].to_csv(wd.path("t", "ground_%s.csv" % sv), index=False)
    pd.DataFrame(dict(source_id=[1, 2], ra=[150.0, 150.0 + 2.0 / 3600], dec=[20.0, 20.0], phot_g_mean_mag=[15.0, 16.0])).to_csv(
        wd.path("t", "gaia_cone.csv"), index=False)
    g, q = load_data("t", target, wd, FAST)
    assert len(g) == len(gaia) and len(q) == len(ground) and {"pa", "pd"} <= set(q.columns)
    s, dropped, kept = scan_with_clipping(g, q, FAST)
    result = dict(name="t", source_id=1, errors=[], prep=dict(scale={}, epochs=dict(ps1=40, ztf=200), gaia_transits=len(g), refs=100),
                  joint=_summary(s, kept, dropped), class_scan=classify(s, FAST))
    wd.path("t", "result.json").write_text(json.dumps(result))
    v = vet_target("t", target, wd, FAST)
    assert v["class_scan"] == "candidate" and v["no_ztf_class"] == "candidate" and v["no_ps1_class"] in ("candidate", "possible")
    assert v["no_ps1_fm_lo"] <= truth["fm"] <= v["no_ps1_fm_hi"]
    assert v["n_within_6arcsec"] == 1 and "neighbour within" in v["flags"]
    table = summarize({"t": target, "u": dict(source_id=2, ra=1.0, dec=1.0)}, wd)
    assert list(table.status) == ["ok", "missing"] and table.fm_lo[0] <= truth["fm"] <= table.fm_hi[0]
