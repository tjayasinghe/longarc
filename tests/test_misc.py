import numpy as np
import pandas as pd
import pytest

from longarc import Config, shard
from longarc.catalog import acceleration_queries, add_acceleration_proxies, select_targets
from longarc.frames import load_refs, process_exposure, tan_proj
from longarc.gaia_epoch import mjd_to_jyear, parse_arr, tcb_ns_to_jyear
from longarc.masses import fm_from_masses, m2_from_fm, mann_mass, mass_class
from longarc.workdir import load_targets


def test_shards_partition_the_list():
    names = ["t%d" % i for i in range(23)]
    parts = [shard(names, "%d/4" % i) for i in range(1, 5)]
    assert sorted(sum(parts, [])) == sorted(names)
    assert shard(names, None) == names
    with pytest.raises(ValueError):
        shard(names, "5/4")


def test_targets_keep_exact_source_ids(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("source_id,ra,dec\n4557629495620225792,264.285,24.340\n")
    t = load_targets(f)
    assert t["s4557629495620225792"]["source_id"] == 4557629495620225792


def test_parse_and_time():
    assert np.allclose(parse_arr("(1.5, NaN, true, false)"), [1.5, np.nan, 1, 0], equal_nan=True)
    assert tcb_ns_to_jyear(0) == 2010.0 and mjd_to_jyear(51544.5) == 2000.0


def test_mann_relation_and_companion_mass():
    assert float(mann_mass(7.5)) == pytest.approx(10 ** -0.642)
    assert np.isnan(mann_mass(3.0))
    for m1, m2 in [(1.1, 9.6), (0.3, 0.07), (1.0, 1.0)]:
        assert float(m2_from_fm(fm_from_masses(m1, m2), m1)) == pytest.approx(m2, rel=1e-6)
    assert mass_class(9.6, 1.1) == "black-hole mass" and mass_class(0.5, 0.3) == "heavier than primary"


def test_acceleration_proxies_are_exact_for_a_circular_face_on_orbit():
    a0, P = 20.0, 15.0                      # mas, yr
    w = 2 * np.pi / P
    acc = pd.DataFrame(dict(source_id=[1], ra=[10.0], dec=[5.0], parallax=[2.0], parallax_error=[0.02], phot_g_mean_mag=[15.0], bp_rp=[1.0],
                            b=[30.0], ipd_frac_multi_peak=[0], ruwe_single=[3.0], acceleration_ra=[a0 * w ** 2], acceleration_dec=[0.0],
                            acceleration_ra_error=[0.01], acceleration_dec_error=[0.01], derivative_acceleration_ra=[0.0],
                            derivative_acceleration_dec=[a0 * w ** 3], derivative_acceleration_ra_error=[0.01],
                            derivative_acceleration_dec_error=[0.01]))
    p = add_acceleration_proxies(acc).iloc[0]
    assert p.proxy_period_yr == pytest.approx(P) and p.proxy_a0_mas == pytest.approx(a0)
    assert p.proxy_fm == pytest.approx((a0 / 2.0) ** 3 / P ** 2)
    orb = pd.DataFrame(dict(source_id=[2], solution_type=["Orbital"], ra=[20.0], dec=[10.0], parallax=[1.0], parallax_error=[0.05],
                            period=[3652.5], period_error=[300.0], semi_major_axis=[6.0], phot_g_mean_mag=[16.0], bp_rp=[1.2], b=[-40.0],
                            ipd_frac_multi_peak=[0], ruwe_single=[4.0]))
    t = select_targets(acc, orb)
    assert list(t.cls) == ["orb", "acc"] and list(t.name) == ["s2", "s1"]
    assert len(acceleration_queries()) == 5


def test_frame_tie_recovers_a_known_offset():
    rng = np.random.default_rng(0); n = 120; ra0, dec0 = 150.0, 20.0
    ra = ra0 + rng.uniform(-200, 200, n) / 3600 / np.cos(np.radians(dec0)); dec = dec0 + rng.uniform(-200, 200, n) / 3600
    g = rng.uniform(14, 18, n); ra[0], dec[0], g[0] = ra0, dec0, 16.0          # the first star is the target
    cone = pd.DataFrame(dict(source_id=np.arange(1, n + 1), ra=ra, dec=dec, pmra=0.0, pmdec=0.0, parallax=0.0, ruwe=1.0, phot_g_mean_mag=g))
    target = dict(source_id=1, ra=ra0, dec=dec0)
    refs, tgt = load_refs(cone, target, Config())
    assert refs.control.sum() > 0 and (refs.source_id != 1).all()
    shift_e, shift_n, off_e, off_n = 200.0, -150.0, 30.0, -20.0     # mas: frame error, and the target's true offset
    det_ra = ra + (shift_e + rng.normal(0, 3, n)) / 3.6e6 / np.cos(np.radians(dec)); det_dec = dec + (shift_n + rng.normal(0, 3, n)) / 3.6e6
    det_ra[0] += off_e / 3.6e6 / np.cos(np.radians(dec0)); det_dec[0] += off_n / 3.6e6
    ep, ctrl = process_exposure(target, refs, tgt, np.zeros(5), det_ra, det_dec, 58000.0, "ztf", "r", 1, "ztf", Config())
    assert ep is not None and len(ctrl) == refs.control.sum()
    assert ep["x"] == pytest.approx(off_e, abs=5 * ep["sig"]) and ep["y"] == pytest.approx(off_n, abs=5 * ep["sig"])
    assert 1.0 < ep["sig"] < 10.0
    x, y = tan_proj(np.array([ra0 + 1 / 3600 / np.cos(np.radians(dec0))]), np.array([dec0 + 1 / 3600]), ra0, dec0)
    assert x[0] == pytest.approx(1000.0, rel=1e-4) and y[0] == pytest.approx(1000.0, rel=1e-4)


def test_single_star_is_matched_even_when_gaia_gives_the_target_no_parallax(tmp_path):
    from longarc import Workdir
    from longarc.pipeline import pick_single, pick_singles
    rng = np.random.default_rng(1); n = 60; ra0, dec0 = 150.0, 20.0
    ra = ra0 + rng.uniform(-120, 120, n) / 3600 / np.cos(np.radians(dec0)); dec = dec0 + rng.uniform(-120, 120, n) / 3600
    cone = pd.DataFrame(dict(source_id=np.arange(1, n + 1), ra=ra, dec=dec, pmra=1.0, pmdec=1.0, parallax=rng.uniform(0.5, 2.0, n),
                             parallax_error=0.03, ruwe=1.0, phot_g_mean_mag=rng.uniform(14, 16, n)))
    cone.loc[0, ["ra", "dec", "phot_g_mean_mag", "parallax", "ruwe"]] = [ra0, dec0, 15.0, np.nan, np.nan]   # as for a DR4 binary
    wd = Workdir(tmp_path); cone.to_csv(wd.path("f", "gaia_cone.csv"), index=False)
    s = pick_single("f", dict(source_id=1, ra=ra0, dec=dec0, parallax=1.0), wd)
    assert s is not None and s.source_id != 1 and 20 < s.dist_arcsec < 135
    assert abs(s.phot_g_mean_mag - 15.0) < 1.5 and 1 / 3 < s.parallax < 3
    assert pick_single("f", dict(source_id=1, ra=ra0, dec=dec0), wd) is not None      # no parallax anywhere: match on brightness alone
    ranked = pick_singles("f", dict(source_id=1, ra=ra0, dec=dec0, parallax=1.0), wd, k=4)
    assert 1 <= len(ranked) <= 4 and ranked.source_id.is_unique and ranked.source_id.iloc[0] == s.source_id


def test_turbulence_gp_recovers_a_curl_free_field():
    from longarc.frames import fit_turbulence_gp, rob
    rng = np.random.default_rng(5); n = 140
    u, v = rng.uniform(-200, 200, n), rng.uniform(-200, 200, n)                 # arcsec
    def field(x, y):                                                              # gradient of a smooth potential: no curl
        return 12 * np.cos(x / 70.0) * np.sin(y / 90.0), 12 * (70.0 / 90.0) * np.sin(x / 70.0) * np.cos(y / 90.0)
    fx, fy = field(u, v); rx, ry = fx + rng.normal(0, 3, n), fy + rng.normal(0, 3, n)
    gp = fit_turbulence_gp(u, v, rx, ry)
    assert gp is not None and 15 <= gp.length <= 240
    up, vp = rng.uniform(-150, 150, 60), rng.uniform(-150, 150, 60); px, py = gp.predict(up, vp); tx, ty = field(up, vp)
    assert np.sqrt(np.mean((px - tx) ** 2 + (py - ty) ** 2)) < 0.5 * np.sqrt(np.mean(tx ** 2 + ty ** 2))
    assert rob(np.concatenate([gp.loo_x, gp.loo_y])) < 0.6 * rob(np.concatenate([rx, ry]))      # leave-one-out residuals shrink
    assert fit_turbulence_gp(u, v, rng.normal(0, 3, n), rng.normal(0, 3, n)) is None             # white noise: no field


def test_mean_epoch_catalogue_tie_recovers_a_known_offset():
    from longarc.frames import tie_mean_catalog
    rng = np.random.default_rng(2); n = 150; ra0, dec0 = 150.0, 20.0
    ra = ra0 + rng.uniform(-200, 200, n) / 3600 / np.cos(np.radians(dec0)); dec = dec0 + rng.uniform(-200, 200, n) / 3600
    g = rng.uniform(13.5, 16.5, n); pmra, pmdec = rng.normal(0, 8, n), rng.normal(0, 8, n); ra[0], dec[0], g[0], pmra[0], pmdec[0] = ra0, dec0, 15.0, 0.0, 0.0
    cone = pd.DataFrame(dict(source_id=np.arange(1, n + 1), ra=ra, dec=dec, pmra=pmra, pmdec=pmdec, parallax=0.5, ruwe=1.0, phot_g_mean_mag=g))
    target = dict(source_id=1, ra=ra0, dec=dec0); refs, tgt = load_refs(cone, target, Config())
    ep = rng.uniform(1999.0, 2003.0, n); dt = ep - 2017.5                           # each star at its own mean epoch
    cra = ra + (pmra * dt + 120.0 + rng.normal(0, 20, n)) / 3.6e6 / np.cos(np.radians(dec)); cdec = dec + (pmdec * dt - 80.0 + rng.normal(0, 20, n)) / 3.6e6
    cra[0] += 60.0 / 3.6e6 / np.cos(np.radians(dec0)); cdec[0] += -45.0 / 3.6e6     # the target sat 60 mas east, 45 mas south of its Gaia track
    rows, ctrl = tie_mean_catalog(pd.DataFrame(dict(ra=cra, dec=cdec, epoch=ep)), target, refs, tgt, np.zeros(5), "ucac4")
    assert len(rows) == 1 and len(ctrl) > 0 and rows.no_parallax[0] == 1 and rows.t[0] == pytest.approx(ep[0])
    assert rows.x[0] == pytest.approx(60.0, abs=4 * rows.sig[0] + 20) and rows.y[0] == pytest.approx(-45.0, abs=4 * rows.sig[0] + 20)
    assert 5 < rows.sig[0] < 60


def test_season_floor_is_measured_or_falls_back():
    """Seasonal means of control stars: a real floor is recovered; noisy controls keep the survey default; precise clean ones overrule it."""
    import numpy as np, pandas as pd
    from longarc.frames import apply_season_floor, season_floor, season_index
    rng = np.random.default_rng(0)

    def controls(floor, sig, n_star=12, n_season=6, n_per=40):
        rows, eps = [], []
        for s in range(n_season):
            t = 2018.3 + s + rng.uniform(0.0, 0.4, n_per)
            for k, tt in enumerate(t):
                eps.append(dict(key="%d-%d" % (s, k), t=tt, zx=rng.normal(0, 0.3), zy=rng.normal(0, 0.3), band="r", sig=sig, survey="ztf"))
            for star in range(n_star):
                ox, oy = rng.normal(0, floor, 2)
                rows += [dict(survey="ztf", key="%d-%d" % (s, k), t=tt, source_id=star, rx=ox + rng.normal(0, sig), ry=oy + rng.normal(0, sig),
                              sig=sig, g=15.0, band="r") for k, tt in enumerate(t)]
        return pd.DataFrame(rows), pd.DataFrame(eps)

    c, e = controls(3.0, 10.0)
    f, n = season_floor(c, e, 0.0); assert n == 12 * 6 * 2 and 2.2 < f < 3.8
    assert 2.2 < season_floor(c, e, 0.0, default=0.5)[0] < 3.8      # a floor clearly above the default is kept as measured
    c, e = controls(0.0, 40.0)                          # too noisy to see a 2 mas floor: the default stays
    assert season_floor(c, e, 0.0, default=2.0)[0] == 2.0
    c, e = controls(0.0, 3.0)                           # precise and clean: the default is overruled
    assert season_floor(c, e, 0.0, default=2.0)[0] < 1.0
    assert season_floor(c.iloc[:50], e, 0.0, default=2.0) == (2.0, 0) and season_floor(c.iloc[:50], e, 0.0)[0] is None
    out = apply_season_floor(e, 2.0, 0.0)
    assert np.allclose(out.sig ** 2, e.sig ** 2 + 40 * 4.0)      # 40 exposures share each season: their mean keeps the floor
    assert len(set(season_index(e.t, 0.0))) == 6


def test_control_stars_tell_a_bad_exposure():
    """A shift that all control stars of an exposure share counts against it; a star that is always off or noisy does not, and one bad star seldom."""
    from longarc.frames import exposure_spread
    rng = np.random.default_rng(4); n_exposure, n_star = 60, 14
    c = pd.DataFrame([dict(key=k, band="gr"[k % 2], source_id=j, rx=rng.normal(0, 10.0), ry=rng.normal(0, 10.0), sig=10.0) for k in range(n_exposure) for j in range(n_star)])
    c.loc[c.source_id == 3, "ry"] += 45.0                             # always off, as its neighbour or its colour may do
    c.loc[c.source_id == 5, ["rx", "ry"]] *= 4.0                      # noisier than its brightness says
    c.loc[(c.key < 20) & (c.source_id == 7), "rx"] += 300.0           # one bad star in each of 20 exposures
    c.loc[c.key == 30, "rx"] += 45.0
    e = exposure_spread(pd.DataFrame(dict(key=[str(k) for k in range(n_exposure)] + ["none"])), c).set_index("key")
    assert e.ctrl_p["30"] < 1e-8 and 2.5 < e.ctrl_rms["30"] < 4.2      # (4.5^2 + 1 + 1) / 2 = 3.3^2
    assert (e.ctrl_p.drop(["30", "none"]) < 0.01).sum() <= 4
    assert tuple(e.loc["none"]) == (0.0, 1.0)
    half = exposure_spread(e.reset_index()[["key"]], c, scale=2.0).set_index("key")
    assert half.ctrl_rms["30"] == pytest.approx(e.ctrl_rms["30"] / 2, rel=0.2)
    assert exposure_spread(pd.DataFrame(), c).empty and exposure_spread(pd.DataFrame(dict(key=[1])), None).ctrl_p[0] == 1.0


def test_offset_floor_is_measured_on_control_stars_or_falls_back():
    """The width of the per-star offset between a survey and the Gaia frame, from the control stars."""
    import numpy as np, pandas as pd
    from longarc.frames import apply_season_floor, offset_floor, survey_offsets
    rng = np.random.default_rng(1)

    def controls(width, n_star=40, n_ep=36, sig=10.0):
        eps = pd.DataFrame(dict(key=np.arange(n_ep).astype(str), t=np.sort(rng.uniform(2010.5, 2014.5, n_ep)), zx=rng.normal(0, 0.3, n_ep),
                                zy=rng.normal(0.8, 0.1, n_ep), band=rng.choice(["g", "r", "i"], n_ep), sig=sig, survey="ps1"))
        rows = []
        for star in range(n_star):
            ox, oy = rng.normal(0, width, 2); kappa = rng.normal(0, 20.0)      # each star has its own refraction coefficient
            rows.append(eps.assign(source_id=star, rx=ox + kappa * eps.zx + rng.normal(0, sig, n_ep),
                                   ry=oy + kappa * eps.zy + rng.normal(0, sig, n_ep)))
        return pd.concat(rows, ignore_index=True), eps

    c, e = controls(4.0)
    o, err = survey_offsets(c, e, 0.0); assert len(o) == 80 and 1.5 < np.median(err) < 12.0
    w, n = offset_floor(c, e, 0.0); assert n == 40 and 2.5 < w < 6.0
    assert offset_floor(c, e, 0.0, default=3.5)[0] == 3.5                 # 40 stars cannot tell 4 from 3.5: the default stays
    c, e = controls(9.0)
    assert 6.5 < offset_floor(c, e, 0.0, default=3.5)[0] < 10.0           # clearly more than the default: as measured
    c, e = controls(0.0)
    assert offset_floor(c, e, 0.0)[0] < 1.5                               # nothing to find: nearly zero
    assert 0.3 < offset_floor(c, e, 0.0, default=3.5)[0] < 2.6            # with a default: the upper limit, not zero
    few = c[c.source_id < 5]
    assert offset_floor(few, e, 0.0, default=3.5) == (3.5, 5) and offset_floor(few, e, 0.0)[0] is None
    one = apply_season_floor(e, 2.7, 0.0, pool_bands=True); per = apply_season_floor(e, 2.7, 0.0)
    assert (one.sig >= per.sig - 1e-12).all() and one.sig.mean() > per.sig.mean()   # a season shared by all bands weighs more
