"""Scene-fit centroids on synthetic images with a known WCS (offline)."""
import numpy as np
import pandas as pd
from astropy.wcs import WCS

from longarc import frames, imaging
from longarc.imaging import PSF, fit_psf_shape, fit_scene, measure_image

RA0, DEC0 = 150.0, 20.0


def make_wcs(scale, n):
    w = WCS(naxis=2); w.wcs.ctype = ["RA---TAN", "DEC--TAN"]; w.wcs.crval = [RA0, DEC0]
    w.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]; w.wcs.cdelt = [-scale / 3600, scale / 3600]
    return w


def render(n, psf, xs, ys, fluxes, rng, sky_sigma=1.0, bkg=10.0, half=25):
    img = np.full((n, n), bkg) + rng.normal(0, sky_sigma, (n, n))
    for x, y, f in zip(xs, ys, fluxes):
        x0, x1, y0, y1, _ = imaging._cut(img.shape, x, y, half)
        Y, X = np.mgrid[y0:y1, x0:x1]
        img[y0:y1, x0:x1] += f * psf(X - x, Y - y)
    return img


def test_isolated_stars_are_recovered_without_bias():
    rng = np.random.default_rng(1); psf = PSF.from_fwhm("moffat", 4.0, beta=3.0, ellip=0.1, theta=0.4)
    n = 300; gx, gy = np.meshgrid(np.arange(8) * 34 + 30, np.arange(5) * 55 + 30)      # 40 stars on a grid, sub-pixel phases random
    xs, ys = gx.ravel() + rng.uniform(0, 1, 40), gy.ravel() + rng.uniform(0, 1, 40)
    img = render(n, psf, xs, ys, np.full(40, 3000.0), rng); bad = np.zeros_like(img, bool)
    dx, dy, sx = [], [], []
    for x, y in zip(xs, ys):
        r = fit_scene(img, bad, psf, [x + 0.3], [y - 0.2], [True], 8, 3.0)
        assert r["ok"]; dx.append(r["x"] - x); dy.append(r["y"] - y); sx.append(r["sig_x"])
    dx, dy = np.array(dx), np.array(dy)
    assert abs(dx.mean()) < 3 * dx.std() / np.sqrt(40) + 1e-3 and abs(dy.mean()) < 3 * dy.std() / np.sqrt(40) + 1e-3
    assert 0.6 < dx.std() / np.median(sx) < 1.5                      # quoted errors are about right


def test_forced_neighbour_removes_the_pull_of_a_close_pair():
    # ZTF-like: 1.0"/pixel, 2" seeing, neighbour at 2.1", 1 mag fainter and 1 mag brighter
    rng = np.random.default_rng(2); psf = PSF.from_fwhm("moffat", 2.0, beta=2.5, sub=3)
    for dmag in (1.0, -1.0):
        single, forced, err = [], [], []
        for k in range(60):
            x, y = 40 + rng.uniform(-0.5, 0.5), 40 + rng.uniform(-0.5, 0.5)
            ang = rng.uniform(0, 2 * np.pi); ux, uy = np.cos(ang), np.sin(ang)
            xn, yn = x + 2.1 * ux, y + 2.1 * uy
            img = render(80, psf, [x, xn], [y, yn], [20000.0, 20000.0 * 10 ** (-0.4 * dmag)], rng, sky_sigma=3.0, half=20)
            bad = np.zeros_like(img, bool)
            r1 = fit_scene(img, bad, psf, [x], [y], [True], 4, 1.0)
            r2 = fit_scene(img, bad, psf, [x, xn], [y, yn], [True, False], 4, 1.0)
            single.append(((r1["x"] - x) * ux + (r1["y"] - y) * uy) * 1000)    # mas, towards the neighbour
            forced.append(((r2["x"] - x) * ux + (r2["y"] - y) * uy) * 1000); err.append(r2["sig_x"] * 1000)
        single, forced = np.array(single), np.array(forced)
        assert single.mean() > 20.0                                     # the neighbour pulls a single-star fit by tens of mas
        assert abs(forced.mean()) < 3 * forced.std() / np.sqrt(len(forced))
        assert 0.5 < forced.std() / np.median(err) < 2.0


def test_psf_shape_fit_recovers_moffat_parameters():
    rng = np.random.default_rng(3); true = PSF.from_fwhm("moffat", 5.0, beta=2.8, ellip=0.15, theta=0.7)
    xs, ys = rng.uniform(30, 370, 20), rng.uniform(30, 370, 20)
    img = render(400, true, xs, ys, np.full(20, 2e5), rng, sky_sigma=2.0, half=30)
    psf, t = fit_psf_shape(img, np.zeros_like(img, bool), xs + 0.3, ys - 0.3, "moffat", 4.0)
    assert psf is not None and len(t) >= 15
    assert abs(psf.beta - 2.8) < 0.3 and abs(psf.fwhm / true.fwhm - 1) < 0.03
    assert np.allclose([psf.A, psf.B, psf.C], [true.A, true.B, true.C], rtol=0.1, atol=0.003)
    g, tg = fit_psf_shape(img, np.zeros_like(img, bool), xs, ys, "gauss", 4.0)
    assert np.median(t.rss) < 0.5 * np.median(tg.rss)                # a Gaussian does not fit Moffat wings


def _field(rng, n_star=70, scale=1.0, npix=420, sep_pair=2.5):
    """A Gaia cone with a target that has a close neighbour, a blend control, and isolated reference stars."""
    w = make_wcs(scale, npix); half = npix * scale / 2 - 25
    ex, ny_ = rng.uniform(-half, half, n_star), rng.uniform(-half, half, n_star)      # arcsec east, north
    ex[0] = ny_[0] = 0.0; ex[1], ny_[1] = sep_pair, 0.3                             # target and its neighbour
    ex[2], ny_[2] = ex[3] + 0.0, ny_[3] + 3.0                                       # a blend control (3 pairs with 2)
    dec = DEC0 + ny_ / 3600; ra = RA0 + ex / 3600 / np.cos(np.radians(DEC0))
    g = rng.uniform(15.0, 18.5, n_star); g[0], g[1], g[2], g[3] = 17.0, 17.8, 16.5, 16.9
    cone = pd.DataFrame(dict(source_id=np.arange(1, n_star + 1, dtype=np.int64), ra=ra, dec=dec, pmra=0.0, pmdec=0.0, parallax=0.0,
                             phot_g_mean_mag=g, ruwe=1.0, bp_rp=1.0))
    return cone, w


def _image_of(cone, w, rng, psf, npix, mask=None):
    with np.errstate(all="ignore"):
        px, py = w.all_world2pix(cone.ra, cone.dec, 0)
    img = render(npix, psf, px, py, 10 ** (-0.4 * (cone.phot_g_mean_mag.to_numpy() - 25.0)), rng, sky_sigma=5.0, half=20)
    bad = np.zeros_like(img, bool)
    if mask is not None:
        bad[mask] = True; img[mask] = np.nan
    return img, bad, px, py


def test_masked_pixels_and_edge_stars_do_not_crash():
    rng = np.random.default_rng(4); cone, w = _field(rng, npix=300)
    cone.loc[5, ["ra", "dec"]] = w.all_pix2world([[2.0, 150.0]], 0)[0]            # a reference star 2 pixels from the edge
    psf = PSF.from_fwhm("moffat", 2.2, beta=3.0, sub=3)
    tx, ty = w.all_world2pix([[RA0, DEC0]], 0)[0]
    mask = (slice(int(ty) - 1, int(ty) + 2), slice(int(tx) - 1, int(tx) + 2))   # bad pixels on the target
    img, bad, px, py = _image_of(cone, w, rng, psf, 300, mask)
    bad[:, 250:] = True; img[:, 250:] = np.nan                                     # and a masked strip
    target = dict(source_id=1, ra=RA0, dec=DEC0)
    stars, _, _ = imaging.stars_to_measure(cone, target)
    stars = pd.concat([stars, pd.DataFrame(dict(source_id=[6], role=["ref"]))]).drop_duplicates("source_id")
    m, info = measure_image(img, bad, w, 58000.0, cone, stars, "ztf")
    assert len(m) and "error" not in info
    assert m.loc[m.source_id == 1, "flag"].iloc[0] & imaging.FLAG_BAD
    assert m[m.source_id == 6].empty or m.loc[m.source_id == 6, "flag"].iloc[0] & imaging.FLAG_EDGE


def test_measure_and_tie_return_what_the_pipeline_needs():
    rng = np.random.default_rng(5); npix = 420; cone, w = _field(rng, npix=npix)
    target = dict(source_id=1, ra=RA0, dec=DEC0); cfg = frames.Config()
    psf = PSF.from_fwhm("moffat", 2.0, beta=2.5, sub=3)
    stars, refs, bc = imaging.stars_to_measure(cone, target, cfg)
    assert 3 in set(bc.source_id) and 2 in set(bc.source_id)             # the blend control pair
    parts = []
    for k, mjd in enumerate((58000.3, 58300.2, 58600.4)):
        img, bad, px, py = _image_of(cone, w, rng, psf, npix)
        m, info = measure_image(img, bad, w, mjd, cone, stars, "ztf")
        assert info["n_good"] > 40 and abs(info["fwhm_arcsec"] - 2.0) < 0.1 and abs(info["beta"] - 2.5) < 0.4
        m["exposure"] = str(20180000000000 + k); m["band"] = "r"; m["image"] = "img%d" % k; parts.append(m)
    meas = pd.concat(parts, ignore_index=True)
    assert set(imaging.MEAS_COLUMNS) - {"image"} <= set(meas.columns) | {"exposure"}
    t = meas[meas.source_id == 1]
    d = frames.tan_proj(t.ra.to_numpy(), t.dec.to_numpy(), RA0, DEC0)
    assert np.all(np.hypot(*d) < 40)                                      # target next to a neighbour 2.5" away: unbiased to < 40 mas
    _, tgt = frames.load_refs(cone, target, cfg)
    x5 = np.zeros(5)
    e, c = imaging.tie_ztf_images(meas, target, refs, tgt, x5, cfg)
    cols = {"survey", "band", "key", "mjd", "t", "x", "y", "sig", "sig_meas", "sig_frame", "n_ref", "n_near", "frame_rms", "zx", "zy", "airmass"}
    assert len(e) == 3 and cols <= set(e.columns) and set(e.survey) == {"ztf"}
    assert {"survey", "key", "t", "source_id", "rx", "ry", "sig", "g", "band"} <= set(c.columns)
    assert np.all(np.hypot(e.x, e.y) < 70)                               # single-exposure error of the target is about 20 mas
    for f in (imaging.tie_ps1_images, imaging.tie_sdss_images):
        e2, _ = f(meas, target, refs, tgt, x5, cfg)
        assert len(e2) == 3 and cols <= set(e2.columns)
    e3, c3, b3 = imaging._tie(meas, target, refs, tgt, x5, cfg, "ztf", extra=bc)
    assert len(b3) and set(b3.source_id) <= set(bc.source_id) and not set(c3.source_id) & set(bc.source_id)
    a = imaging._annotate(b3, bc, "image")
    assert {"d_par", "d_perp", "nb_sep", "nb_dmag"} <= set(a.columns) and np.median(np.abs(a.d_par)) < 25


def test_a_rejected_target_is_not_replaced_by_its_neighbour():
    """An exposure whose target measurement is rejected gives no epoch; the neighbour an arcsecond away is never
    recorded as the target."""
    rng = np.random.default_rng(5); npix = 420; cone, w = _field(rng, npix=npix, sep_pair=1.0)
    cone.loc[0, "phot_g_mean_mag"] = 19.3; cone.loc[1, "phot_g_mean_mag"] = 15.5       # faint target, bright neighbour 1" east
    target = dict(source_id=1, ra=RA0, dec=DEC0); cfg = frames.Config()
    psf = PSF.from_fwhm("moffat", 2.0, beta=2.5, sub=3)
    stars, refs, bc = imaging.stars_to_measure(cone, target, cfg)
    parts = []
    for k, mjd in enumerate((58000.3, 58300.2)):
        img, bad, px, py = _image_of(cone, w, rng, psf, npix)
        m, info = measure_image(img, bad, w, mjd, cone, stars, "ztf")
        m["exposure"] = str(20180000000000 + k); m["band"] = "r"; m["image"] = "img%d" % k; parts.append(m)
    meas = pd.concat(parts, ignore_index=True)
    _, tgt = frames.load_refs(cone, target, cfg); x5 = np.zeros(5)
    e, _ = imaging.tie_ztf_images(meas, target, refs, tgt, x5, cfg)
    assert len(e) == 2 and e.chi2_rel.notna().all() and np.all(np.hypot(e.x, e.y) < 500)
    first = meas.exposure == meas.exposure.iloc[0]
    meas.loc[first & (meas.source_id == 1), "flag"] |= imaging.FLAG_SHIFT             # the target's fit on one image is thrown out
    e, c = imaging.tie_ztf_images(meas, target, refs, tgt, x5, cfg)
    assert len(e) == 1 and str(e.key.iloc[0]) == str(meas.exposure[~first].iloc[0]) and np.hypot(e.x.iloc[0], e.y.iloc[0]) < 500
    meas.loc[meas.source_id == 1, "flag"] |= imaging.FLAG_SHIFT                       # on both: no epoch at all
    e, c = imaging.tie_ztf_images(meas, target, refs, tgt, x5, cfg)
    assert len(e) == 0 and len(c) == 0


def test_image_tables_without_rows_do_not_stop_a_run(tmp_path):
    """A batch in which every image failed leaves files that the next batch and the tie must be able to read."""
    from longarc.workdir import Workdir
    wd = Workdir(tmp_path)
    imaging._flush("t", wd, "ztf", ("moffat",), {"moffat": []}, [], ["img0"])           # nothing measured, no quality rows
    imaging._flush("t", wd, "ztf", ("moffat",), {"moffat": []}, [dict(image="img1", n_good=3)], ["img1"])
    assert list(pd.read_csv(wd.path("t", "imgqa_ztf.csv")).image) == ["img1"]
    wd.path("u", "imgqa_ztf.csv").write_text("\n")                                    # as an earlier version wrote it
    imaging._flush("u", wd, "ztf", ("moffat",), {"moffat": []}, [dict(image="img2", n_good=1)], ["img2"])
    assert list(pd.read_csv(wd.path("u", "imgqa_ztf.csv")).image) == ["img2"]
    empty = pd.read_csv(wd.path("t", "meas_ztf.csv.gz"))                                # header only
    assert len(empty) == 0 and len(imaging.usable(empty)) == 0
    e, c = imaging.tie_ztf_images(empty, dict(source_id=1, ra=RA0, dec=DEC0), None, None, np.zeros(5))
    assert len(e) == 0 and len(c) == 0
