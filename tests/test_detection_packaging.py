"""Tests for highpm.detection_packaging."""

import fitsio
import h5py
import numpy as np

from highpm.detection_packaging import (
    exclusion_region_mask,
    exposure_radec,
    parallax_factors,
    read_exposure_table,
    rotate_covariances_to_healpix_frame,
)
from highpm.gnomonic_converter import gnomonicJacobian, gnomonic_plate2sky, projectGnomonic


def _table(**cols):
    """Structured array from column name -> values (multi-d values become sub-arrays)."""
    cols = {k: np.asarray(v) for k, v in cols.items()}
    n = len(next(iter(cols.values())))
    tab = np.zeros(n, dtype=[(k, v.dtype, v.shape[1:]) for k, v in cols.items()])
    for k, v in cols.items():
        tab[k] = v
    return tab


def test_read_exposure_table(tmp_path):
    """FITS via fitsio and pixmappy-style HDF5 via h5py give the same columns."""
    tab = _table(expnum=[1, 2], pole=[[10.0, -30.0], [20.0, -40.0]],
                 obsicrs=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    fits_path, h5_path = str(tmp_path / "exp.fits"), str(tmp_path / "exp.hdf5")
    fitsio.write(fits_path, tab)
    with h5py.File(h5_path, "w") as f:
        f["__astropy_table__"] = tab
    for path in (fits_path, h5_path):
        got = read_exposure_table(path)
        e, r, d = exposure_radec(got)
        assert list(e) == [1, 2] and list(r) == [10.0, 20.0] and list(d) == [-30.0, -40.0]
        cols = {c.lower(): c for c in got.dtype.names}
        assert np.array_equal(got[cols["obsicrs"]], tab["obsicrs"])


def test_rotate_covariances_to_healpix_frame():
    """Self-check: identity at the GPR tangent point, ERRWIN adds onto the
    diagonal there, and a 3-deg offset matches M @ C @ M.T."""
    dtype = [
        ("BEST_RA", "f8"), ("BEST_DEC", "f8"),
        ("BEST_RA_ERR", "f8"), ("BEST_DEC_ERR", "f8"), ("BEST_RA_DEC_CORR", "f8"),
        ("GPR_RA0", "f8"), ("GPR_DEC0", "f8"),
        ("ERRAWIN_WORLD", "f8"), ("ERRBWIN_WORLD", "f8"), ("ERRTHETAWIN_J2000", "f8"),
    ]
    det = np.zeros(1, dtype=dtype)
    det["BEST_RA"], det["BEST_DEC"] = 10.0, -30.0
    det["BEST_RA_ERR"], det["BEST_DEC_ERR"], det["BEST_RA_DEC_CORR"] = 0.2, 0.1, 0.3
    det["GPR_RA0"], det["GPR_DEC0"] = 10.0, -30.0
    gpr_cov_before = 0.3 * 0.2 * 0.1  # corr * err_ra * err_dec

    same_center = rotate_covariances_to_healpix_frame(det.copy(), 10.0, -30.0)
    assert np.isclose(same_center["BEST_RA_ERR"][0], 0.2)
    assert np.isclose(same_center["BEST_DEC_ERR"][0], 0.1)
    assert np.isclose(same_center["BEST_RA_DEC_CORR"][0], 0.3)

    # ERR*WIN ellipse, PA East of North. At the tangent point xi = East and
    # eta = North, so the added term must be R diag(a^2, b^2) R^T with the
    # major axis along (East, North) = (sin PA, cos PA).
    a, b = 0.3, 0.15
    for pa_deg in (0.0, 30.0, 45.0, 90.0, 135.0, 180.0):
        det_with_ellipse = det.copy()
        det_with_ellipse["ERRAWIN_WORLD"] = a / 3600.0
        det_with_ellipse["ERRBWIN_WORLD"] = b / 3600.0
        det_with_ellipse["ERRTHETAWIN_J2000"] = pa_deg
        with_ellipse = rotate_covariances_to_healpix_frame(det_with_ellipse, 10.0, -30.0)
        pa = np.radians(pa_deg)
        major = np.array([np.sin(pa), np.cos(pa)])
        minor = np.array([np.cos(pa), -np.sin(pa)])
        ellipse = a**2 * np.outer(major, major) + b**2 * np.outer(minor, minor)
        total = ellipse + np.array([[0.2**2, gpr_cov_before], [gpr_cov_before, 0.1**2]])
        assert np.isclose(with_ellipse["BEST_RA_ERR"][0] ** 2, total[0, 0]), pa_deg
        assert np.isclose(with_ellipse["BEST_DEC_ERR"][0] ** 2, total[1, 1]), pa_deg
        assert np.isclose(
            with_ellipse["BEST_RA_DEC_CORR"][0],
            total[0, 1] / np.sqrt(total[0, 0] * total[1, 1]),
        ), pa_deg
    # PA = 0: major axis along North.
    det_north = det.copy()
    det_north["ERRAWIN_WORLD"], det_north["ERRBWIN_WORLD"] = a / 3600.0, b / 3600.0
    north = rotate_covariances_to_healpix_frame(det_north, 10.0, -30.0)
    assert np.isclose(north["BEST_DEC_ERR"][0] ** 2, 0.1**2 + a**2)
    assert np.isclose(north["BEST_RA_ERR"][0] ** 2, 0.2**2 + b**2)

    ra0_hp, dec0_hp = 13.0, -30.0
    offset = rotate_covariances_to_healpix_frame(det.copy(), ra0_hp, dec0_hp)
    assert not np.isclose(offset["BEST_RA_ERR"][0], 0.2)

    # Independent M = J_healpix @ inv(J_gpr) cross-check.
    ra, dec = det["BEST_RA"], det["BEST_DEC"]
    j_hp = np.array(gnomonicJacobian(ra, dec, ra0_hp, dec0_hp)).reshape(2, 2)
    j_gpr = np.array(
        gnomonicJacobian(ra, dec, det["GPR_RA0"], det["GPR_DEC0"])
    ).reshape(2, 2)
    m = j_hp @ np.linalg.inv(j_gpr)
    cov_before = np.array([[0.2**2, gpr_cov_before], [gpr_cov_before, 0.1**2]])
    cov_after = m @ cov_before @ m.T
    assert np.isclose(offset["BEST_RA_ERR"][0] ** 2, cov_after[0, 0])
    assert np.isclose(offset["BEST_DEC_ERR"][0] ** 2, cov_after[1, 1])
    assert np.isclose(
        offset["BEST_RA_DEC_CORR"][0],
        cov_after[0, 1] / np.sqrt(cov_after[0, 0] * cov_after[1, 1]),
    )


def test_exclusion_region_mask():
    """Self-check: center masked, far regions skipped, RA wrap, large polar region."""
    region = {
        "ra": 13.722694016,
        "dec": -37.684213445,
        "major_arcmin": 20.89,
        "minor_arcmin": 13.49,
        "pa_deg": 114.0,
    }
    ra = np.array([region["ra"], region["ra"], region["ra"] + 5.0])
    dec = np.array([region["dec"], region["dec"] + 1.0, region["dec"]])
    keep = exclusion_region_mask(ra, dec, [region])
    assert list(keep) == [False, True, True], keep

    far = dict(region, ra=200.0, dec=10.0)
    assert list(exclusion_region_mask(ra, dec, [far, region])) == list(keep)
    wrap = dict(region, ra=0.05, dec=0.0, pa_deg=90.0)
    keep = exclusion_region_mask(np.array([359.95, 0.15, 1.0]), np.zeros(3), [wrap])
    assert list(keep) == [False, False, True], keep

    # 8-deg-radius circle near the pole: 7.8 deg due east is inside, 8.2 outside
    # (flat-sky gets this wrong); the antipode is kept.
    big = dict(ra=80.0, dec=-70.0, major_arcmin=960.0, minor_arcmin=960.0, pa_deg=0.0)
    d0 = np.radians(big["dec"])
    sep = np.radians(np.array([7.8, 8.2]))
    dec_e = np.arcsin(np.sin(d0) * np.cos(sep))
    ra_e = big["ra"] + np.degrees(np.arctan2(np.sin(sep) * np.cos(d0),
                                             np.cos(sep) - np.sin(d0) * np.sin(dec_e)))
    keep = exclusion_region_mask(np.append(ra_e, 260.0), np.append(np.degrees(dec_e), 70.0), [big])
    assert list(keep) == [False, True, True], keep


def test_exposure_radec_and_parallax_at_tangent_point():
    """Both exposure-table schemas; parallax factors at the tangent point."""
    fits_like = _table(EXPNUM=[1, 2], RA=[10.0, 20.0], DEC=[-30.0, -40.0])
    hdf5_like = _table(expnum=[1, 2], pole=[[10.0, -30.0], [20.0, -40.0]])
    for t in (fits_like, hdf5_like):
        e, r, d = exposure_radec(t)
        assert list(e) == [1, 2] and list(r) == [10.0, 20.0] and list(d) == [-30.0, -40.0]

    # Observatory along +x: zero shift at (0, 0); +1 in xi at (90, 0).
    par_tab = _table(expnum=[7, 3], obsicrs=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    px, pe = parallax_factors(par_tab, np.array([7, 7, 3]), 0.0, 0.0, 0.0, 0.0)
    assert np.allclose(px, [0.0, 0.0, 0.0]) and np.allclose(pe, [0.0, 0.0, -1.0])
    px, pe = parallax_factors(par_tab, np.array([7]), 90.0, 0.0, 0.0, 0.0)
    assert np.allclose(px, [1.0]) and np.allclose(pe, [0.0])


def test_parallax_factors_off_center():
    """Off-center factors match a finite parallax step through the projection."""
    # Off-center factors match a finite parallax step through the projection,
    # over many declinations and across RA = 0.
    rng = np.random.default_rng(0)
    n, h, ra0 = 200, 1e-6, 359.5
    exps = np.arange(n)
    for dec0 in (0.0, 30.0, -30.0, -60.0, -75.0, -85.0, 85.0):
        xi, eta = rng.uniform(-1.1, 1.1, (2, n))
        obs = rng.normal(size=(n, 3))
        obs /= np.linalg.norm(obs, axis=1, keepdims=True)
        tab = _table(expnum=exps, obsicrs=obs)
        px, pe = parallax_factors(tab, exps, ra0, dec0, xi, eta)

        ra, dec = np.radians(gnomonic_plate2sky(xi, eta, ra0, dec0))
        s = np.stack([np.cos(ra) * np.cos(dec), np.sin(ra) * np.cos(dec), np.sin(dec)], axis=1)

        def shifted(parallax):
            v = s - parallax * obs
            r = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
            d = np.degrees(np.arcsin(v[:, 2] / np.linalg.norm(v, axis=1)))
            return np.stack(projectGnomonic(r, d, np.zeros(n), np.zeros(n), ra0, dec0)[:2], 1)

        truth = np.radians(shifted(h) - shifted(-h)) / (2 * h)
        assert np.allclose(px, truth[:, 0], rtol=0, atol=1e-6), dec0
        assert np.allclose(pe, truth[:, 1], rtol=0, atol=1e-6), dec0
        center_px, _ = parallax_factors(tab, exps, ra0, dec0, 0.0, 0.0)
        assert np.abs(px - center_px).max() > 1e-3, dec0  # off-center matters

        # (Nstar, 1) inputs give the (Nstar, Nexp) grid the fakes use.
        grid, _ = parallax_factors(tab, exps, ra0, dec0, xi[:3, None], eta[:3, None])
        assert grid.shape == (3, n)
        assert np.isclose(grid[1, 1], px[1])
