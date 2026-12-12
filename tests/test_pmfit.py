"""Tests for highpm.pmfit."""

import numpy as np

from highpm.pmfit import err2cov, fit5d, singleFit
from highpm.utils import MJD_REF_DEFAULT


def test_err2cov():
    """Self-check: err2cov reads back BEST_RA_ERR/BEST_DEC_ERR/BEST_RA_DEC_CORR
    and converts the correlation coefficient to a covariance, (var_xx, var_yy,
    corr * err_ra * err_dec). The actual ellipse-rotation and
    covariance-summing math lives in
    highpm.detection_packaging.rotate_covariances_to_healpix_frame now."""
    temp_cat = {
        "BEST_RA_ERR": np.array([2.0]),
        "BEST_DEC_ERR": np.array([1.0]),
        "BEST_RA_DEC_CORR": np.array([0.15]),
    }
    cov_xy = err2cov(temp_cat)
    assert np.isclose(cov_xy[0, 0], 4.0)
    assert np.isclose(cov_xy[0, 1], 1.0)
    assert np.isclose(cov_xy[0, 2], 0.3)  # 0.15 * 2.0 * 1.0


def test_extreme_color():
    """Self-check: a star listed at an extreme color that is wrong by 0.4 mag
    recovers its true PM and color through the 6-parameter fit; at an ordinary
    color, or with zero derivatives, the 5-parameter fit is untouched."""
    rng = np.random.default_rng(1)
    n, pm_true, c_true = 60, np.array([0.05, -0.03]), 3.9
    t = np.linspace(-3.0, 3.0, n)
    names = ["XI", "ETA", "MJD", "PAR_XI", "PAR_ETA", "BEST_RA_ERR", "BEST_DEC_ERR",
             "BEST_RA_DEC_CORR", "COLOR", "DXI_DCOLOR", "DETA_DCOLOR"]
    cat = np.zeros(n, dtype=[(k, "f8") for k in names]
                   + [("EXPNUM", "i8"), ("COLOR_SOURCE", "i1"), ("BAND", "U1")])
    cat["MJD"] = MJD_REF_DEFAULT + t * 365.2425
    cat["EXPNUM"], cat["BAND"] = np.arange(n), "g"
    cat["PAR_XI"], cat["PAR_ETA"] = np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)
    cat["BEST_RA_ERR"] = cat["BEST_DEC_ERR"] = 1e-3
    # arcsec/mag, trending with time so that a wrong color biases the PM
    d = np.column_stack([0.004 * t, -0.003 * t]) + rng.normal(0, 0.01, (n, 2))
    cat["DXI_DCOLOR"], cat["DETA_DCOLOR"] = d.T / 3600.0

    def fit(listed, offset, **kw):
        c = cat.copy()
        c["COLOR"] = listed
        c["COLOR"][:3], c["COLOR_SOURCE"][:3] = 0.61, -1
        pos = np.outer(t, pm_true) + d * (c["COLOR"] - (listed + offset))[:, None]
        c["XI"], c["ETA"] = pos.T / 3600.0
        return c, fit5d(np.arange(n), c, parallax_prior=0.15, color_prior=3.0,
                        chisqClip=1e9, reducedChisqMax=1e9, **kw)

    _, out = fit(3.5, c_true - 3.5)
    assert np.allclose(out[0][2:4], pm_true, atol=1e-5), out[0]
    assert np.isclose(out[8], c_true, atol=1e-2) and out[9] > 0, out[8:10]
    assert out[4] == 2 * n - 6
    _, five = fit(3.5, c_true - 3.5, color_fit_range=(-99, 99))
    assert np.abs(five[0][2:4] - pm_true).max() > 1e-3  # the term matters
    _, mid = fit(1.5, 0.0)
    assert mid[8] == 1.5 and mid[9] == 0.0 and mid[4] == 2 * n - 5
    cat["DXI_DCOLOR"] = cat["DETA_DCOLOR"] = 0.0
    _, zero = fit(3.5, 0.0)
    assert zero[8] == 3.5 and zero[9] == 0.0 and zero[4] == 2 * n - 5


def test_parallax_bounds():
    """Self-check: flat parallax bounds give the free fit inside the interval
    and the exact constrained minimum (a fit with parallax fixed at the bound)
    outside it; a 0.15" Gaussian prior visibly biases a 0.8" parallax."""
    rng = np.random.default_rng(2)
    n = 40
    t = np.sort(rng.uniform(-4, 4, n))
    par = np.column_stack([np.sin(2 * np.pi * t), 0.4 * np.cos(2 * np.pi * t)])
    cov = np.tile([1e-4, 1e-4, 0.0], (n, 1))

    def xy_for(plx):
        return (np.array([1.0, -2.0]) + np.outer(t, [3.0, -5.0]) + plx * par
                + rng.normal(0, 0.01, (n, 2)))

    xy = xy_for(0.8)
    free = singleFit(xy, cov, t, par)[0]
    bounded = singleFit(xy, cov, t, par, parallax_bounds=(0.0, 1.0))[0]
    assert np.allclose(free, bounded) and abs(free[4] - 0.8) < 0.02, free

    for plx_true, bound in ((1.4, 1.0), (-0.3, 0.0)):
        xy = xy_for(plx_true)
        got = singleFit(xy, cov, t, par, parallax_bounds=(0.0, 1.0))[0]
        # Reference: fit the other 4 parameters with parallax held at the bound.
        ref = singleFit(xy - bound * par, cov, t, par, parallax_prior=1e-9)[0]
        assert got[4] == bound and np.allclose(got[:4], ref[:4], atol=1e-8), (got, ref)
