"""Tests for highpm.fits_writer."""

import os
import tempfile

import fitsio
import numpy as np

from highpm.fits_writer import insert_movers, tangent_pm_to_radec
from highpm.gnomonic_converter import projectGnomonic


def test_tangent_pm_to_radec():
    """Self-check across declinations, including both poles' neighborhoods and
    the RA=0 wrap. The truth is finite-difference motion on the sky through
    projectGnomonic, independent of jacobianGnomonic. Run with
    `python -m highpm.fits_writer`.
    """
    rng = np.random.default_rng(0)
    n, h, ra0 = 500, 1e-5, 359.5
    for dec0 in (0.0, 30.0, -30.0, -60.0, -75.0, -85.0, 85.0):
        dec = dec0 + rng.uniform(-1.1, 1.1, n)
        cosd = np.cos(np.radians(dec))
        ra = (ra0 + rng.uniform(-1.1, 1.1, n) / cosd) % 360.0

        def project(dra_star, ddec):
            z = np.zeros(n)
            uv = projectGnomonic(ra + dra_star / cosd, dec + ddec, z, z, ra0, dec0)
            return np.stack(uv[:2], axis=-1)

        xieta = project(0.0, 0.0)
        jac = np.stack(
            [project(h, 0.0) - project(-h, 0.0), project(0.0, h) - project(0.0, -h)], axis=-1
        ) / (2 * h)

        # A star moving with known (pmra*, pmdec), in arcsec/yr, must come back.
        pm_true = rng.uniform(-5.0, 5.0, (n, 2))
        pm_xy = np.einsum("nab,nb->na", jac, pm_true)
        a = rng.normal(size=(n, 5, 5))
        cov = a @ a.transpose(0, 2, 1) + np.eye(5)
        pm, rotated = tangent_pm_to_radec(xieta[:, 0], xieta[:, 1], pm_xy, cov, dec0)
        assert np.allclose(pm, pm_true, rtol=0, atol=1e-6), dec0
        assert np.abs(pm - pm_xy).max() > 1e-4, dec0  # the rotation isn't a no-op

        t = np.tile(np.eye(5), (n, 1, 1))
        t[:, 2:4, 2:4] = np.linalg.inv(jac)
        expected = t @ cov @ t.transpose(0, 2, 1)
        assert np.allclose(rotated, expected, rtol=0, atol=1e-6), dec0

        # insert_movers wires the rotated values to the right output columns.
        pm_arr = np.empty((n, 14), dtype=object)
        pm_arr[:, [2, 3, 4, 5, 8, 9, 10, 11, 12, 13]] = 0.0
        for i in range(n):
            pm_arr[i, 0] = np.r_[xieta[i] * 3600.0, pm_xy[i], 1.0]
            pm_arr[i, 1] = np.linalg.inv(cov[i])
        with tempfile.TemporaryDirectory() as d, fitsio.FITS(os.path.join(d, "t.fits"), "rw") as f:
            tbl = insert_movers(pm_arr, f, "fast", {"ra0": ra0, "dec0": dec0})
        assert np.allclose(tbl["pmra"], 1000 * pm_true[:, 0], rtol=0, atol=1e-3), dec0
        assert np.allclose(tbl["pmdec"], 1000 * pm_true[:, 1], rtol=0, atol=1e-3), dec0
        assert np.allclose(tbl["pmxi"], 1000 * pm_xy[:, 0], rtol=0, atol=1e-3), dec0
        assert np.allclose(tbl["pmeta"], 1000 * pm_xy[:, 1], rtol=0, atol=1e-3), dec0
        assert np.allclose(tbl["c_vxvx"], expected[:, 2, 2], rtol=0, atol=1e-6), dec0
        assert np.allclose(tbl["c_xvy"], expected[:, 0, 3], rtol=0, atol=1e-6), dec0
        assert np.allclose(tbl["c_xx"], cov[:, 0, 0], rtol=0, atol=1e-6), dec0
