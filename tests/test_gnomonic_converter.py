"""Tests for highpm.gnomonic_converter."""

import numpy as np

from highpm.gnomonic_converter import gnomonic_plate2sky, projectGnomonic


def test_plate2sky_roundtrip():
    """Self-check: sky -> plate -> sky returns the input to well under a
    microarcsec, with RA in [0, 360), across declinations (including across
    the pole) and the RA=0 wrap. Run with `python -m highpm.gnomonic_converter`.
    """
    rng = np.random.default_rng(0)
    ra0 = 359.5
    for dec0 in (0.0, 30.0, -30.0, -60.0, -75.0, -85.0, -89.5, 89.5):
        # Random directions within ~1.5 deg of the tangent point, as unit vectors
        # so that fields containing the pole are sampled properly.
        x, y = np.radians(rng.uniform(-1.1, 1.1, (2, 2000)))
        r0, d0 = np.radians(ra0), np.radians(dec0)
        e_xi = np.array([-np.sin(r0), np.cos(r0), 0.0])
        e_eta = np.array([-np.cos(r0) * np.sin(d0), -np.sin(r0) * np.sin(d0), np.cos(d0)])
        e_r = np.array([np.cos(r0) * np.cos(d0), np.sin(r0) * np.cos(d0), np.sin(d0)])
        v = e_r + x[:, None] * e_xi + y[:, None] * e_eta
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        ra = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360.0
        dec = np.degrees(np.arcsin(v[:, 2]))

        zeros = np.zeros_like(ra)
        xi, eta, *_ = projectGnomonic(ra, dec, zeros, zeros, ra0, dec0)
        ra_back, dec_back = gnomonic_plate2sky(xi, eta, ra0, dec0)
        assert np.all((ra_back >= 0.0) & (ra_back < 360.0)), dec0
        dra = ((ra_back - ra + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec))
        assert np.max(np.hypot(dra, dec_back - dec)) * 3.6e6 < 1e-3, dec0

    # The tangent point itself maps back cleanly (no 0/0).
    ra_back, dec_back = gnomonic_plate2sky(np.array([0.0]), np.array([0.0]), 359.5, -30.0)
    assert np.allclose([ra_back[0], dec_back[0]], [359.5, -30.0])
