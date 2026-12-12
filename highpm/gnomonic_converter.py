"""
Convert gnomonic projection plate coordinates to sky coordinates (RA, Dec).
"""

import numpy as np


def gnomonic_plate2sky(xi, eta, ra0, dec0):
    """Convert gnomonic projection plate coordinates to sky coordinates
    (RA, Dec).

    Parameters
    ----------
    xi : float or array-like
        Gnomonic projection x-coordinate(s) in degrees.
    eta : float or array-like
        Gnomonic projection y-coordinate(s) in degrees.
    ra0 : float
        Right ascension of the projection center in degrees.
    dec0 : float
        Declination of the projection center in degrees.
    Returns
    -------
    ra : float or ndarray
        Right ascension(s) corresponding to the input plate coordinates, in
        degrees.
    dec : float or ndarray
        Declination(s) corresponding to the input plate coordinates, in
        degrees.
    Notes
    -----
    This function assumes small-angle approximations are not used and works for
    general positions on the sky. The input coordinates can be scalars or
    arrays.
    """

    xi_rad = np.radians(xi)
    eta_rad = np.radians(eta)
    sin_d0 = np.sin(np.radians(dec0))
    cos_d0 = np.cos(np.radians(dec0))

    # arctan2 keeps the right branch for points across the pole; % 360 keeps RA
    # in [0, 360) for fields straddling RA=0.
    ra = (ra0 + np.degrees(np.arctan2(xi_rad, cos_d0 - eta_rad * sin_d0))) % 360.0
    dec = np.degrees(
        np.arcsin((sin_d0 + eta_rad * cos_d0) / np.sqrt(1.0 + xi_rad**2 + eta_rad**2))
    )

    return ra, dec


def projectGnomonic(ra, dec, delta_ra, delta_dec, ra0, dec0):
    deg2rad = np.pi / 180.0

    # Convert reference point and coordinates to radians
    ra0_rad = ra0 * deg2rad
    dec0_rad = dec0 * deg2rad
    ra_rad = np.asarray(ra) * deg2rad
    dec_rad = np.asarray(dec) * deg2rad

    # Convert direction vectors to radians
    delta_ra_rad = np.asarray(delta_ra) * deg2rad
    delta_dec_rad = np.asarray(delta_dec) * deg2rad

    # Angular differences
    dra = ra_rad - ra0_rad

    # Trigonometric terms
    sin_dra = np.sin(dra)
    cos_dra = np.cos(dra)
    sin_d0 = np.sin(dec0_rad)
    cos_d0 = np.cos(dec0_rad)
    sin_d = np.sin(dec_rad)
    cos_d = np.cos(dec_rad)

    # Denominator D
    D = sin_d0 * sin_d + cos_d0 * cos_d * cos_dra
    valid = D > 0

    # Initialize outputs with NaNs
    x = np.full_like(ra, np.nan)
    y = np.full_like(ra, np.nan)
    dx_proj = np.full_like(ra, np.nan)
    dy_proj = np.full_like(ra, np.nan)

    if not np.any(valid):
        return x, y, dx_proj, dy_proj

    # Compute x, y for valid points
    num_x = cos_d[valid] * sin_dra[valid]
    num_y = cos_d0 * sin_d[valid] - sin_d0 * cos_d[valid] * cos_dra[valid]
    D_valid = D[valid]
    x_valid = num_x / D_valid
    y_valid = num_y / D_valid

    # Partial derivatives (Jacobian components)
    term1 = sin_d0 * cos_d[valid] - cos_d0 * sin_d[valid] * cos_dra[valid]
    term2 = cos_d0 * cos_d[valid] + sin_d0 * sin_d[valid] * cos_dra[valid]

    dx_dra = (
        cos_d[valid]
        * (cos_dra[valid] * D_valid + cos_d0 * cos_d[valid] * sin_dra[valid] ** 2)
    ) / (D_valid**2)
    dx_ddec = (-sin_d[valid] * sin_dra[valid] * D_valid - num_x * term1) / (D_valid**2)

    dy_dra = (
        sin_d0 * cos_d[valid] * sin_dra[valid] * D_valid
        + num_y * cos_d0 * cos_d[valid] * sin_dra[valid]
    ) / (D_valid**2)
    dy_ddec = (term2 * D_valid - num_y * term1) / (D_valid**2)

    # Project direction vectors using Jacobian
    delta_ra_rad_valid = delta_ra_rad[valid]
    delta_dec_rad_valid = delta_dec_rad[valid]

    dx_valid = dx_dra * delta_ra_rad_valid + dx_ddec * delta_dec_rad_valid
    dy_valid = dy_dra * delta_ra_rad_valid + dy_ddec * delta_dec_rad_valid

    # Assign results for valid points
    x[valid] = x_valid
    y[valid] = y_valid
    dx_proj[valid] = dx_valid
    dy_proj[valid] = dy_valid

    return np.degrees(x), np.degrees(y), np.degrees(dx_proj), np.degrees(dy_proj)


def gnomonicJacobian(ra, dec, ra0, dec0):
    """Local Jacobian d(xi, eta)/d(RA, Dec) of the gnomonic projection at
    (ra, dec) relative to tangent point (ra0, dec0), in degree/degree units.

    Reuses projectGnomonic's own direction-vector projection (the same path
    it uses for color-derivative propagation) with unit RA/Dec offsets, so
    the Jacobian is exact rather than a finite-difference approximation.

    Returns
    -------
    dxi_dra, dxi_ddec, deta_dra, deta_ddec : ndarray
        Jacobian components, each with the same shape as `ra`.
    """
    ra = np.asarray(ra, dtype=float)
    ones = np.ones_like(ra)
    zeros = np.zeros_like(ra)
    _, _, dxi_dra, deta_dra = projectGnomonic(ra, dec, ones, zeros, ra0, dec0)
    _, _, dxi_ddec, deta_ddec = projectGnomonic(ra, dec, zeros, ones, ra0, dec0)
    return dxi_dra, dxi_ddec, deta_dra, deta_ddec


def jacobianGnomonic(uv, dec0):
    """Return the jacobian derivative matrix of gnomonic (u,v) w.r.t.
    (RA*cos(dec), dec), with both quantities in degrees.

    Arguments:
    `uv`: (N,2) array of equatorially aligned gnomonic coords, in degrees.
    `dec0`: declination of the center of gnomonic projection, in degrees.
    Returns: (N,2,2) array giving d(u,v)/d(RA*cos(dec),dec) at each input
    location.
    """
    deg2rad = np.pi / 180.0
    cd = np.cos(dec0 * deg2rad)
    sd = np.sin(dec0 * deg2rad)
    u = uv[:, 0] * deg2rad
    v = uv[:, 1] * deg2rad

    P = cd - v * sd
    S = sd + v * cd
    Q = np.sqrt(u * u + P * P)
    out = np.zeros((uv.shape[0], 2, 2), dtype=float)
    # du/dRA
    out[:, 0, 0] = (1 + u * u) * cd - v * sd
    # dv/dRA
    out[:, 1, 0] = u * S
    # Get 1/cos(dec) term
    tmp = 1 + u * u + v * v
    invcos = np.sqrt(tmp) / Q
    out[:, :, 0] *= invcos[:, np.newaxis]

    # du/ddec
    out[:, 0, 1] = -tmp * u * sd / Q
    # dv/ddec
    out[:, 1, 1] = tmp * P / Q

    return out
