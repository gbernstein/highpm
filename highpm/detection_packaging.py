"""Helpers for scripts/detectionPacking.py: gather per-exposure detections into
one healpixel catalog in the healpixel's own gnomonic (xi, eta) frame."""

import os

import fitsio
import healpy as hp
import numpy as np
import numpy.lib.recfunctions as rfn
import yaml
from astropy.table import Table

from highpm.gnomonic_converter import gnomonicJacobian


def parallax_factors(tab, expnum, ra0, dec0):
    """Parallax factors about a tangent point.

    Minus the observatory ICRS position projected onto the (xi, eta) basis at
    (ra0, dec0); same convention as position_correction.sky2bestSky.

    Parameters
    ----------
    tab : astropy.table.Table
        Exposure table with 'expnum' and 'obsicrs' (AU, 3-vector).
    expnum : array of int
        Per-detection exposure number; every value must be in `tab`.
    ra0, dec0 : float
        Tangent point, deg.

    Returns
    -------
    par_xi, par_eta : np.ndarray
        Per-detection parallax factors, AU.
    """
    col = {c.lower(): c for c in tab.colnames}
    tab_expnum = np.array(tab[col["expnum"]], dtype="i8")
    obs = np.array(tab[col["obsicrs"]], dtype="f8")  # (N, 3)
    order = np.argsort(tab_expnum)
    idx = order[np.searchsorted(tab_expnum, expnum, sorter=order)]
    assert np.all(tab_expnum[idx] == expnum), "detection EXPNUM missing from exposure table"
    ra0, dec0 = np.radians(ra0), np.radians(dec0)
    e_xi = np.array([-np.sin(ra0), np.cos(ra0), 0.0])
    e_eta = np.array(
        [-np.cos(ra0) * np.sin(dec0), -np.sin(ra0) * np.sin(dec0), np.cos(dec0)]
    )
    return -obs[idx] @ e_xi, -obs[idx] @ e_eta


def concatenate_detections(detection_files, row_filter=None):
    """Read and stack per-exposure detection files.

    Adds EXPNUM (from the filename) and GPR_RA0/GPR_DEC0 (the GPR tangent
    point, from the header) to every row.

    Parameters
    ----------
    detection_files : list of str
        position_corrected_<EXPNUM>.fits files.
    row_filter : callable, optional
        data -> bool mask, applied per file so cut rows are never held in memory.

    Returns
    -------
    detections : np.ndarray
        Structured array; empty if nothing survives.
    """
    all_detections = []
    for file in detection_files:
        data = fitsio.read(file, ext=1)
        header = fitsio.read_header(file, ext=1)
        if row_filter is not None:
            data = data[row_filter(data)]
            if len(data) == 0:
                continue
        expnum = int(os.path.basename(file).split(".")[0][-8:])
        data = rfn.append_fields(
            base=data,
            names=["EXPNUM", "GPR_RA0", "GPR_DEC0"],
            data=[
                np.full(len(data), expnum, dtype="i8"),
                np.full(len(data), header["RA0"], dtype="f8"),
                np.full(len(data), header["DEC0"], dtype="f8"),
            ],
            dtypes=[np.dtype("i8"), np.dtype("f8"), np.dtype("f8")],
            usemask=False,
            asrecarray=True,
        )
        all_detections.append(data)

    if not all_detections:
        return np.array([])

    # Assumes every file has the same columns (see detectionPacking.py Notes).
    return np.concatenate(all_detections)


def rotate_covariances_to_healpix_frame(detections, ra0, dec0):
    """Total per-detection covariance in the healpixel's (xi, eta) frame.

    Sums the GPR covariance (BEST_*_ERR/CORR, in the GPR frame tangent at
    GPR_RA0/GPR_DEC0) and the SExtractor ERR*WIN ellipse (local East/North),
    both rotated with exact gnomonic Jacobians. Overwrites BEST_RA_ERR,
    BEST_DEC_ERR (arcsec) and BEST_RA_DEC_CORR; drops GPR_RA0, GPR_DEC0 and
    the ERR*WIN columns; removes rows whose result is not finite and positive.

    Parameters
    ----------
    detections : np.ndarray
        Output of concatenate_detections.
    ra0, dec0 : float
        Healpixel center, deg.

    Returns
    -------
    detections : np.ndarray
    """
    ra = detections["BEST_RA"]
    dec = detections["BEST_DEC"]

    dxi_dra, dxi_ddec, deta_dra, deta_ddec = gnomonicJacobian(ra, dec, ra0, dec0)

    # ERR*WIN ellipse (a, b, PA) -> East/North covariance, arcsec**2.
    degree = 3600.0  # in arcsec
    a = detections["ERRAWIN_WORLD"] * degree
    b = detections["ERRBWIN_WORLD"] * degree
    pa = np.radians(detections["ERRTHETAWIN_J2000"])
    ee = a * a - b * b
    exx = (a * a + b * b + ee * np.cos(pa)) / 2.0
    eyy = (a * a + b * b - ee * np.cos(pa)) / 2.0
    exy = ee * np.sin(pa) / 2.0

    # East/North -> healpixel (xi, eta); East = cos(dec) dRA.
    cosdec = np.cos(np.radians(dec))
    j00, j01 = dxi_dra / cosdec, dxi_ddec
    j10, j11 = deta_dra / cosdec, deta_ddec

    err_xx = j00 * j00 * exx + 2 * j00 * j01 * exy + j01 * j01 * eyy
    err_yy = j10 * j10 * exx + 2 * j10 * j11 * exy + j11 * j11 * eyy
    err_xy = j00 * j10 * exx + (j00 * j11 + j01 * j10) * exy + j01 * j11 * eyy

    # GPR (xi, eta) -> healpixel (xi, eta): M = J_healpix @ inv(J_gpr).
    gxi_dra, gxi_ddec, geta_dra, geta_ddec = gnomonicJacobian(
        ra, dec, detections["GPR_RA0"], detections["GPR_DEC0"]
    )
    det_gpr = gxi_dra * geta_ddec - gxi_ddec * geta_dra
    inv00, inv01 = geta_ddec / det_gpr, -gxi_ddec / det_gpr
    inv10, inv11 = -geta_dra / det_gpr, gxi_dra / det_gpr

    m00 = dxi_dra * inv00 + dxi_ddec * inv10
    m01 = dxi_dra * inv01 + dxi_ddec * inv11
    m10 = deta_dra * inv00 + deta_ddec * inv10
    m11 = deta_dra * inv01 + deta_ddec * inv11

    # Stored as (err, err, corr); rotate the raw covariance.
    cxx = detections["BEST_RA_ERR"] ** 2
    cyy = detections["BEST_DEC_ERR"] ** 2
    cxy = detections["BEST_RA_DEC_CORR"] * detections["BEST_RA_ERR"] * detections["BEST_DEC_ERR"]

    gpr_xx = m00 * m00 * cxx + 2 * m00 * m01 * cxy + m01 * m01 * cyy
    gpr_yy = m10 * m10 * cxx + 2 * m10 * m11 * cxy + m11 * m11 * cyy
    gpr_xy = m00 * m10 * cxx + (m00 * m11 + m01 * m10) * cxy + m01 * m11 * cyy

    total_xx = err_xx + gpr_xx
    total_yy = err_yy + gpr_yy
    total_xy = err_xy + gpr_xy

    detections["BEST_RA_ERR"] = np.sqrt(total_xx)
    detections["BEST_DEC_ERR"] = np.sqrt(total_yy)
    detections["BEST_RA_DEC_CORR"] = total_xy / np.sqrt(total_xx * total_yy)

    detections = rfn.drop_fields(
        detections,
        ["GPR_RA0", "GPR_DEC0", "ERRAWIN_WORLD", "ERRBWIN_WORLD", "ERRTHETAWIN_J2000"],
    )

    # Re-check errors: a singular GPR Jacobian or NaN GPR_RA0 (failed GPR fit)
    # can turn a valid input row into 0/nan/inf here.
    row_ok = (
        np.isfinite(detections["BEST_RA_ERR"])
        & np.isfinite(detections["BEST_DEC_ERR"])
        & np.isfinite(detections["BEST_RA_DEC_CORR"])
        & (detections["BEST_RA_ERR"] > 0.0)
        & (detections["BEST_DEC_ERR"] > 0.0)
    )
    return detections[row_ok]


def healpix_membership_mask(ra, dec, ipix, nside=32, subside=16):
    """Mask of points in healpixel `ipix` or its border.

    The border is one ring of nside*subside sub-pixels (~6.9' at the
    defaults), so neighbouring healpixels overlap.

    Parameters
    ----------
    ra, dec : array of float
        Deg.
    ipix : int
        RING-ordered healpixel at `nside`.
    nside, subside : int
        Healpixel resolution and sub-pixel subdivision factor.

    Returns
    -------
    mask : np.ndarray of bool
    """
    fine = nside * subside
    # Children of ipix are contiguous in NESTED ordering: parent*ratio^2 + offset.
    ratio2 = subside * subside
    parent_nest = int(hp.ring2nest(nside, ipix))
    ipix_sub = hp.nest2ring(fine, parent_nest * ratio2 + np.arange(ratio2, dtype=np.int64))

    neigh = hp.get_all_neighbours(fine, ipix_sub)  # (8, len(ipix_sub)), -1 padded
    good_subpix = np.unique(np.concatenate([ipix_sub, neigh[neigh >= 0].ravel()]))

    detections_ipix = hp.ang2pix(fine, np.radians(90.0 - dec), np.radians(ra))

    return np.isin(detections_ipix, good_subpix)


def load_exclusion_regions(filename):
    """Read exclusion ellipses from YAML (see config/exclusion_regions.yaml).

    Parameters
    ----------
    filename : str
        List of regions with 'ra', 'dec' (deg), 'major_arcmin', 'minor_arcmin'
        (full axes) and 'pa_deg' (major axis, East of North).

    Returns
    -------
    regions : list of dict
    """
    with open(filename, "r") as f:
        regions = yaml.safe_load(f)
    return regions or []


def exclusion_region_mask(ra, dec, regions):
    """Mask, True outside every exclusion ellipse.

    Flat-sky test about each region's center; fine at tens-of-arcmin scales.

    Parameters
    ----------
    ra, dec : array of float
        Deg.
    regions : list of dict
        From load_exclusion_regions.

    Returns
    -------
    keep : np.ndarray of bool
    """
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    keep = np.ones(ra.shape, dtype=bool)

    for region in regions:
        r_ra, r_dec = region["ra"], region["dec"]

        east = (ra - r_ra) * np.cos(np.radians(r_dec))
        north = dec - r_dec

        pa = np.radians(region["pa_deg"])
        along_major = north * np.cos(pa) + east * np.sin(pa)
        along_minor = -north * np.sin(pa) + east * np.cos(pa)

        a = region["major_arcmin"] / 60.0 / 2.0
        b = region["minor_arcmin"] / 60.0 / 2.0

        keep &= (along_major / a) ** 2 + (along_minor / b) ** 2 > 1.0

    return keep


def get_healpix_center(ipix, nside=32):
    """(ra, dec) of a RING healpixel's center, deg."""
    theta, phi = hp.pix2ang(nside, ipix)
    ra_center = np.degrees(phi)
    dec_center = 90.0 - np.degrees(theta)
    return ra_center, dec_center


def exposure_radec(tab):
    """Exposure numbers and pointings from a pixmappy exposure table.

    Parameters
    ----------
    tab : astropy.table.Table
        Needs 'expnum' and either 'ra'/'dec' (old y6a1 FITS) or
        'pole' = [ra, dec] (pixmappy v2 HDF5). Case-insensitive.

    Returns
    -------
    expnum : np.ndarray of int64
    ra, dec : np.ndarray of float64
        Deg.
    """
    col = {c.lower(): c for c in tab.colnames}
    expnum = np.array(tab[col["expnum"]], dtype="i8")
    if "ra" in col and "dec" in col:
        ra = np.array(tab[col["ra"]], dtype="f8")
        dec = np.array(tab[col["dec"]], dtype="f8")
    else:
        pole = np.array(tab[col["pole"]], dtype="f8")  # (N, 2) = [ra, dec] deg
        ra, dec = pole[:, 0], pole[:, 1]
    return expnum, ra, dec


def load_exposure_radec(path):
    """exposure_radec on a table read from `path` (FITS or HDF5)."""
    return exposure_radec(Table.read(path))


def get_exposures_near_healpix(ipix, ra, dec, expnums, nside=32):
    """Exposures pointed inside healpixel `ipix` or one of its 8 neighbours.

    Parameters
    ----------
    ipix : int
        RING healpixel.
    ra, dec : array of float
        Exposure pointings, deg.
    expnums : array of int
    nside : int

    Returns
    -------
    expnums : np.ndarray
        Unique matching exposure numbers.
    """
    theta = np.radians(90.0 - dec)
    phi = np.radians(ra)

    pixel_id = hp.ang2pix(nside, theta, phi)

    neighbors = hp.get_all_neighbours(nside, ipix)
    valid_neighbors = neighbors[neighbors >= 0]

    valid_pixels = np.append(valid_neighbors, ipix)

    mask = np.isin(pixel_id, valid_pixels)

    return np.unique(expnums[mask])


def _demo_rotate_covariances_to_healpix_frame():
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

    det_with_ellipse = det.copy()
    det_with_ellipse["ERRAWIN_WORLD"] = 0.3 / 3600.0
    det_with_ellipse["ERRBWIN_WORLD"] = 0.15 / 3600.0
    with_ellipse = rotate_covariances_to_healpix_frame(det_with_ellipse, 10.0, -30.0)
    total_xx = 0.2**2 + 0.3**2
    total_yy = 0.1**2 + 0.15**2
    assert np.isclose(with_ellipse["BEST_RA_ERR"][0] ** 2, total_xx)
    assert np.isclose(with_ellipse["BEST_DEC_ERR"][0] ** 2, total_yy)
    # PA = 0 ellipse has no off-diagonal; only the GPR term contributes.
    assert np.isclose(
        with_ellipse["BEST_RA_DEC_CORR"][0], gpr_cov_before / np.sqrt(total_xx * total_yy)
    )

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
    print("rotate_covariances_to_healpix_frame self-check passed")


def _demo_exclusion_region_mask():
    """Self-check: region center masked, points outside kept."""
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
    print("exclusion_region_mask self-check passed")


if __name__ == "__main__":
    _demo_rotate_covariances_to_healpix_frame()
    _demo_exclusion_region_mask()
