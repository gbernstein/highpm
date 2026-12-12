"""
This module provides functionality to write proper motion fit results and
detection information to FITS files. It includes the `output_fits` function,
which processes the fit results and writes them to structured FITS tables.
It is specifically designed for the 'fit5d' type of results, which includes
proper motion and parallax data, along with associated metadata for each
source.
"""

import os
import re

import fitsio
import numpy as np

from ._version import __version__
from .gnomonic_converter import gnomonic_plate2sky, jacobianGnomonic


def insert_header(file, config, mtype):
    new_config = {}
    for key in config:
        if not isinstance(config[key], dict):
            new_config[key] = config[key]
        elif key == "fitting":
            for subkey in config[key]:
                new_config[f"{key}.{subkey}"] = config[key][subkey]

    new_config["version"] = __version__

    file[0].write_keys(new_config)

    file[mtype + "_movers"].write_keys(config[re.sub(r"\d+$", "", mtype)])
    return


def tangent_pm_to_radec(xi, eta, pm_xy, cov, dec0):
    """Rotate fitted tangent-plane proper motions into the local
    (RA*cos(dec), Dec) basis at each star.

    xi, eta are in degrees about a tangent point at declination dec0. pm_xy is
    (N, 2) and cov is (N, 5, 5) in (xi, eta, pm_xi, pm_eta, parallax) order;
    units are preserved. Only the proper-motion axes change, so position
    covariances stay in (xi, eta), matching the xi/eta columns.
    """
    jinv = np.linalg.inv(jacobianGnomonic(np.column_stack((xi, eta)), dec0))
    pm = np.einsum("nab,nb->na", jinv, pm_xy)
    t = np.tile(np.eye(5), (len(jinv), 1, 1))
    t[:, 2:4, 2:4] = jinv
    return pm, t @ cov @ t.transpose(0, 2, 1)


def insert_movers(pm_arr, file, mtype, config):

    column_dtypes = [
        ("idx", "i4"),
        ("mtype", "S10"),
        ("xi", "f8"),
        ("eta", "f8"),
        ("ra", "f8"),
        ("dec", "f8"),
        ("pm", "f8"),
        ("pmra", "f8"),
        ("pmdec", "f8"),
        ("pmxi", "f8"),
        ("pmeta", "f8"),
        ("parallax", "f8"),
        ("chisqTotal", "f8"),
        ("dof", "i4"),
        ("nClip", "i4"),
        ("c_xx", "f8"),
        ("c_yy", "f8"),
        ("c_vxvx", "f8"),
        ("c_vyvy", "f8"),
        ("c_pipi", "f8"),
        ("c_xy", "f8"),
        ("c_xvx", "f8"),
        ("c_xvy", "f8"),
        ("c_xpi", "f8"),
        ("c_yvx", "f8"),
        ("c_yvy", "f8"),
        ("c_ypi", "f8"),
        ("c_vxvy", "f8"),
        ("c_vxpi", "f8"),
        ("c_vypi", "f8"),
        ("g_n", "i4"),
        ("r_n", "i4"),
        ("i_n", "i4"),
        ("z_n", "i4"),
        ("color", "f8"),
        ("color_err", "f8"),
    ]

    idx = range(len(pm_arr))
    ls_mtype = [mtype] * len(pm_arr)

    p_fits = np.vstack(pm_arr[:, 0])
    cov = np.linalg.inv(np.stack(pm_arr[:, 1]))

    xi = np.array(p_fits[:, 0]) / 3600.0
    eta = np.array(p_fits[:, 1]) / 3600.0

    # !!!!!!!!!!!!!!!! TEMPORARY FOR SCULPTOR ONLY !!!!!!!!!!!!!!!!!!!!!!!!
    # This is the center of the gnomonic projection for Sculptor
    ra0 = 15.1083
    dec0 = -33.7186
    # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

    ra0 = config["ra0"]
    dec0 = config["dec0"]
    print(f"Using user-specified projection center: RA={ra0}, Dec={dec0}")

    ra, dec = gnomonic_plate2sky(xi, eta, ra0, dec0)
    # pmra/pmdec and the c_v* columns are true sky-basis values; pmxi/pmeta keep
    # the fitted tangent-plane velocities for tracks predicted in (xi, eta).
    pmxi = 1000 * p_fits[:, 2]
    pmeta = 1000 * p_fits[:, 3]
    pm_radec, cov = tangent_pm_to_radec(xi, eta, p_fits[:, 2:4], cov, dec0)
    pmra = 1000 * pm_radec[:, 0]
    pmdec = 1000 * pm_radec[:, 1]
    pm = np.hypot(pmra, pmdec)
    parallax = p_fits[:, 4]

    c_xx = cov[:, 0, 0]
    c_yy = cov[:, 1, 1]
    c_vxvx = cov[:, 2, 2]
    c_vyvy = cov[:, 3, 3]
    c_pipi = cov[:, 4, 4]

    c_xy = cov[:, 0, 1]
    c_xvx = cov[:, 0, 2]
    c_xvy = cov[:, 0, 3]
    c_xpi = cov[:, 0, 4]

    c_yvx = cov[:, 1, 2]
    c_yvy = cov[:, 1, 3]
    c_ypi = cov[:, 1, 4]

    c_vxvy = cov[:, 2, 3]
    c_vxpi = cov[:, 2, 4]

    c_vypi = cov[:, 3, 4]

    chisqTotal = np.array(pm_arr[:, 2], dtype=np.float64)
    dof = np.array(pm_arr[:, 4], dtype=np.float64)
    nClip = np.array(pm_arr[:, 5], dtype=np.float64)
    members = pm_arr[:, 6]
    clipped = pm_arr[:, 7]

    color = np.array(pm_arr[:, 8], dtype=np.float64)
    color_err = np.array(pm_arr[:, 9], dtype=np.float64)

    g_n = np.array(pm_arr[:, 10], dtype=np.float64)
    r_n = np.array(pm_arr[:, 11], dtype=np.float64)
    i_n = np.array(pm_arr[:, 12], dtype=np.float64)
    z_n = np.array(pm_arr[:, 13], dtype=np.float64)

    data = [
        idx,
        ls_mtype,
        xi,
        eta,
        ra,
        dec,
        pm,
        pmra,
        pmdec,
        pmxi,
        pmeta,
        parallax,
        chisqTotal,
        dof,
        nClip,
        c_xx,
        c_yy,
        c_vxvx,
        c_vyvy,
        c_pipi,
        c_xy,
        c_xvx,
        c_xvy,
        c_xpi,
        c_yvx,
        c_yvy,
        c_ypi,
        c_vxvy,
        c_vxpi,
        c_vypi,
        g_n,
        r_n,
        i_n,
        z_n,
        color,
        color_err,
    ]

    tbl = np.zeros(len(idx), dtype=column_dtypes)

    for i, col in enumerate(column_dtypes):
        tbl[col[0]] = data[i]

    extnum = None
    if mtype + "_movers" in [file[i].get_extname() for i in range(len(file))]:
        extnum = np.argwhere(
            np.array([file[i].get_extname() for i in range(len(file))])
            == mtype + "_movers"
        )[0][0]
        print(f"Overwriting existing {mtype}_movers extension.")
        file[extnum].write(tbl)
        # fitsio's write() doesn't shrink an existing extension -- if the new
        # table has fewer rows, the old tail rows are silently left in place.
        file[extnum].resize(len(tbl))
    else:
        file.write_table(tbl, extname=mtype + "_movers")
    return tbl


def insert_detections(pm_arr, detections_idx, file, mtype):
    detection_column_dtypes = [
        ("idx", "i4"),
        ("detections", "i4"),
        ("clipped", "?"),
    ]

    members = pm_arr[:, 6]
    clipped = pm_arr[:, 7]

    # Build the whole detection table in one shot instead of a structured
    # np.array() per mover (was ~1 call/mover, the dominant serial cost).
    n_mem = np.fromiter((len(m) for m in members), int, len(pm_arr))
    n_clip = np.fromiter((len(c) for c in clipped), int, len(pm_arr))
    counts = n_mem + n_clip
    # Per mover, detections are ordered [members, clipped] (members flagged
    # False, clipped flagged clipped=True).
    detections = np.concatenate(
        [np.hstack((members[i], clipped[i])) for i in range(len(pm_arr))]
    ).astype(np.int64)
    within = np.arange(counts.sum()) - np.repeat(counts.cumsum() - counts, counts)

    detection_tbl = np.empty(counts.sum(), dtype=detection_column_dtypes)
    detection_tbl["idx"] = np.repeat(np.arange(len(pm_arr)), counts)
    detection_tbl["detections"] = detections_idx[detections]
    n_mem_rep = np.repeat(n_mem, counts)
    detection_tbl["clipped"] = within >= n_mem_rep

    extnum = None
    if mtype + "_detections" in [file[i].get_extname() for i in range(len(file))]:
        extnum = np.argwhere(
            np.array([file[i].get_extname() for i in range(len(file))])
            == mtype + "_detections"
        )[0][0]
        print(f"Overwriting existing {mtype}_detections extension.")
        file[extnum].write(detection_tbl)
        file[extnum].resize(len(detection_tbl))
    else:
        file.write_table(detection_tbl, extname=mtype + "_detections")

    return


def open_movers(filename):
    """Opens an existing FITS file containing proper motion movers."""
    return fitsio.FITS(filename, "rw", clobber=False)


def output_fits(pm_arr, detections_idx, filename, mtype, config, outputname=None):

    if outputname is None:
        outputname = filename[:-5] + f"_movers.fits"

    if os.path.exists(outputname):
        print(f"Opening existing movers file: {outputname}")
        file = open_movers(outputname)
    else:
        print(f"Creating new movers file: {outputname}")
        file = fitsio.FITS(outputname, "rw", clobber=True)

    print("Inserting movers...")
    tbl = insert_movers(pm_arr, file, mtype, config)

    print("Inserting detections...")
    insert_detections(pm_arr, detections_idx, file, mtype)

    print("Inserting header...")
    insert_header(file, config, mtype)

    return tbl
