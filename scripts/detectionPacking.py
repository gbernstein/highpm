"""Pack per-exposure detections into one cleaned catalog per healpixel.

Usage
-----
python scripts/detectionPacking.py --exposures-file delveExposures.hdf5 \\
    --detection-path PositionCorrected/ --output-path HealpixDetectionCatalog/ \\
    --healpix 9413

Inputs
------
--exposures-file : pixmappy exposure table (FITS or HDF5)
    expnum            match to detection files
    ra, dec | pole    pointing; keeps exposures in the healpixel or its 8 neighbours
    obsicrs           observatory position (AU) -> PAR_XI, PAR_ETA
--detection-path/position_corrected_<EXPNUM>.fits : positionCorrection output
    header RA0, DEC0  GPR tangent point, used to rotate the GPR covariance
    BEST_RA, BEST_DEC                          membership cut; -> XI, ETA
    BEST_RA_ERR, BEST_DEC_ERR, BEST_RA_DEC_CORR  GPR covariance; must be > 0
    ERRAWIN_WORLD, ERRBWIN_WORLD, ERRTHETAWIN_J2000  added to covariance, dropped
    FLUX_PSF, FLUXERR_PSF                      S/N >= --snr-threshold
    MJD                                        must be > 0
    DRA_DCOLOR, DDEC_DCOLOR                    -> DXI_DCOLOR, DETA_DCOLOR
    all other columns                          passed through

Output
------
--output-path/cleaned_detections_hpNNNNN.fits
    header ra0, dec0 (healpixel center = XI/ETA tangent point), nside, subside.
    Rows: detections in the healpixel plus a ~6.9' border (overlaps neighbours).
    Read by the PM code (pm_setup.PM_COLUMNS):
    XI, ETA (deg)            positions for linking and fitting
    MJD                      epochs, seasons, monthly thinning
    PAR_XI, PAR_ETA (AU)     parallax factors at each detection's (XI, ETA), recomputed here
    BEST_RA_ERR, BEST_DEC_ERR (arcsec), BEST_RA_DEC_CORR
                             total GPR + ERRWIN covariance in (xi, eta), replaced here
    DXI_DCOLOR, DETA_DCOLOR  colour term (deg/mag)
    COLOR, COLOR_SOURCE      fixed vs fitted colour (-1 = default colour)
    BEST_RA, BEST_DEC        exclusion regions only
    EXPNUM                   added here; thinning, per-exposure logic
    BAND                     per-band counts in the PM output
    FLAGS, IMAFLAGS_ISO, SPREAD_MODEL, SPREADERR_MODEL, TRAP_FLAG
                             quality cuts (cat_reader.clean_cat)
    Not used by the PM code: ID (= row index; the PM output links rows by
    index), OBJECT_NUMBER, CCDNUM, *WIN_IMAGE, FLUX*, DRA/DDEC_DCOLOR,
    TRAP_SHIFT_MAS, ALPHAWIN/DELTAWIN_J2000.

Notes
-----
positionCorrection keeps ALPHAWIN/DELTAWIN_J2000 only when its GPR-skim ID
match succeeds. A mix of the two schemas in one healpixel breaks the concatenate.
"""

import argparse
import os
import re
import sys
from glob import glob

import fitsio
import numpy as np
from astropy.table import Table

# Ensure project root is importable when running this script directly
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from highpm.detection_packaging import (
    append_columns,
    concatenate_detections,
    exposure_radec,
    get_exposures_near_healpix,
    get_healpix_center,
    healpix_membership_mask,
    parallax_factors,
    rotate_covariances_to_healpix_frame,
)
from highpm.gnomonic_converter import gnomonic_plate2sky, projectGnomonic


def _self_test():
    """Check both exposure-table schemas and the parallax factors."""
    fits_like = Table({"expnum": [1, 2], "ra": [10.0, 20.0], "dec": [-30.0, -40.0]})
    hdf5_like = Table({"expnum": [1, 2], "pole": [[10.0, -30.0], [20.0, -40.0]]})
    for t in (fits_like, hdf5_like):
        e, r, d = exposure_radec(t)
        assert list(e) == [1, 2] and list(r) == [10.0, 20.0] and list(d) == [-30.0, -40.0]

    # Observatory along +x: zero shift at (0, 0); +1 in xi at (90, 0).
    par_tab = Table({"expnum": [7, 3], "obsicrs": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]})
    px, pe = parallax_factors(par_tab, np.array([7, 7, 3]), 0.0, 0.0, 0.0, 0.0)
    assert np.allclose(px, [0.0, 0.0, 0.0]) and np.allclose(pe, [0.0, 0.0, -1.0])
    px, pe = parallax_factors(par_tab, np.array([7]), 90.0, 0.0, 0.0, 0.0)
    assert np.allclose(px, [1.0]) and np.allclose(pe, [0.0])

    # Off-center factors match a finite parallax step through the projection,
    # over many declinations and across RA = 0.
    rng = np.random.default_rng(0)
    n, h, ra0 = 200, 1e-6, 359.5
    exps = np.arange(n)
    for dec0 in (0.0, 30.0, -30.0, -60.0, -75.0, -85.0, 85.0):
        xi, eta = rng.uniform(-1.1, 1.1, (2, n))
        obs = rng.normal(size=(n, 3))
        obs /= np.linalg.norm(obs, axis=1, keepdims=True)
        tab = Table({"expnum": exps, "obsicrs": obs})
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
    print("self-test ok: ra/dec schemas and parallax factors")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
        sys.exit(0)

    parser = argparse.ArgumentParser(
        description="Write one cleaned detection catalog for a healpixel."
    )
    parser.add_argument(
        "--exposures-file",
        required=True,
        help="Exposure table (FITS or HDF5): expnum, ra/dec or pole, obsicrs.",
    )
    parser.add_argument(
        "--detection-path",
        required=True,
        help="Directory of position_corrected_<EXPNUM>.fits files.",
    )
    parser.add_argument(
        "--output-path",
        required=True,
        help="Directory for cleaned_detections_hpNNNNN.fits.",
    )
    parser.add_argument(
        "--nside", type=int, default=32, help="HEALPix nside (default: 32)."
    )
    parser.add_argument(
        "--subside",
        type=int,
        default=16,
        help="Border sub-pixels are at nside*subside (default: 16).",
    )
    parser.add_argument(
        "--snr-threshold",
        type=float,
        default=5.0,
        help="Minimum FLUX_PSF/FLUXERR_PSF (default: 5.0).",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite an existing output file."
    )
    parser.add_argument("--healpix", type=int, help="RING healpixel to process.")
    parser.add_argument(
        "--index", type=int, help="Index into --healpix-npy (if --healpix is not given)."
    )
    parser.add_argument("--healpix-npy", help=".npy array of healpixels.")

    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)

    if args.healpix is None:
        healpixels = np.load(args.healpix_npy, allow_pickle=True)
        healpix = healpixels[args.index]
    else:
        healpix = args.healpix

    # Exposures pointed at this healpixel or a neighbour.
    exposure_table = Table.read(args.exposures_file)
    expnum, expra, expdec = exposure_radec(exposure_table)
    exposures = get_exposures_near_healpix(
        healpix, expra, expdec, expnum, nside=args.nside
    )

    # Their detection files (EXPNUM from the filename).
    detection_files = sorted(
        glob(os.path.join(args.detection_path, "position_corrected_*.fits"))
    )
    if len(detection_files) == 0:
        print(f"No detection files found in {args.detection_path}")
        sys.exit(1)

    detection_files = [
        f
        for f in detection_files
        if (
            (match := re.search(r"_(\d+)\.fits$", f)) is not None
            and int(match.group(1)) in exposures
        )
    ]

    if len(detection_files) == 0:
        print(f"No detection files match exposures for HEALPix {healpix}")
        sys.exit(1)

    def row_filter(data):
        # Valid errors and epoch (old files have MJD = -1), S/N, inside healpixel + border.
        err_ok = (data["BEST_RA_ERR"] > 0.0) & (data["BEST_DEC_ERR"] > 0.0)
        err_ok &= data["MJD"] > 0.0
        snr_ok = (data["FLUX_PSF"] / data["FLUXERR_PSF"]) >= args.snr_threshold
        healpix_ok = healpix_membership_mask(
            data["BEST_RA"], data["BEST_DEC"], healpix, nside=args.nside, subside=args.subside
        )
        return err_ok & snr_ok & healpix_ok

    print(f"Found {len(detection_files)} detection files. Concatenating...")
    detections = concatenate_detections(detection_files, row_filter=row_filter)
    print(f"Detections after cleaning: {len(detections)}")

    if len(detections) == 0:
        print("No detections remain after cleaning. Exiting.")
        sys.exit(0)

    # Everything below is in the gnomonic frame about the healpixel center.
    ra0, dec0 = get_healpix_center(healpix, nside=args.nside)

    detections = rotate_covariances_to_healpix_frame(detections, ra0, dec0)

    xi, eta, dxi, deta = projectGnomonic(
        detections["BEST_RA"],
        detections["BEST_DEC"],
        detections["DRA_DCOLOR"],
        detections["DDEC_DCOLOR"],
        ra0,
        dec0,
    )

    # Replace positionCorrection's GPR-frame parallax factors.
    detections["PAR_XI"], detections["PAR_ETA"] = parallax_factors(
        exposure_table, detections["EXPNUM"], ra0, dec0, xi, eta
    )

    detections = append_columns(
        detections,
        names=["ID", "XI", "ETA", "DXI_DCOLOR", "DETA_DCOLOR"],
        data=[np.arange(len(detections), dtype="i8"), xi, eta, dxi, deta],
        dtypes=[
            np.dtype("i8"),
            np.dtype("f8"),
            np.dtype("f8"),
            np.dtype("f8"),
            np.dtype("f8"),
        ],
    )

    hdr = {"ra0": ra0, "dec0": dec0, "nside": args.nside, "subside": args.subside}

    outfilename = os.path.join(
        args.output_path, f"cleaned_detections_hp{healpix:05d}.fits"
    )
    if os.path.exists(outfilename) and not args.overwrite:
        print(f"Output file {outfilename} exists and --overwrite not set. Exiting.")
        sys.exit(1)

    fitsio.write(outfilename, detections, header=hdr, clobber=True)
    print(f"Wrote cleaned detections to {outfilename}")
