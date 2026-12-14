"""Pack per-exposure detections into one cleaned catalog per healpixel.

Usage::

    python scripts/detectionPacking.py --exposures-file delveExposures.hdf5 \\
        --detection-path PositionCorrected/ --output-path HealpixDetectionCatalog/ \\
        --healpix 9413

Frames
------
Position-like columns are tagged with their frame; xi is East, eta North.

- **sky**: true RA/Dec (deg), or local East/North offsets at the detection.
- **exp**: gnomonic plane tangent at the exposure pointing (input header
  RA0/DEC0, equal to the exposure table's pointing). This is the GPR frame.
- **hp**: gnomonic plane tangent at the healpixel center (output header
  ra0/dec0). The PM fit runs here; nothing written is left in exp.

Inputs
------
``--exposures-file``: pixmappy exposure table (FITS or HDF5; column names
case-insensitive): ``expnum``; the sky pointing ``ra, dec`` or ``pole``, to
keep exposures pointed in the healpixel or its 8 neighbours; and ``obsicrs``
(AU, ICRS 3-vector) for the parallax factors.

``--detection-path/position_corrected_<EXPNUM>.fits``: `positionCorrection`
output, EXPNUM from the filename. Read here:

====================================  =====  ===================================
Column                                Frame  Use here
====================================  =====  ===================================
header RA0, DEC0                      sky    tangent point of exp
BEST_RA, BEST_DEC (deg)               sky    healpixel + border cut; -> XI, ETA
BEST_{RA,DEC}_ERR, BEST_RA_DEC_CORR   exp    GPR covariance (arcsec); errors > 0
ERR{A,B}WIN_WORLD, ERRTHETAWIN_J2000  sky    error ellipse, PA East of North;
                                             added to covariance, then dropped
FLUX_PSF, FLUXERR_PSF                        S/N >= ``--snr-threshold``
MJD                                          MJD > 0 (old files have -1)
DRA_DCOLOR, DDEC_DCOLOR (deg/mag)     sky    -> DXI_DCOLOR, DETA_DCOLOR; d(RA)
                                             is not multiplied by cos(Dec)
PAR_XI, PAR_ETA                       exp    must exist; values replaced
====================================  =====  ===================================

Not read here but required by the PM code: BAND, COLOR, COLOR_SOURCE, FLAGS,
IMAFLAGS_ISO, SPREAD_MODEL, SPREADERR_MODEL, and optionally TRAP_FLAG. Any
other column is copied through.

Output
------
``--output-path/cleaned_detections_hpNNNNN.fits``: detections in the
healpixel plus a border one sub-pixel wide (~6.9'), so neighbouring healpixels overlap. Header
``ra0, dec0`` (sky, healpixel center) is read downstream; ``nside, subside``
are not. The PM code (`PM`, `fastChecks`) reads only
`pm_setup.PM_COLUMNS`:

===================================  =====  ========  =================================
Column                               Frame  Source    Read by
===================================  =====  ========  =================================
XI, ETA (deg)                        hp     new       linking, fit, isolated-exp. cut,
                                                      fakes
MJD                                         input     epochs, seasons, thinning, fakes
PAR_XI, PAR_ETA (AU)                 hp     replaced  fit; exact at each XI, ETA
BEST_{RA,DEC}_ERR, BEST_RA_DEC_CORR  hp     replaced  fit weights, thinning rank
DXI_DCOLOR, DETA_DCOLOR (deg/mag)    hp     new       fit colour term
COLOR, COLOR_SOURCE                         input     fixed vs fitted colour
                                                      (COLOR_SOURCE -1 = default)
EXPNUM                                      new       fit, thinning, isolated-exp. cut,
                                                      fakes
BAND                                        input     star/galaxy class, band counts,
                                                      fakes
BEST_RA, BEST_DEC (deg)              sky    input     exclusion regions only
FLAGS, IMAFLAGS_ISO                         input     FLAGS < 4, IMAFLAGS_ISO == 0
SPREAD_MODEL, SPREADERR_MODEL               input     star/galaxy class
TRAP_FLAG                                   input     trap cut; False if absent
===================================  =====  ========  =================================

"new" = computed here, "replaced" = input column overwritten, "input" =
copied unchanged, "fakes" = `fake_detections.generate_fake_detections`. The
error columns are along XI/ETA (total GPR + ERR*WIN), not RA/Dec, despite
their names. Written but not read by the pipeline (``highpm/``, ``scripts/``;
some ``dev/`` diagnostics use OBJECT_NUMBER, CCDNUM): ID (row index; the PM output refers to
rows by number), OBJECT_NUMBER, CCDNUM, ALPHAWIN/DELTAWIN_J2000 (sky),
XWIN/YWIN_IMAGE and NEW_XWIN/YWIN_IMAGE (pixels), FLUX_PSF, FLUXERR_PSF,
FLUX_AUTO, FLUXERR_AUTO, DRA/DDEC_DCOLOR (sky), TRAP_SHIFT_MAS.

Notes
-----
`positionCorrection` keeps ALPHAWIN/DELTAWIN_J2000 only when its GPR-skim ID
match succeeds. A mix of the two schemas in one healpixel breaks the concatenate.
"""

import argparse
import os
import re
import sys
from glob import glob

import fitsio
import numpy as np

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
    read_exposure_table,
    rotate_covariances_to_healpix_frame,
)
from highpm.gnomonic_converter import projectGnomonic


if __name__ == "__main__":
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
    exposure_table = read_exposure_table(args.exposures_file)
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
