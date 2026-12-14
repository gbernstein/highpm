"""Pack per-exposure detections into one cleaned catalog per healpixel.

Usage
-----
python scripts/detectionPacking.py --exposures-file delveExposures.hdf5 \\
    --detection-path PositionCorrected/ --output-path HealpixDetectionCatalog/ \\
    --healpix 9413

Frames
------
Every position-like quantity below is tagged with the frame it is in. xi
points East and eta North in both gnomonic planes.
    [sky]  true sky coordinates: RA, Dec in deg, or offsets along local East
           and North at the detection itself
    [exp]  gnomonic plane tangent at the exposure's pointing. This is the GPR
           frame: the GPR code projects each exposure about the exposure
           table's pointing, and positionCorrection copies that point into its
           header RA0/DEC0 (checked equal to the table's 'pole' on real files)
    [hp]   gnomonic plane tangent at the healpixel center (the output header's
           ra0/dec0). The PM fit runs in this frame.
    [pix]  CCD pixel coordinates
This script converts [sky] and [exp] quantities into [hp]; nothing it writes
is left in [exp].

Inputs
------
--exposures-file : pixmappy exposure table (FITS or HDF5), case-insensitive
    expnum            joins exposures to detection files
    ra, dec | pole    [sky] pointing; keeps exposures pointed in the healpixel
                      or one of its 8 neighbours
    obsicrs           observatory position (AU, ICRS 3-vector, not a projection)
                      -> PAR_XI, PAR_ETA

--detection-path/position_corrected_<EXPNUM>.fits : positionCorrection output.
    EXPNUM is taken from the filename. The columns fall into four groups:

    (a) Read by this script
        header RA0, DEC0     [sky] tangent point of the [exp] plane (the
                             exposure pointing); used to rotate the GPR
                             covariance out of [exp]
        BEST_RA, BEST_DEC    [sky] deg, GPR-corrected position; healpixel +
                             border cut; projected -> XI, ETA [hp]
        BEST_RA_ERR, BEST_DEC_ERR, BEST_RA_DEC_CORR
                             [exp] GPR covariance (arcsec) along xi/eta of the
                             exposure plane, not RA/Dec despite the names;
                             rows need both errors > 0
        ERRAWIN_WORLD, ERRBWIN_WORLD, ERRTHETAWIN_J2000
                             [sky] SExtractor error ellipse (deg, deg, PA deg
                             East of North) at the detection; added to the
                             covariance and then dropped
        FLUX_PSF, FLUXERR_PSF  S/N >= --snr-threshold
        MJD                  rows need MJD > 0 (old files have -1)
        DRA_DCOLOR, DDEC_DCOLOR
                             [sky] d(RA)/d(colour), d(Dec)/d(colour) in deg/mag;
                             d(RA) is in RA degrees, not multiplied by cos(Dec);
                             projected -> DXI_DCOLOR, DETA_DCOLOR [hp]
    (b) Not read here, but must be present because the PM code needs them
        BAND, COLOR, COLOR_SOURCE, FLAGS, IMAFLAGS_ISO, SPREAD_MODEL,
        SPREADERR_MODEL, and optionally TRAP_FLAG (see Output)
    (c) Must exist, but their values are ignored and replaced here
        PAR_XI, PAR_ETA      [exp] parallax factors, evaluated only at the
                             exposure's tangent point
    (d) Everything else is copied to the output unused (see Output)

Output
------
--output-path/cleaned_detections_hpNNNNN.fits
    Rows: detections in the healpixel plus a ~6.9' border, so neighbouring
    healpixels overlap.

    Header
        ra0, dec0            [sky] healpixel center = tangent point of [hp];
                             read by PM.py, fastChecks.py and fake injection
        nside, subside       informational, not read downstream

    Columns read by the PM code (PM.py and fastChecks.py, via
    pm_setup.read_pm_cat, which reads only pm_setup.PM_COLUMNS).
    "new" = computed here, "replaced" = input column overwritten here,
    "input" = copied unchanged:
        XI, ETA              [hp] deg. new: linking (modest/fast), fit
                             positions, isolated-exposure cut
        MJD                  input: fit epochs, season counts, monthly
                             exposure thinning
        PAR_XI, PAR_ETA      [hp] AU. replaced: exact parallax shift at each
                             detection's own (XI, ETA), not just at the
                             tangent point
        BEST_RA_ERR, BEST_DEC_ERR, BEST_RA_DEC_CORR
                             [hp] arcsec. replaced: [exp] GPR covariance
                             rotated into [hp] plus the [sky] ERR*WIN ellipse
                             rotated into [hp]. Along XI/ETA, not RA/Dec,
                             despite the names. Fit weights, thinning rank
        DXI_DCOLOR, DETA_DCOLOR
                             [hp] deg/mag. new: colour term in the fit
        COLOR, COLOR_SOURCE  input: fixed vs fitted colour in the fit
                             (COLOR_SOURCE -1 = default colour)
        EXPNUM               new: one detection per exposure per star,
                             thinning, isolated-exposure cut
        BAND                 input: single-epoch star/galaxy class
                             (clean_cat), per-band counts in output
        BEST_RA, BEST_DEC    [sky] deg. input: exclusion regions only
                             (clean_cat, which projects about each region's
                             own center)
        FLAGS, IMAFLAGS_ISO  input: clean_cat FLAGS < 4, IMAFLAGS_ISO == 0
        SPREAD_MODEL, SPREADERR_MODEL
                             input: clean_cat star/galaxy cut
        TRAP_FLAG            input: clean_cat charge-trap cut; optional,
                             treated as False when absent
    Fake injection (fake_detections.generate_fake_detections) also reads
    EXPNUM, MJD, BAND and XI, ETA [hp].

    Written but not read by any downstream code:
        ID (row index; the PM output refers to detections by row number),
        OBJECT_NUMBER, CCDNUM, ALPHAWIN_J2000 and DELTAWIN_J2000 [sky],
        XWIN_IMAGE, YWIN_IMAGE, NEW_XWIN_IMAGE and NEW_YWIN_IMAGE [pix],
        FLUX_PSF, FLUXERR_PSF, FLUX_AUTO, FLUXERR_AUTO,
        DRA_DCOLOR and DDEC_DCOLOR [sky], TRAP_SHIFT_MAS.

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
