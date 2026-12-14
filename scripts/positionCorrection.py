"""Match each exposure's skim and GPR catalogs, add epoch, parallax and
colour-derivative columns, and write one position_corrected file per exposure.

Usage::

    python scripts/positionCorrection.py --skims-path "/data8/shared/decampm/[GRIZ]/" \\
        --gpr-path GPR3/CAT/r/ GPR3/CAT/i/ --output-path PositionCorrected/ \\
        --des-exposures delveExposures.hdf5 --exposures-npy exposures.npy --index 0

Without ``--expnum`` or ``--exposures-npy`` it processes every exposure that
has both a skim and a GPR file. The work is done by
`position_correction.process_exposure`.

Frames
------
Position-like columns are tagged with their frame; xi is East, eta North.

- **sky**: true RA/Dec (deg), or local East/North offsets at the detection.
- **exp**: gnomonic plane tangent at the exposure pointing. This is the GPR
  frame: GPR's ``ra0, dec0`` equals the exposure table's ``pole``, and
  ``new_rd`` is ``xieta - uv_model`` projected back to the sky about it
  (both checked on GPR3 files).
- **pix**: CCD pixels, 1-indexed (SExtractor and pixmappy agree).

`detectionPacking` later moves everything into the healpixel plane.

Inputs
------
Skim catalog ``<skims-path>/D*<EXPNUM:08d>_*.fits``; only these columns are
read, and the header is not used:

====================================  =====  ====================================
Column                                Frame  Use here
====================================  =====  ====================================
OBJECT_NUMBER, CCDNUM                        join to GPR ``id``; CCDNUM picks the
                                             WCS and trap map; passed on
ALPHAWIN_J2000, DELTAWIN_J2000        sky    fallback position match; passed on
                                             (ID join only), never read
XWIN_IMAGE, YWIN_IMAGE                pix    trap-map lookup; passed on, never read
ERR{A,B}WIN_WORLD, ERRTHETAWIN_J2000  sky    passed on: packing covariance
FLUX_PSF, FLUXERR_PSF                        passed on: packing S/N cut
BAND, FLAGS, IMAFLAGS_ISO,                   passed on: PM code
SPREAD_MODEL, SPREADERR_MODEL                passed on: PM code
FLUX_AUTO, FLUXERR_AUTO                      passed on, never read
====================================  =====  ====================================

GPR catalog ``<gpr-path>/gpr*_<EXPNUM:07d>_<band>.hdf5`` (GPR3 on; ``.fits``
before). One file per exposure: the first band found in the order r, i, z, g,
and within a band an ``.hdf5`` over a ``.fits``. Only these are read (GPR3 also
has xieta, uv_model, sig, resid, trap, ref):

=============================  =====  =======================================
Column / attribute             Frame  Use here
=============================  =====  =======================================
id (``CCDNUM_OBJECTNUMBER``)          join keys
new_rd                         sky    -> BEST_RA, BEST_DEC
cov_model (arcsec**2)          exp    -> BEST_{RA,DEC}_ERR, BEST_RA_DEC_CORR;
                                      rows with a diagonal <= 0 dropped
color, color_source                   -> COLOR, COLOR_SOURCE; centre of the
                                      colour derivative
ra0, dec0                      sky    tangent point of exp; -> header
color_u, color_v (arcsec/mag)  exp    linear colour term, in DRA/DDEC_DCOLOR
other scalar attributes               copied to the header, never read
=============================  =====  =======================================

Exposure table ``$DES_EXPOSURES`` or ``--des-exposures`` (pixmappy
``delveExposures.hdf5``; must be HDF5): ``expnum``; ``mjdmid`` -> MJD;
``obsicrs`` (AU, ICRS 3-vector) -> PAR_XI, PAR_ETA.

pixmappy ``DelveMaps``: the per-CCD WCS (``getDelveWCS``; pix <-> sky, with
colour) and the charge-trap map (``trapMapFor``).

Output
------
``<output-path>/position_corrected_<EXPNUM:08d>.fits``, one row per matched
detection:

===================================  =====  ======  =============================
Column                               Frame  Source  Read by
===================================  =====  ======  =============================
BEST_RA, BEST_DEC (deg)              sky    GPR     packing; PM exclusion regions
BEST_{RA,DEC}_ERR, BEST_RA_DEC_CORR  exp    GPR     packing, rotated into hp
DRA_DCOLOR, DDEC_DCOLOR (deg/mag)    sky    new     packing, -> DXI/DETA_DCOLOR
PAR_XI, PAR_ETA (AU)                 exp    new     must exist; packing replaces
MJD                                         new     packing (MJD > 0), PM
COLOR, COLOR_SOURCE                         GPR     PM fit
TRAP_FLAG                                   new     PM `clean_cat`
TRAP_SHIFT_MAS                              new     never read
NEW_XWIN_IMAGE, NEW_YWIN_IMAGE       pix    new     never read
skim columns above                          skim    as in the skim table
===================================  =====  ======  =============================

"new" = computed here; "never read" = not read by ``highpm/`` or ``scripts/``
(some ``dev/`` diagnostics use OBJECT_NUMBER, CCDNUM). The error columns are
along exp xi/eta, not RA/Dec, despite their names. MJD is the exposure's
mid-time, the same for every row.
PAR_XI/PAR_ETA are -obs . (e_xi, e_eta) at the exposure pointing only;
`detectionPacking` recomputes them at each detection. TRAP_FLAG is
abs(TRAP_SHIFT_MAS) > 3 mas (CCD57's -100 sentinel included), or a lone
detection on its CCD. NEW_XWIN/YWIN_IMAGE is where the WCS puts BEST_RA/DEC
at the detection's COLOR.

The header is the GPR's scalar attributes, upper-cased (RA0, DEC0, COLOR_U,
...), plus EXPNUM. Downstream reads only RA0/DEC0; `detectionPacking` takes
EXPNUM from the filename.

Notes
-----
- Skim and GPR rows are joined on (OBJECT_NUMBER, CCDNUM). If either side has
  duplicate keys, or fewer than half the GPR rows match, they are matched by
  position instead (1" mutual nearest neighbour). That path drops
  ALPHAWIN/DELTAWIN_J2000, so the two paths write different columns.
- An exposure with no GPR file, no exposure-table entry or no pixmappy
  solution is skipped with no output file. A missing skim file raises
  FileNotFoundError and stops the whole run; auto-discovery only picks
  exposures that have both files.
- DRA/DDEC_DCOLOR is a symmetric 0.01-mag finite difference of the WCS at
  the detection's own COLOR, plus the GPR exposure's linear colour term. d(RA)
  is not multiplied by cos(Dec). The 0.01-mag step is converged (0.003
  and 0.001 agree to 0.03 mas/mag); wider steps average across breakpoints
  in pixmappy's colour response.
- GPR3 colour terms, about colour 0.61 (``def_col`` = pixmappy REF_COLOR),
  are in arcsec/mag: across 160 g-band exposures they track the colour trend
  of the reference-star ``resid`` (arcsec) with slope ~1. Typical
  ``|color_u|``, ``|color_v|`` is 0.15-0.4 mas/mag (5-95%: about +-0.5
  mas/mag in r, i, z; -1.7 to +1.2 in g), against a median DRA_DCOLOR of
  ~40 mas/mag. The quadratic ``color_u2``/``color_v2`` (median ~0.1
  mas/mag**2, up to ~4 in g) is not included in DRA/DDEC_DCOLOR; it would
  add 2 color_u2 (colour - 0.61), typically 0.2-0.5 mas/mag.
- The code assumes ``new_rd`` already includes the colour terms. Not
  verified: ``resid`` still carries a colour trend matching color_u, which
  fits either the term being absent from ``new_rd`` or ``resid`` being saved
  before the colour fit. The GPR3 source is not in this repo.
- A lone detection on a CCD skips the WCS (pixmappy mishandles length-1
  arrays): DRA/DDEC_DCOLOR and NEW_X/YWIN_IMAGE are 0, and TRAP_FLAG is set.
"""

import argparse
import os
import re
import sys
from glob import glob
from multiprocessing import Pool

import numpy as np

# Ensure project root is importable when running this script directly
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


if __name__ == "__main__":
    # Import implementation from package to ensure picklable targets in multiprocessing
    from highpm.position_correction import process_exposure

    parser = argparse.ArgumentParser(
        description=(
            "Match skim and GPR catalogs, compute color derivatives with pixmappy, "
            "and write updated FITS tables per exposure."
        )
    )

    # Required I/O paths
    parser.add_argument(
        "--skims-path",
        required=True,
        help=(
            "Directory or glob prefix for skim FITS files. getSkimFile will search "
            "for 'D*{expnum:08d}_*.fits' under this path/prefix."
        ),
    )
    parser.add_argument(
        "--gpr-path",
        required=True,
        nargs="+",
        help=(
            "One or more directories/glob prefixes for GPR files named like "
            "'gpr_*{expnum:07d}_<band>.hdf5' or '.fits' (e.g., gpr_0160774_g.hdf5)."
        ),
    )
    parser.add_argument(
        "--output-path",
        required=True,
        help="Directory to write updated FITS files (one per exposure).",
    )

    # Exposure selection (mutually exclusive: explicit list vs .npy file)
    # If neither is provided, we will auto-discover all available exposures.
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument(
        "--expnum",
        type=int,
        nargs="+",
        help="One or more exposure numbers to process.",
    )
    group.add_argument(
        "--exposures-npy",
        help=("Path to a .npy file containing a list/array of exposure numbers."),
    )

    # Optional environment/file settings
    parser.add_argument(
        "--des-exposures",
        default=None,
        help=(
            "Path to the pixmappy exposure table (HDF5, e.g. delveExposures.hdf5); "
            "if provided, sets the DES_EXPOSURES environment variable used for "
            "MJD and observatory position."
        ),
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=os.cpu_count() or 1,
        help="Number of parallel processes to use (default: CPU count).",
    )
    parser.add_argument(
        "--index",
        type=int,
        help=(
            "Index of exposure number in --exposures-npy."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1,
        help="Number of exposures per --index (default: 1, i.e. one exposure per index).",
    )

    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(args.output_path, exist_ok=True)

    # Optionally set environment for DES_EXPOSURES
    if args.des_exposures:
        os.environ["DES_EXPOSURES"] = args.des_exposures
    elif "DES_EXPOSURES" not in os.environ:
        parser.error(
            "DES_EXPOSURES is not set. Provide --des-exposures or set the environment variable."
        )

    # Helper: discover exposures from files when none provided
    def _discover_exposures(skims_path: str, gpr_paths) -> np.ndarray:
        # Skims look like: D*{expnum:08d}_*.fits -> extract 8 digits before underscore
        skim_files = glob(os.path.join(skims_path, "D*.fits"))
        skim_expnums = set()
        for f in skim_files:
            bn = os.path.basename(f)
            m = re.search(r"(\d{8})(?=_)", bn)
            if m:
                try:
                    skim_expnums.add(int(m.group(1)))
                except ValueError:
                    pass

        # GPR files look like: gpr_*{expnum:07d}_<band>.{hdf5,fits}
        # Extract 7-digit expnum immediately before the _<band>.<ext> suffix
        # and accept common DES bands [g,r,i,z].
        gpr_files = [
            f
            for gpr_path in gpr_paths
            for ext in ("hdf5", "fits")
            for f in glob(os.path.join(gpr_path, f"gpr*_*.{ext}"))
        ]
        gpr_expnums = set()
        for f in gpr_files:
            bn = os.path.basename(f)
            m = re.search(r"(\d{7})(?=_[griz]\.(?:fits|hdf5)$)".replace(" ", ""), bn)
            if m:
                try:
                    gpr_expnums.add(int(m.group(1)))
                except ValueError:
                    pass

        if not skim_expnums:
            raise SystemExit(
                "No skim exposures found. Checked pattern 'D*.fits' under skims-path."
            )
        if not gpr_expnums:
            raise SystemExit(
                "No GPR exposures found. Checked pattern 'gpr_*_<band>.{hdf5,fits}' under gpr-path."
            )

        # Intersection to ensure both inputs exist per exposure
        inter = skim_expnums & gpr_expnums
        if not inter:
            raise SystemExit(
                f"No overlapping exposures between skim ({len(skim_expnums)}) and GPR ({len(gpr_expnums)})."
            )
        exposures = sorted(inter)

        return np.array(exposures, dtype=int)

    # Gather exposures from args or discover automatically
    if args.expnum is not None:
        exposures = np.array(args.expnum, dtype=int)
        source = "--expnum"
    elif args.exposures_npy is not None:
        exposures = np.load(args.exposures_npy, allow_pickle=True)
        source = "--exposures-npy"
    else:
        exposures = _discover_exposures(args.skims_path, args.gpr_path)
        source = "auto-discovered"

    if args.index is not None and args.exposures_npy is not None:
        start = args.index * args.chunk_size
        exposures = exposures[start : start + args.chunk_size]

    print(f"Skim Path: {args.skims_path}")
    print(f"GPR Path: {args.gpr_path}")
    print(f"Output Path: {args.output_path}")
    print(f"Number of processes: {args.processes}")
    print(
        f"Processing exposures ({source}): {exposures[:10]}... (total {len(exposures)})"
    )

    # Build argument tuples and use starmap to avoid pickling partials defined in __main__
    task_args = [
        (expnum, args.skims_path, args.gpr_path, args.output_path)
        for expnum in exposures
    ]

    with Pool(processes=args.processes) as pool:
        pool.starmap(process_exposure, task_args)
