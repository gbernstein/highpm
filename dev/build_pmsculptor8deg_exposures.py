"""List the healpixels within --radius of Sculptor and the exposures needed
to cover them, restricted to exposures actually available in both the skim
and GPR reprocessing directories.

Unlike build_pmsculptor_exposures.py (which takes the *entire* skim/GPR
overlap), this also intersects with the region around Sculptor, since
--gpr-path here (delve_processed_exposures/cat) is a full-footprint
reprocessing, not a Sculptor-only one like GPR2 was.

Run on the HPC (needs /data8 access):
    python build_pmsculptor8deg_exposures.py \
        --skims-path "/data8/shared/decampm/[GRIZ]/" \
        --gpr-path "/data8/shared/decampm/delve_processed_exposures/cat/[griz]/" \
        --des-exposures /home2/vwetzell/gitrepos/pixmappy/pixmappy/data/delveExposures.hdf5 \
        --radius 8.0 \
        --healpix-output /data8/shared/decampm/PMSculptor_8deg/pmsculptor8deg_healpix.npy \
        --exposures-output /data8/shared/decampm/PMSculptor_8deg/pmsculptor8deg_exposures.npy
"""
import argparse
import os
import sys
import tempfile

import h5py
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from healpixFromExposures import _disc_pixels  # noqa: E402
from exposuresFromHealpixList import exposures_for_healpixels  # noqa: E402
from highpm.detection_packaging import exposure_radec, read_exposure_table  # noqa: E402
from build_pmsculptor_exposures import _intersect_exposures, _skimmed_expnums  # noqa: E402

def _box_pixels(nside, ra_min, ra_max, dec_min, dec_max, oversample=32):
    """Healpixels with any area in the RA/Dec box [deg]. RA may wrap (ra_min=-15, ra_max=15).

    Finds fine pixels (nside*oversample) whose centers fall in the box and takes
    their parents, so "any area" is resolved to ~1/oversample of a pixel.
    """
    import healpy as hp

    fine = nside * oversample
    ra, dec = hp.pix2ang(fine, np.arange(hp.nside2npix(fine)), nest=True, lonlat=True)
    in_box = ((ra - ra_min) % 360.0 <= (ra_max - ra_min)) & (dec >= dec_min) & (dec <= dec_max)
    parents = np.unique(np.flatnonzero(in_box) // oversample**2)
    return np.sort(hp.nest2ring(nside, parents))


# Center of the Sculptor dwarf spheroidal, matching dev/plot_sculptor_finished_healpix.py.
SCULPTOR_RA, SCULPTOR_DEC = 15.038750, -33.709000


def _self_test() -> None:
    import healpy as hp

    with tempfile.TemporaryDirectory() as skims, tempfile.TemporaryDirectory() as gpr:
        nside = 32
        pix = _disc_pixels(nside, SCULPTOR_RA, SCULPTOR_DEC, 1.0)
        ra_in, dec_in = hp.pix2ang(nside, int(pix[0]), lonlat=True)

        des_exposures = os.path.join(gpr, "exposures.hdf5")
        tab = np.zeros(3, dtype=[("expnum", "i8"), ("pole", "f8", (2,))])
        tab["expnum"] = [111, 222, 333]
        tab["pole"] = [[ra_in, dec_in], [200.0, 10.0], [ra_in, dec_in]]
        with h5py.File(des_exposures, "w") as f:  # pixmappy layout
            f["__astropy_table__"] = tab

        for f in ("DECam_00000111_r.fits", "DECam_00000333_r.fits"):
            open(os.path.join(skims, f), "w").close()
        # 222 is in the region but has no skim; 333 has a skim/GPR match but
        # isn't in the region -- neither should survive the intersection.
        for f in ("gpr_x_0000111_r.fits", "gpr_x_0000222_r.fits"):
            open(os.path.join(gpr, f), "w").close()

        healpix, exposures = _build(skims, gpr, des_exposures, SCULPTOR_RA, SCULPTOR_DEC, 1.0, nside)
        assert int(pix[0]) in healpix, healpix
        assert list(exposures) == [111], exposures
    print("self-test ok: sculptor8deg healpix/exposure selection")


MAX_EXPOSURES = 3000  # ponytail: needed-exposure cap; the RA60box SN-field pixels (4400-5200) OOM/timed out


def _skip_crowded(healpixels, exp_ra, exp_dec, expnum, skimmed, nside, max_exposures, skipped_output=None):
    """Drop (with a warning) healpixels needing more than max_exposures skimmed exposures.

    These (the DES SN fields, ~5000 exposures) blew past 256 GB in packing or the PM time limit in
    PM_RA60box, so they are skipped here and listed in skipped_output to be run separately later.
    """
    from highpm.detection_packaging import get_exposures_near_healpix

    n = np.array([len(set(get_exposures_near_healpix(int(h), exp_ra, exp_dec, expnum, nside=nside).tolist()) & skimmed)
                  for h in healpixels], dtype=int)
    big = n > max_exposures
    if big.any():
        print(f"WARNING: skipping {big.sum()} healpixel(s) needing > {max_exposures} exposures "
              f"(run these separately later): " + ", ".join(f"{h} ({k})" for h, k in zip(healpixels[big], n[big])),
              file=sys.stderr)
        if skipped_output:
            os.makedirs(os.path.dirname(os.path.abspath(skipped_output)), exist_ok=True)
            np.savetxt(skipped_output, np.c_[healpixels[big], n[big]], fmt="%d", header="healpix n_exposures_needed")
    return healpixels[~big]


def _build(skims_path, gpr_path, des_exposures, ra, dec, radius_deg, nside, complete_only=False,
           healpixels=None, max_exposures=MAX_EXPOSURES, skipped_output=None):
    if healpixels is None:
        healpixels = _disc_pixels(nside, ra, dec, radius_deg)
    healpixels = np.asarray(healpixels)

    expnum, exp_ra, exp_dec = exposure_radec(read_exposure_table(des_exposures))
    available = _intersect_exposures(skims_path, gpr_path)
    if max_exposures:
        healpixels = _skip_crowded(healpixels, exp_ra, exp_dec, expnum, _skimmed_expnums(skims_path),
                                   nside, max_exposures, skipped_output)

    if complete_only:
        # Keep only healpixels whose every skimmed exposure has a GPR file, and
        # only the exposures those healpixels need. Exposures with no skim
        # can't be processed by anyone, so they don't count against a healpix.
        from highpm.detection_packaging import get_exposures_near_healpix

        skimmed = _skimmed_expnums(skims_path)
        avail = set(available.tolist())
        kept, needed_sets = [], []
        for h in healpixels:
            need = set(get_exposures_near_healpix(int(h), exp_ra, exp_dec, expnum, nside=nside).tolist()) & skimmed
            if need and need <= avail:
                kept.append(int(h))
                needed_sets.append(need)
        healpixels = np.array(kept, dtype=healpixels.dtype)
        exposures = np.array(sorted(set().union(*needed_sets)) if needed_sets else [], dtype=int)
        return healpixels, exposures

    needed = exposures_for_healpixels(healpixels, expnum, exp_ra, exp_dec, nside)
    exposures = np.array(sorted(set(needed.tolist()) & set(available.tolist())), dtype=int)
    return healpixels, exposures


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
        sys.exit(0)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skims-path", required=True)
    parser.add_argument("--gpr-path", required=True)
    parser.add_argument("--des-exposures", required=True,
                         help="Exposure metadata table (FITS/HDF5) with expnum + ra/dec or pole.")
    parser.add_argument("--ra", type=float, default=SCULPTOR_RA, help="Center RA in degrees (default: Sculptor).")
    parser.add_argument("--dec", type=float, default=SCULPTOR_DEC, help="Center Dec in degrees (default: Sculptor).")
    parser.add_argument("--radius", type=float, default=8.0, help="Disc radius in degrees (default 8.0).")
    parser.add_argument("--nside", type=int, default=32, help="HEALPix nside (default 32).")
    parser.add_argument("--healpix-output", required=True)
    parser.add_argument("--exposures-output", required=True)
    parser.add_argument("--complete-only", action="store_true",
                        help="Only keep healpixels whose exposures are all in --gpr-path, "
                             "and only the exposures those healpixels need.")
    parser.add_argument("--healpix", type=lambda s: [int(x) for x in s.split(",")],
                        help="Comma-separated healpix ids to use instead of the --ra/--dec/--radius disc.")
    parser.add_argument("--box", type=float, nargs=4, metavar=("RA_MIN", "RA_MAX", "DEC_MIN", "DEC_MAX"),
                        help="Use healpixels with any area in this RA/Dec box (deg; RA may wrap, "
                             "e.g. -15 15) instead of the --ra/--dec/--radius disc.")
    parser.add_argument("--max-exposures", type=int, default=MAX_EXPOSURES,
                        help=f"Skip (with a warning) healpixels needing more than this many exposures "
                             f"(default {MAX_EXPOSURES}; 0 disables). They are listed in --skipped-output.")
    parser.add_argument("--skipped-output", help="Text file listing skipped healpixels and their exposure counts "
                                                 "(default: next to --healpix-output).")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.skipped_output is None:
        args.skipped_output = os.path.splitext(args.healpix_output)[0] + "_skipped_crowded.txt"

    if args.healpix is not None and args.box is not None:
        parser.error("--healpix and --box are mutually exclusive")
    if args.box is not None:
        args.healpix = _box_pixels(args.nside, *args.box)
        region = f"with area in RA/Dec box {args.box}"
    elif args.healpix is not None:
        region = "from --healpix"
    else:
        region = f"{args.radius} deg around ({args.ra}, {args.dec})"

    healpixels, exposures = _build(
        args.skims_path, args.gpr_path, args.des_exposures,
        args.ra, args.dec, args.radius, args.nside, args.complete_only,
        args.healpix, args.max_exposures, args.skipped_output,
    )
    if len(exposures) == 0:
        raise SystemExit(
            f"No exposures for healpixels {region} overlap "
            f"both {args.skims_path} and {args.gpr_path}."
        )

    os.makedirs(os.path.dirname(args.healpix_output), exist_ok=True)
    os.makedirs(os.path.dirname(args.exposures_output), exist_ok=True)
    np.save(args.healpix_output, healpixels)
    np.save(args.exposures_output, exposures)
    print(f"{len(healpixels)} healpixels (nside {args.nside}, {region}) saved to {args.healpix_output}")
    print(f"{len(exposures)} exposures saved to {args.exposures_output}")
