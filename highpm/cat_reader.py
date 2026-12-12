"""
This module provides functions to read and clean catalog data from FITS files.
"""

import os

import fitsio
import numpy as np
from astropy.time import Time

from highpm.detection_packaging import (
    exclusion_region_mask,
    load_exclusion_regions,
    load_exposure_radec,
)
from highpm.friends_of_friends import query_pairs_groups
from highpm.gnomonic_converter import projectGnomonic
from highpm.pmfit import error_size
from highpm.utils import arborist


def read_cat_header(filename):
    """Reads the header data from a catalog file.

    Parameters
    ----------
    filename : str
        The path to the catalog file to be read.
    Returns
    -------
    header : dict
        The metadata header of the catalog file as a dictionary.
    """

    header = fitsio.read_header(filename, ext=1)
    return header


def read_cat_data(filename):
    """Reads catalog data from a file using fitsio.

    Parameters
    ----------
    filename : str
        Path to the file containing the catalog data.
    Returns
    -------
    cat : np.ndarray
        The catalog data read from the specified file.
    """

    cat = fitsio.read(filename, ext=1)
    return cat


# Per-band (n1, t1, n2, t2, n3, t3) of the single-epoch classifier, fit to the DES Y6
# Gold coadd EXT_MASH by scripts/calibrate_single_epoch_class.py.
SINGLE_EPOCH_CLASS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data", "single_epoch_class.fits"
)
# The DES WAVG classifier's (n1, t1, n2, t2, n3, t3).
WAVG_CLASS_PARAMS = (3.0, 0.005, 1.0, 0.003, -0.5, 0.001)
_single_epoch_params = None


def extended_class(spread_model, spread_model_error, params, sme_max=None):
    """DES-style extended classifier,
    [SM + n1 SME > t1] + [SM + n2 SME > t2] + [SM + n3 SME > t3], with
    params = (n1, t1, n2, t2, n3, t3) (scalars or arrays matching SM). With
    sme_max, detections with SME > sme_max are too uncertain to classify and
    are failures (-9), which clean_cat keeps.

        0 : High-confidence stars
        1 : Likely stars
        2 : Likely galaxies
        3 : High-confidence galaxies
       -9 : Failures
    """
    n1, t1, n2, t2, n3, t3 = params
    extend_val = ((spread_model + n1 * spread_model_error) > t1) * 1
    extend_val += ((spread_model + n2 * spread_model_error) > t2) * 1
    extend_val += ((spread_model + n3 * spread_model_error) > t3) * 1

    extend_val[spread_model == -1] = -9
    extend_val[(spread_model == 0) & (spread_model_error == 0)] = -9
    extend_val[(spread_model == 1) & (spread_model_error == 1)] = -9
    if sme_max is not None:
        extend_val[spread_model_error > sme_max] = -9
    return extend_val


def wavg_extended_class_y6a2(spread_model, spread_model_error):
    """DES DR2 extended classifier for stars and galaxies using WAVG quantities
    (classes as in extended_class). Its thresholds assume averaged SPREAD_MODEL
    errors; on single-epoch detections use single_epoch_extended_class.

    Parameters
    ----------
    spread_model      : SExtractor spread model value in a band
    spread_model_error: SExtractor spread model error in a band

    Returns
    -------
    extended_class    : Extended classifier output
    """
    return extended_class(spread_model, spread_model_error, WAVG_CLASS_PARAMS)


def single_epoch_extended_class(spread_model, spread_model_error, band):
    """The DES extended classifier's form refit per band for single-epoch
    detections, whose SPREADERR_MODEL is several times the WAVG one: with the
    WAVG thresholds the +SPREADERR terms alone make faint true stars class 2.
    Fit so single-epoch classes 0-3 reproduce the coadd EXT_MASH 0, 1, 2, 3-4
    (scripts/calibrate_single_epoch_class.py); classes as in extended_class.
    Detections with SPREADERR_MODEL above the band's sme_max, where coadd stars
    and galaxies can no longer be told apart, are failures (-9) and pass
    clean_cat, like any detection that can't be classified."""
    global _single_epoch_params
    if _single_epoch_params is None:
        t = fitsio.read(SINGLE_EPOCH_CLASS_PATH)
        _single_epoch_params = {
            str(r["band"]).strip(): tuple(float(r[k]) for k in ("n1", "t1", "n2", "t2", "n3", "t3", "sme_max"))
            for r in t
        }
    band = np.char.strip(np.asarray(band).astype(str))
    params = np.full((7, len(band)), np.nan)
    for b, p in _single_epoch_params.items():
        params[:, band == b] = np.array(p)[:, None]
    if np.any(np.isnan(params[0])):
        # RuntimeError, not ValueError: clean_cat treats ValueError as "column missing" and skips the cut
        raise RuntimeError(f"no single-epoch class parameters for bands {set(band[np.isnan(params[0])])}")
    return extended_class(spread_model, spread_model_error, params[:6], sme_max=params[6])


def detprob_logit(m, params):
    """
    logit function
    params = (m50, k, c)

    Arguments:
    - m: magnitude argument
    - params: tuple with m50, k and c
    """
    m50, k, c = params
    logit = c / (1 + np.exp(k * (m - m50)))
    return logit


def flux_to_mag(expnum, ccdnum, flux, zeropoint_cat):

    zp_keys = np.core.records.fromarrays(
        [zeropoint_cat["EXPNUM"], zeropoint_cat["CCDNUM"]],
        names=["expnum", "ccdnum"],
    )

    flux_keys = np.core.records.fromarrays(
        [expnum, ccdnum],
        names=["expnum", "ccdnum"],
    )

    sort_idx = np.argsort(zp_keys)
    indices = np.searchsorted(zp_keys[sort_idx], flux_keys)

    zp_mag = zeropoint_cat["MAG_ZERO"][indices]

    mag = -2.5 * np.log10(flux) + zp_mag

    return mag


def completeness_limit(
    expnum_arr, mag_arr, completeness_cat, completeness_threshold=0.05
):
    unique_expnum = np.unique(expnum_arr)

    cat_mask = np.isin(completeness_cat["expnum"], unique_expnum)

    completeness_subcat = completeness_cat[cat_mask]

    completeness_mask = np.ones_like(expnum_arr, dtype=bool)

    for expnum in unique_expnum:
        try:
            expnum_mask = expnum_arr == expnum
            params = (
                completeness_subcat["m50"][completeness_subcat["expnum"] == expnum][0],
                completeness_subcat["k"][completeness_subcat["expnum"] == expnum][0],
                completeness_subcat["c"][completeness_subcat["expnum"] == expnum][0],
            )
            mag = mag_arr[expnum_arr == expnum]
            prob = detprob_logit(mag, params)
            completeness_mask[expnum_mask] = prob > completeness_threshold
        except IndexError:
            print(f"Warning: expnum {expnum} not found in completeness catalog.")
            continue

    # Include all invalid magnitudes
    completeness_mask[mag_arr < 0] = True
    completeness_mask[mag_arr > 50] = True

    return completeness_mask


def clean_cat(catname, config=None, completeness_cat=None, completeness_threshold=0.05,
              real_mask=None):
    """Cleans a catalog by applying quality cuts on specific columns.

    Filters the input catalog based on the following criteria:
    - 'FLAGS' column values less than 4.
    - 'IMAFLAGS_ISO' column values equal to 0.
    - Absolute value of 'SPREAD_MODEL' less than three times 'SPREADERR_MODEL',
        if these columns exist. If not, skips this cut and prints a warning.
    - 'TRAP_FLAG' column is False, if the column exists. If not, skips this
        cut and prints a warning.
    - If `config['exclusion_regions_file']` is set, drops detections falling
        inside any known-problematic-source ellipse it lists, in RA/Dec (see
        `highpm.detection_packaging.exclusion_region_mask`), skipped with a
        warning if 'BEST_RA'/'BEST_DEC' are missing.
    - If `config['max_exposures_per_month']` is set, caps exposures per
        colocated-pointing cluster per calendar month (see
        `thin_exposures_by_pointing`).
    Parameters
    ----------
    catname : numpy.ndarray
            Input catalog containing at least the columns 'FLAGS' and
            'IMAFLAGS_ISO'. For additional filtering, should also contain
            'SPREAD_MODEL' and 'SPREADERR_MODEL'.
    config : dict, optional
            Pipeline config. If it sets 'max_exposures_per_month', also
            requires 'ra0'/'dec0' and either 'exposures_file' or the
            $DES_EXPOSURES env var (a pixmappy exposures table). If it sets
            'max_isolated_fraction', drops exposures whose detections are
            mostly isolated (see `isolated_exposure_mask`).
    real_mask : numpy.ndarray of bool, optional
            Which rows are real detections (False for injected fakes), so
            the isolated-exposure rule is decided on the real detections
            alone and the real and injection runs drop the same exposures.
            Default: every row is real.
    Returns
    -------
    cleancat : same type as `catname`
            The filtered catalog after applying the quality cuts.
    Raises
    ------
    KeyError
            If 'SPREAD_MODEL' or 'SPREADERR_MODEL' columns are missing, the
            function skips the related cut and prints a warning instead.
    """

    cleanmask = np.logical_and(catname["FLAGS"] < 4, catname["IMAFLAGS_ISO"] == 0)

    try:
        # cleanmask &= np.abs(catname["SPREAD_MODEL"]) < 3 * catname["SPREADERR_MODEL"]

        # Single-epoch refit of the DES classifier (the WAVG thresholds call
        # most faint single-epoch stars class 2 from SPREADERR_MODEL alone).
        extval = single_epoch_extended_class(
            catname["SPREAD_MODEL"], catname["SPREADERR_MODEL"], catname["BAND"]
        )
        # ponytail: extval<=1 (high-confidence + likely star, -9 failures
        # still pass through same as before) instead of just !=3 -- crowded
        # Sculptor-core groups were found to be dominated by extval==2
        # ("likely galaxy") detections (e.g. one 239-detection group was only
        # 34% extval==0), inflating friends-of-friends large-group counts
        # with astrometrically noisy extended/blended sources this pipeline
        # isn't trying to measure proper motions for anyway.
        cleanmask &= extval <= 1

        # print(np.sum(cleanmask), "detections after Spread Model cleaning.")

        # mags = flux_to_mag(
        #     catname["EXPNUM"], catname["CCDNUM"], catname["FLUX_AUTO"], zp_cat
        # )

        # cleanmask &= completeness_limit(
        #     catname["EXPNUM"],
        #     mags,
        #     completeness_cat,
        #     completeness_threshold,
        # )

    except (KeyError, ValueError):
        # KeyError: astropy Table/dict-like. ValueError: plain numpy structured
        # array (what fitsio.read actually returns) raises this instead on a
        # missing field.
        print("No Spread Model cleaning...")

    try:
        cleanmask &= ~catname["TRAP_FLAG"]
    except (KeyError, ValueError):
        print("No Trap Flag cleaning...")

    exclusion_regions_file = None if config is None else config.get("exclusion_regions_file")
    if exclusion_regions_file is not None:
        try:
            regions = load_exclusion_regions(exclusion_regions_file)
            cleanmask &= exclusion_region_mask(
                catname["BEST_RA"], catname["BEST_DEC"], regions
            )
        except (KeyError, ValueError):
            print("No exclusion-region cleaning (missing BEST_RA/BEST_DEC)...")

    # Before thinning, so the thinning picks among the good exposures.
    max_iso = None if config is None else config.get("max_isolated_fraction")
    if max_iso is not None and cleanmask.any():
        try:
            cleanmask &= isolated_exposure_mask(
                catname, cleanmask, config["modest"]["linklength"], max_iso, real_mask
            )
        except (KeyError, ValueError):
            print("No isolated-exposure cleaning (missing XI/ETA/EXPNUM)...")

    max_exp_per_month = None if config is None else config.get("max_exposures_per_month")
    if max_exp_per_month is not None:
        exposures_file = config.get("exposures_file") or os.environ["DES_EXPOSURES"]
        expnum, ra, dec = load_exposure_radec(exposures_file)
        zeros = np.zeros_like(ra)
        xi, eta, *_ = projectGnomonic(ra, dec, zeros, zeros, config["ra0"], config["dec0"])
        expnum = expnum.tolist()
        pointing_xi = dict(zip(expnum, xi.tolist()))
        pointing_eta = dict(zip(expnum, eta.tolist()))
        # Thin (and rank exposures) on only the detections that survived the
        # cuts above -- the same set the modest/fast movers will see.
        if cleanmask.any():
            cleanmask[cleanmask] = thin_exposures_by_pointing(
                catname[cleanmask],
                max_exp_per_month,
                pointing_xi,
                pointing_eta,
                config.get("pointing_linklength_arcmin", 5.0),
            )

    return cleanmask


def isolated_exposure_mask(cat, use, linklength_arcsec, max_fraction, real_mask=None):
    """Mask (one bool per row of cat) that is False for every detection of an
    exposure whose detections are mostly isolated in this catalog.

    A detection is isolated if no other used detection, from any exposure,
    lies within linklength_arcsec (modest.linklength) -- exactly a singleton
    of the modest friends-of-friends grouping. A good exposure has a few
    percent isolated whatever the stellar density, because it sees the same
    stars as the other exposures of the same sky; exposures catalogued with a
    bad background are mostly spurious detections (seen: 51-90% isolated, vs
    <~13% for good ones). Those can never form slow movers and flood the
    fast-mover search, so they are dropped whole when the isolated fraction of
    their used, real detections exceeds max_fraction.
    """
    ref = use if real_mask is None else use & real_mask
    idx = np.flatnonzero(ref)
    if len(idx) < 2:
        return np.ones(len(cat), dtype=bool)
    tree = arborist(cat["XI"][idx], cat["ETA"][idx])
    dist, _ = tree.query(tree.data, k=2, workers=-1)
    isolated = dist[:, 1] > linklength_arcsec / 3600.0
    expnum, inv = np.unique(cat["EXPNUM"][idx], return_inverse=True)
    frac = np.bincount(inv, weights=isolated) / np.bincount(inv)
    bad = frac > max_fraction
    print(f"Isolated-exposure cut (>{max_fraction:.0%} isolated): dropping {bad.sum()} of "
          f"{len(expnum)} exposures, {np.bincount(inv)[bad].sum()} detections"
          + (": " + ", ".join(f"{e} ({f:.0%})" for e, f in zip(expnum[bad], frac[bad])) if bad.any() else ""))
    return ~np.isin(cat["EXPNUM"], expnum[bad])


def thin_exposures_by_pointing(
    cat,
    max_exposures_per_month,
    pointing_xi,
    pointing_eta,
    linklength_arcmin=5.0,
    err_band_arcsec=(0.005, 0.05),
):
    """Cap exposures per colocated-pointing cluster per calendar month,
    keeping the astrometrically best ones.

    Dithered campaigns (many exposures re-pointed by a few arcsec/arcmin
    within a few nights) add little proper-motion baseline but combinatorially
    inflate friends-of-friends group sizes. Exposures are first split by
    calendar month; within each month, exposures are clustered by pointing via
    friends-of-friends on each exposure's true pointing center
    (`pointing_xi`/`pointing_eta`, from the pixmappy DELVE exposures table,
    not the exposure's own detections) with `linklength_arcmin`. Any resulting
    month-cluster with more than `max_exposures_per_month` exposures is
    thinned down to that many, keeping the exposures with the lowest median
    error_size() among their own detections that fall within
    `err_band_arcsec` (this pipeline's typical-precision band, not
    implausibly tight or noisy outliers). Month-clusters at or under the cap
    are left untouched.

    An exposure with no detections inside err_band_arcsec can't be ranked by
    this criterion and is treated as worst (its rank key is +inf), so it is
    dropped first if its month-cluster ends up over the cap.

    Parameters
    ----------
    cat : np.ndarray
        Catalog with 'EXPNUM', 'MJD', 'BEST_RA_ERR', 'BEST_DEC_ERR',
        'BEST_RA_DEC_CORR'.
    max_exposures_per_month : int
        Maximum exposures to keep per pointing cluster per calendar month.
    pointing_xi, pointing_eta : dict[int, float]
        Exposure pointing center, in the same gnomonic (XI, ETA) frame as
        `cat`, keyed by EXPNUM. Must cover every EXPNUM in `cat`. See
        `highpm.detection_packaging.load_exposure_radec` +
        `highpm.gnomonic_converter.projectGnomonic` to build these from a
        pixmappy exposures table.
    linklength_arcmin : float, optional
        Friends-of-friends linking length, in arcmin, used to cluster
        exposure pointings. Default 5.0.
    err_band_arcsec : tuple of (float, float), optional
        (low, high) error_size band in arcsec used for the ranking median.
        Default (0.005, 0.05) = 5-50 mas.

    Returns
    -------
    keepmask : np.ndarray of bool, shape (len(cat),)
        True for every detection whose exposure survives thinning.
    """
    sigma = error_size(cat)
    expnum = cat["EXPNUM"]

    unique_expnum, first_idx = np.unique(expnum, return_index=True)
    unique_mjd = cat["MJD"][first_idx]

    xi_centroid = np.array([pointing_xi[exp] for exp in unique_expnum])
    eta_centroid = np.array([pointing_eta[exp] for exp in unique_expnum])

    dt = Time(unique_mjd, format="mjd").datetime
    year_month = [(d.year, d.month) for d in dt]

    months = {}
    for i, key in enumerate(year_month):
        months.setdefault(key, []).append(i)

    lo, hi = err_band_arcsec
    rank_key = np.full(len(unique_expnum), np.inf, dtype=np.float64)
    for i, exp in enumerate(unique_expnum):
        exp_sigma = sigma[expnum == exp]
        band_sigma = exp_sigma[(exp_sigma > lo) & (exp_sigma < hi)]
        if len(band_sigma) > 0:
            rank_key[i] = np.median(band_sigma)

    kept_expnums = []
    for month_idxs in months.values():
        month_idxs = np.asarray(month_idxs)
        pointing_tree = arborist(xi_centroid[month_idxs], eta_centroid[month_idxs])
        pointing_groups = query_pairs_groups(pointing_tree, linklength_arcmin / 60.0)
        for local_idxs in pointing_groups:
            idxs = month_idxs[local_idxs]
            if len(idxs) <= max_exposures_per_month:
                kept_expnums.append(unique_expnum[idxs])
            else:
                order = np.argsort(rank_key[idxs], kind="stable")
                keep_idxs = idxs[order[:max_exposures_per_month]]
                kept_expnums.append(unique_expnum[keep_idxs])

    kept_expnums = np.concatenate(kept_expnums)

    return np.isin(expnum, kept_expnums)
