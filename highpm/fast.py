import heapq
import warnings
from multiprocessing import get_context

import numpy as np
from scipy import spatial as spspace
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.cluster import DBSCAN
from sklearn.exceptions import EfficiencyWarning

from .multithreader import multi_fit5d
from .pmfit import err2cov
from .utils import (
    arborist,
    chunked_pairs,
    filter_list,
    link_pairs as _link_pairs,
    new_posvel,
    pair_parallax_shift,
    season_subsample,
)

# =============================================================================
# Fast mover algorithm
# =============================================================================


def _clean_overlapping_sets(cands, min_overlap):
    """Merge overlapping candidate sets (the original O(n^2) loop, on copies).

    For each i, for j >= i in increasing order, with small the shorter of
    c[i], c[j] (ties -> i): if |ci & cj| / |small| > min_overlap, then
    c[small] = ci | cj. Sets are mutated as the loops go.

    Kept as the plain loop on purpose: on real dense partitions (thousands of
    candidates sharing ~1k detections, nearly all merging) it was faster than
    inverted-index and sparse-matrix versions that skip non-sharing pairs,
    because each pair costs only O(min(len)) here. Speed comes from running
    the partitions in parallel (_clean_partitions).
    """
    pc = [set(c) for c in cands]
    n = len(pc)
    for i in range(n):
        for j in range(i, n):
            small = i if len(pc[i]) <= len(pc[j]) else j
            if len(pc[i] & pc[j]) / len(pc[small]) > min_overlap:
                pc[small] = pc[i] | pc[j]
    return pc


def _clean_overlapping_sets_indexed(cands, min_overlap, units=None):
    """Same result as _clean_overlapping_sets (exactly), but only pairs that
    share a detection are compared. Fast when sharing is sparse, as across
    sub-pixel units; slower than the plain loop on dense partitions.

    For each i, in increasing j > i: if overlap = |ci & cj| / |smaller| >
    min_overlap, the smaller set (ties -> i) is replaced by the union. Sets are
    mutated as the loops go. Pairs sharing no detection have overlap 0 and can
    never merge (min_overlap >= 0), so only j's sharing a detection with the
    *current* set i are visited, found via an inverted index
    detection -> positions and a heap of pending j's. When set i grows, newly
    sharing j's beyond the current position are queued; j's below it are not
    revisited (the original compared them already, at overlap 0).
    If units is given (one label per candidate), pairs with the same label
    are never compared.
    Inputs are not mutated. Empty sets never merge (the original would raise
    ZeroDivisionError on them).
    """
    cands = [set(c) for c in cands]
    n = len(cands)
    index = {}
    for k, c in enumerate(cands):
        for d in c:
            lst = index.get(d)
            if lst is None:
                index[d] = {k}
            else:
                lst.add(k)

    for i in range(n):
        queued = set()
        for d in cands[i]:
            queued.update(index[d])
        heap = [k for k in queued if k > i]
        heapq.heapify(heap)
        queued = set(heap)
        while heap:
            j = heapq.heappop(heap)
            if units is not None and units[i] == units[j]:
                continue
            ci, cj = cands[i], cands[j]
            small = i if len(ci) <= len(cj) else j
            overlap = len(ci & cj) / len(cands[small])
            if overlap > min_overlap:
                union = ci | cj
                new = union - cands[small]
                for d in new:
                    index[d].add(small)
                cands[small] = union
                if small == i:
                    # set i grew: j's beyond the current one that now share
                    for d in new:
                        for k in index[d]:
                            if k > j and k not in queued:
                                queued.add(k)
                                heapq.heappush(heap, k)
    return cands


def cleanOverlapping(partition, fast_candidates, config):
    partition_candidates = [
        fast_candidates[partition[i]] for i in range(len(partition))
    ]
    return _clean_overlapping_sets(partition_candidates, config["min_overlap"])


def _clean_worker(args):
    cands, min_overlap = args
    return _clean_overlapping_sets(cands, min_overlap)


def _clean_partitions(partitions, fast_candidates, config, force_pool=False):
    """cleanOverlapping over every partition, in parallel when worthwhile.
    Returns a list (one entry per partition, in order) of cleaned set lists."""
    jobs = [
        [fast_candidates[p] for p in part] for part in partitions
    ]
    n_nonempty = sum(1 for j in jobs if len(j) > 0)
    total = sum(len(j) for j in jobs)
    use_pool = force_pool or (n_nonempty > 1 and total >= 10000)
    if not use_pool:
        return [_clean_overlapping_sets(j, config["min_overlap"]) for j in jobs]
    # Explicit close()+join() rather than `with Pool` (terminate()); see the
    # comment in multithreader.py.
    pool = get_context("fork").Pool(
        processes=max(1, min(config["cores"], len(jobs)))
    )
    try:
        return pool.map(
            _clean_worker, [(j, config["min_overlap"]) for j in jobs], chunksize=1
        )
    finally:
        pool.close()
        pool.join()


def _fast_candidates(cat, config):
    """Candidate-finding stage of the fast-mover search: pair, cluster in 4D,
    merge overlapping candidates. Returns (fast_pm_obj, raw_pairs, season_frac)
    where fast_pm_obj is a list of detection-index lists into `cat`, or None
    if no pairs/clusters survived (nothing to fit)."""
    x = np.array(cat["XI"], dtype=np.float64) * 3600.0
    y = np.array(cat["ETA"], dtype=np.float64) * 3600.0
    t = np.array(cat["MJD"], dtype=np.float64) / 365.2425

    cov_xy = err2cov(cat)

    # ponytail: a single object observed in every exposure of every season
    # contributes C(D,2) same-object pairs to stage 1, and those pairs then
    # cluster on top of each other in stage 2 (same true PM) for another
    # ~O(D^2) blowup -- season_sample_frac<1 randomly thins detections within
    # each season before pairing, capping D per season without touching
    # min_dt/min_sep (which don't discriminate against a real mover's own
    # cross-season pairs).
    #
    # pair_budget, if set, picks that fraction on the fly: count_neighbors()
    # gets the exact raw pairlength-pair count in one cheap O(n log n) tree
    # pass (no pair list materialized), and since independently thinning
    # detections at rate f drops pair count ~f^2, f = sqrt(budget/raw) is the
    # frac that lands near budget. A static season_sample_frac still wins if
    # set below the auto value. Both branches record what was actually used
    # back into config["fast"], which insert_header() writes verbatim into
    # this run's *_movers FITS header for after-the-fact auditing.
    full_tree = arborist(x, y)
    n = len(x)
    raw_pairs = int((full_tree.count_neighbors(full_tree, config["fast"]["pairlength"]) - n) // 2)

    pair_budget = config["fast"].get("pair_budget")
    season_frac = config["fast"].get("season_sample_frac", 1.0)
    if pair_budget and raw_pairs > pair_budget:
        auto_frac = float(np.sqrt(pair_budget / raw_pairs))
        season_frac = min(season_frac, auto_frac)

    if season_frac < 1.0:
        rng = np.random.default_rng(config["fast"].get("season_sample_seed"))
        gap_days = config["fast"].get("season_gap", 0.25) * 365.2425
        subset_idx = season_subsample(cat["MJD"], gap_days, season_frac, rng=rng)
        print(
            f"fast_movers: {raw_pairs} raw pairlength pairs estimated, "
            f"season subsampling kept {len(subset_idx)}/{n} detections "
            f"for pairing (frac={season_frac:.3f})",
            flush=True,
        )
        fast_tree = arborist(x[subset_idx], y[subset_idx])
    else:
        subset_idx = np.arange(n)
        fast_tree = full_tree

    # ponytail: process query points in batches so we never hold every raw
    # pair from the dense field in memory -- only pairs that survive the
    # min_sep/max_sep proper-motion cut (a small fraction) are accumulated.
    batch_size = config["fast"].get("pair_batch_size", 20_000)
    workers = config.get("cores", 1)

    # Parallax enters linking as one bounded free parameter: two pairs link if
    # some parallax in [0, plx_max] puts them within eps (_link_pairs).
    plx_max = float(config["fast"].get("plx_max", 0.0) or 0.0)
    if plx_max > 0:
        par_x = np.array(cat["PAR_XI"], dtype=np.float64)
        par_y = np.array(cat["PAR_ETA"], dtype=np.float64)

    pairs_kept, posvel_kept, cov_kept, g_kept = [], [], [], []
    for i_idx, j_idx in chunked_pairs(
        fast_tree, config["fast"]["pairlength"], batch_size, workers=workers
    ):
        i_idx = subset_idx[i_idx]
        j_idx = subset_idx[j_idx]
        pairs = np.stack([i_idx, j_idx], axis=1)
        posvel, cov_batch, dt, good_pairs = new_posvel(pairs, x, y, t, cov_xy, config)
        pairs = pairs[good_pairs]

        # A short dt gives a huge cov_vx ~ err^2/dt^2 (new_posvel), which makes
        # the pair's Mahalanobis distance to *everything* forgiving in stage 2
        # -- min_dt was declared as required config but never actually enforced,
        # letting short-baseline pairs act as universal connectors.
        # ponytail: a handful of detections carry NaN/inf position or error
        # columns (bad upstream fits); drop any pair touched by one here so
        # the KDTree built from posvel below never sees a non-finite value.
        finite = np.all(np.isfinite(posvel), axis=1) & np.all(np.isfinite(cov_batch), axis=1)
        if plx_max > 0:
            g_batch = pair_parallax_shift(pairs, t, par_x, par_y, config)
            finite &= np.all(np.isfinite(g_batch), axis=1)
        keep = finite & (dt >= config["fast"]["min_dt"]) & np.logical_and(
            np.hypot(posvel[:, 2], posvel[:, 3]) > config["fast"]["min_sep"],
            np.hypot(posvel[:, 2], posvel[:, 3]) < config["fast"]["max_sep"],
        )
        if np.any(keep):
            pairs_kept.append(pairs[keep])
            posvel_kept.append(posvel[keep])
            cov_kept.append(cov_batch[keep])
            if plx_max > 0:
                g_kept.append(g_batch[keep])

    if not pairs_kept:
        # ponytail: no pairs (empty/sparse catalog) -> no fast movers, nothing to fit
        return None, raw_pairs, season_frac

    fast_pairs = np.concatenate(pairs_kept)
    fast_posvel = np.concatenate(posvel_kept)
    cov = np.concatenate(cov_kept)
    print(f"fast_movers: {len(fast_pairs)} candidate pairs after pm cut", flush=True)

    fast_g = np.concatenate(g_kept) if plx_max > 0 else None
    links = _link_pairs(
        fast_posvel, cov, config["fast"]["eps"], config["fast"].get("eps_pad", 3.0),
        batch_size, workers, g=fast_g, plx_max=plx_max,
    )
    if links is None:
        return None, raw_pairs, season_frac
    i_idx, j_idx, D = links
    print(f"fast_movers: {len(i_idx)} candidate pairs after eps cut", flush=True)

    rows = np.concatenate([i_idx, j_idx])
    cols = np.concatenate([j_idx, i_idx])
    data = np.concatenate([D, D])

    D_sparse = coo_matrix(
        (data, (rows, cols)), shape=(len(fast_posvel), len(fast_posvel))
    )

    D_sparse = csr_matrix(D_sparse)

    # DBSCAN re-adds the diagonal to the sparse graph, which unsorts it and
    # makes sklearn warn on every call (it sorts internally); silence that.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EfficiencyWarning)
        clustering = DBSCAN(
            eps=config["fast"]["eps"],
            min_samples=config["fast"]["min_pairs"],
            n_jobs=config["cores"],
            metric="precomputed",
        ).fit(D_sparse)

    # Vectorized grouping of indices by cluster label (skip noise label -1)
    obj_list = []
    labels = clustering.labels_
    if labels.size:
        valid_mask = labels != -1
        if np.any(valid_mask):
            valid_indices = np.nonzero(valid_mask)[0]
            valid_labels = labels[valid_mask]

            # Sort by label so equal labels are contiguous, then split once
            order = np.argsort(valid_labels, kind="mergesort")
            sorted_indices = valid_indices[order]
            sorted_labels = valid_labels[order]

            # Find boundaries between different labels
            split_points = np.flatnonzero(np.diff(sorted_labels)) + 1
            groups = np.split(sorted_indices, split_points)

            # Filter groups by required minimum detections
            for g in groups:
                if g.size >= config["n_detections"]:
                    obj_list.append(g.tolist())

    fast_objects = obj_list

    hipm_object_sets = [i for i in fast_objects if len(i) > config["fast"]["min_pairs"]]
    fast_obj = []
    for i in hipm_object_sets:
        temp_object = []
        for j in i:
            detection_pair = [int(fast_pairs[j, 0]), int(fast_pairs[j, 1])]
            temp_object += detection_pair
        fast_obj += [list(np.unique(temp_object))]
    fast_candidates = [set(i) for i in fast_obj if len(i) > config["n_detections"]]

    n_fast_candidates = len(fast_candidates)
    print(n_fast_candidates, "fast candidates found.")

    fast_candidate_ra = []
    fast_candidate_dec = []
    for candidate in fast_candidates:
        candidate = list(candidate)
        candidate_xi = np.median(cat["XI"][candidate])
        candidate_eta = np.median(cat["ETA"][candidate])
        fast_candidate_ra.append(candidate_xi)
        fast_candidate_dec.append(candidate_eta)

    fast_candidate_pos = np.array([fast_candidate_ra, fast_candidate_dec]).T
    fast_candidate_tree = spspace.KDTree(
        fast_candidate_pos, balanced_tree=True, compact_nodes=True
    )
    flat_candidate_tree = fast_candidate_tree.indices

    chunksize = n_fast_candidates // config["cores"]
    remainder = n_fast_candidates % config["cores"]

    sizes = np.full(config["cores"], chunksize)
    sizes[:remainder] += 1

    boundaries = np.cumsum(sizes)[:-1]
    partitions = np.split(flat_candidate_tree, boundaries)

    fast_candidates = _clean_partitions(partitions, fast_candidates, config)
    fast_candidates = [item for sublist in fast_candidates for item in sublist]

    fast_pm_obj = filter_list(fast_candidates)
    return fast_pm_obj, raw_pairs, season_frac


_NSIDE_SUB = 64
_NSIDE_MAX = 512


def _merge_across_units(cands, config, units=None):
    """Cross-unit dedupe, same rule as cleanOverlapping (overlap measured
    against the smaller set; the smaller one absorbs the union; ties go to the
    earlier one), followed by filter_list to drop proper subsets.

    units labels each candidate with the sub-pixel unit it came from; two
    candidates from the same unit are never compared, since each unit was
    already cleaned within its own partitions. Merging them again here, across
    those partitions, is something a whole-pixel run never does, and on
    RA280_ring hp 8230 it removed ~450 real movers faster than 1"/yr.
    Candidates from different units rarely share detections, so the indexed
    version is used.
    """
    return filter_list(_clean_overlapping_sets_indexed(cands, config["min_overlap"], units))


def _fast_candidates_subpixel(cat, config, threshold):
    """Run _fast_candidates on padded healpix sub-pixels (NESTED, nside 64,
    recursively split to at most 512) serially and merge. Returns a list of
    index lists into the full `cat`."""
    import healpy as hp

    from .detection_packaging import healpix_membership_mask
    from .gnomonic_converter import gnomonic_plate2sky

    fcfg = config["fast"]
    ra0, dec0 = config["ra0"], config["dec0"]

    def to_radec(xi, eta):
        out = gnomonic_plate2sky(xi, eta, ra0, dec0)
        return np.asarray(out[0]) % 360.0, np.asarray(out[1])

    xi_all = np.asarray(cat["XI"], dtype=np.float64)
    eta_all = np.asarray(cat["ETA"], dtype=np.float64)
    mjd = np.asarray(cat["MJD"], dtype=np.float64)
    ra, dec = to_radec(xi_all, eta_all)

    # Padding follows the packing script's rule (healpix_membership_mask):
    # the unit's children at a fixed fine nside plus one ring of their
    # neighbours. The fine nside is held at packing's (32*16 = 512), so the
    # border keeps packing's absolute width (~6.9') at every unit nside: the
    # multiplier shrinks as units shrink (8 at nside 64, ..., 1 at 512).
    # Movers whose track extends further than that ring from their median
    # position may be truncated (see the self-check that measures this).
    fine_nside = int(fcfg.get("subpixel_border_nside", 512))
    padded_total = 0

    fine = hp.ang2pix(_NSIDE_MAX, ra, dec, nest=True, lonlat=True)
    order = np.argsort(fine, kind="stable")
    fine_sorted = fine[order]
    log_ratio = int(np.log2(_NSIDE_MAX // _NSIDE_SUB))
    sub_pix = np.unique(fine >> (2 * log_ratio))
    stack = [(_NSIDE_SUB, int(p)) for p in sub_pix[::-1]]

    raw_total, frac_min, n_units, max_nside = 0, 1.0, 0, 0
    kept = []
    kept_unit = []
    while stack:
        nside, pix = stack.pop()
        # Cheap superset via the precomputed nside-512 bins (cost independent
        # of len(cat)): the ring lies within max_pixrad(nside) of the centre
        # plus two child-pixel radii (a neighbour shares a vertex with a child
        # and so lies within 2*max_pixrad of it); 3x for margin.
        vec = hp.pix2vec(nside, pix, nest=True)
        subside = max(1, fine_nside // nside)
        radius = hp.max_pixrad(nside) + 3 * hp.max_pixrad(nside * subside)
        disc = np.sort(hp.query_disc(_NSIDE_MAX, vec, radius, inclusive=True, nest=True))
        lo = np.searchsorted(fine_sorted, disc, side="left")
        hi = np.searchsorted(fine_sorted, disc, side="right")
        has = hi > lo
        sel = np.sort(order[np.concatenate(
            [np.arange(a, b) for a, b in zip(lo[has], hi[has])] or [np.empty(0, int)]
        )])
        # exact membership on the (small) superset only
        if len(sel):
            member = healpix_membership_mask(
                ra[sel], dec[sel], int(hp.nest2ring(nside, pix)), nside, subside
            )
            sel = sel[member]
        if len(sel) > threshold and nside < _NSIDE_MAX:
            shift = 2 * int(np.log2(_NSIDE_MAX // (2 * nside)))
            # children that contain detections of the unit's own pixel
            # (slice of the sorted fine ids, so no O(len(cat)) pass per unit)
            n_own = 4 ** int(np.log2(_NSIDE_MAX // nside))
            a_, b_ = np.searchsorted(fine_sorted, [pix * n_own, (pix + 1) * n_own])
            children = [int(c) for c in np.unique(fine_sorted[a_:b_] >> shift)]
            for c in reversed(children):
                stack.append((2 * nside, c))
            continue

        n_units += 1
        padded_total += len(sel)
        max_nside = max(max_nside, nside)
        n_kept = 0
        if len(sel) >= config["n_detections"]:
            sub = cat[sel]
            cands, raw_pairs, frac = _fast_candidates(sub, config)
            raw_total += raw_pairs
            frac_min = min(frac_min, frac)
            if cands:
                med_xi = np.array([np.median(xi_all[sel[c]]) for c in cands])
                med_eta = np.array([np.median(eta_all[sel[c]]) for c in cands])
                cra, cdec = to_radec(med_xi, med_eta)
                own_pix = hp.ang2pix(nside, cra, cdec, nest=True, lonlat=True)
                for c, op in zip(cands, own_pix):
                    if op == pix:
                        kept.append(set(sel[np.asarray(c, dtype=int)].tolist()))
                        kept_unit.append(n_units)
                        n_kept += 1
            del sub, cands
        print(
            f"fast_movers subpixel: nside={nside} pix={pix} "
            f"padded={len(sel)} kept={n_kept}",
            flush=True,
        )

    fcfg["season_raw_pairs_est"] = raw_total
    fcfg["season_sample_frac_used"] = frac_min
    fcfg["subpixel_n_units"] = n_units
    fcfg["subpixel_max_nside"] = max_nside
    print(
        f"fast_movers subpixel: {n_units} units, padded/total detections = "
        f"{padded_total / len(cat):.2f}",
        flush=True,
    )
    if not kept:
        return []
    return _merge_across_units(kept, config, kept_unit)


def fast_movers(cat, fitter, config):
    """Identify and fit fast-moving objects from a catalog of detections. This
    function processes a catalog of astronomical detections to identify
    candidate fast-moving stars by clustering detection pairs in
    position-proper motion space and fitting their motion parameters.

    Parameters
    ----------
    cat : np.ndarray
        Catalog of detections containing at least the columns "XI", "ETA", and
        "MJD".
    fitter : callable
        Function used to fit the motion parameters of candidate objects.
    config : dict
        Configuration dictionary containing the following keys:
        - 'n_detections': int
            Minimum number of detections required to form a valid candidate
            object.
        - 'mjd_ref': float, optional
            Reference Modified Julian Date for time normalization (default is
            MJD_REF_DEFAULT, the Gaia DR4 epoch J2017.5).
        - 'cores': int, optional
            Number of CPU cores to use for parallel processing. Default is 1.
        - 'chunksize': int, optional
            Size of chunks for parallel processing. Default is 1000.
        - 'fast': dict
            Configuration parameters for fast mover detection, including:
            - 'pairlength': float, optional
                Maximum separation (in arcseconds) for initial detection pairing.
                Default is 20.0.
            - 'eps_pad': float, optional
                Safety margin, in multiples of eps, for the whitened 4D
                linking search radius (covers pairs whose combined variance
                exceeds the pixel's typical value). Default is 3.0.
            - 'min_pairs': int, optional
                Minimum number of detection pairs required for a candidate object.
                Default is 4.
            - 'min_sep': float, optional
                Minimum proper motion (in arcseconds/year) for candidate pair.
                Default is 1.0.
            - 'max_sep': float, optional
                Maximum proper motion (in arcseconds/year) for candidate pair.
                Default is 20.0.
            - 'eps': float, optional
                DBSCAN clustering threshold in 4D space. Default is 3.0.
                pairlength : float, optional
            - 'min_dt': float, optional
                Minimum time difference (in years) between detection pairs.
                Default is 0.8.
            - 'plx_max': float, optional
                Parallax bound in arcsec. Two pairs link if some parallax in
                [0, plx_max] brings them within eps, and candidates are fit
                with parallax flat in [0, plx_max] instead of the Gaussian
                fitting.parallax_prior. Default 0 (no parallax, old behavior).
    Returns
    -------
    fast_pm_arr : list
        List of fitted parameter arrays for each identified fast-moving object.
    Notes
    -----
    - Requires external functions: `err2cov`, `arborist`, `new_posvel`,
      `spspace.KDTree`, `DBSCAN`, `multithreader`, `new_modest_mover`, and
      `multi_fit5d`.
    - The catalog must provide columns for positions ("XI", "ETA") and times
      ("MJD").
    - The function uses DBSCAN clustering to group detection pairs in
      position-proper motion space and fits motion models to each candidate
      object.
    """
    config_reqs = [
        "pairlength",
        "cores",
        "min_pairs",
        "min_sep",
        "max_sep",
        "eps",
        "mjd_ref",
        "min_dt",
        "n_detections",
    ]
    if np.any([key not in config and key not in config["fast"] for key in config_reqs]):
        raise ValueError(f"Missing required config keys: {config_reqs}")

    fcfg = config["fast"]
    threshold = fcfg.get("subpixel_threshold", 1_000_000)

    if len(cat) <= threshold:
        fast_pm_obj, raw_pairs, season_frac = _fast_candidates(cat, config)
        fcfg["season_raw_pairs_est"] = raw_pairs
        fcfg["season_sample_frac_used"] = season_frac
        fcfg["subpixel_n_units"] = 0
        fcfg["subpixel_max_nside"] = 0
        if fast_pm_obj is None:
            return []
    else:
        fast_pm_obj = _fast_candidates_subpixel(cat, config, threshold)

    # partial_new_modest_mover = partial(new_modest_mover, mode="fast")

    # fast_pm_ls = multithreader(partial_new_modest_mover, fast_candidates, cat, config)

    # fast_pm_ls = [i for i in fast_pm_ls if i is not None]
    # fast_pm_obj = []
    # for i in fast_pm_ls:
    #     for j in i:
    #         fast_pm_obj += [j]

    # fast_pm_obj = [i for i in fast_pm_obj if len(i) >= config["n_detections"]]

    # Fit with the same parallax rule the linking used: flat in [0, plx_max]
    # instead of the Gaussian parallax prior used for ordinary stars.
    fit_config = config
    plx_max = float(fcfg.get("plx_max", 0.0) or 0.0)
    if plx_max > 0:
        fit_config = dict(config)
        fit_config["fitting"] = dict(
            config["fitting"], parallax_prior=None, parallax_bounds=(0.0, plx_max)
        )
    fast_pm_arr = multi_fit5d(fitter, fast_pm_obj, cat, fit_config)
    return fast_pm_arr
