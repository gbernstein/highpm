import numpy as np
import scipy.spatial as spspace

# Reference epoch for fitted positions: Gaia DR4's J2017.5 (JD 2457936.875),
# so our positions compare with DR4 without epoch propagation.
GAIA_DR4_MJD = 57936.375
MJD_REF_DEFAULT = GAIA_DR4_MJD


def arborist(xi, eta):
    """Builds a KDTree from the provided xi and eta coordinate arrays.

    Parameters
    ----------
    xi : array_like
        The x-coordinates of the points to be included in the KDTree.
    eta : array_like
        The y-coordinates of the points to be included in the KDTree.

    Returns
    -------
    tree : spspace.KDTree
        A KDTree object constructed from the input coordinates, which can be
        used for efficient spatial queries.

    Notes
    -----
    The input arrays `xi` and `eta` must have the same length. The function
    stacks them as columns to form a 2D array of shape (n_points, 2).
    """
    tree = spspace.KDTree(np.array([xi, eta]).T)
    return tree


def season_labels(mjd, gap_days):
    """Greedy season grouping: a new season starts whenever a point falls
    more than gap_days past its season's first point."""
    order = np.argsort(mjd)
    sm = mjd[order]
    labels_sorted = np.empty(len(sm), dtype=np.int64)
    start, sid, n = 0, 0, len(sm)
    while start < n:
        end = np.searchsorted(sm, sm[start] + gap_days, side="right")
        labels_sorted[start:end] = sid
        sid += 1
        start = end
    labels = np.empty(len(sm), dtype=np.int64)
    labels[order] = labels_sorted
    return labels


def season_subsample(mjd, gap_days, frac, rng=None):
    """Randomly keep `frac` of detections within each season (grouped by
    gap_days), to bound per-season pair combinatorics in dense/crowded
    fast-mover candidate pools. Returns sorted indices into mjd."""
    if frac >= 1.0:
        return np.arange(len(mjd))
    rng = rng if rng is not None else np.random.default_rng()
    labels = season_labels(mjd, gap_days)
    keep = []
    for sid in np.unique(labels):
        idx = np.flatnonzero(labels == sid)
        n_keep = max(1, int(round(len(idx) * frac)))
        keep.append(idx if n_keep >= len(idx) else rng.choice(idx, n_keep, replace=False))
    return np.sort(np.concatenate(keep))


def chunked_pairs(tree, r, batch_size, workers=1):
    """Stream index pairs (i < j) within radius r of a KDTree's own points, a
    batch of query points at a time.

    tree.query_pairs(r) materializes every pair in the dense field at once
    (tens of GB before any downstream filtering) -- this yields the same
    pairs in bounded-size chunks so a caller can filter/discard each batch
    before moving on.
    """
    n = tree.n
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        neighbor_lists = tree.query_ball_point(tree.data[start:stop], r=r, workers=workers)
        counts = np.fromiter((len(nb) for nb in neighbor_lists), dtype=np.int64, count=stop - start)
        if counts.sum() == 0:
            continue
        i_idx = np.repeat(np.arange(start, stop), counts)
        j_idx = np.concatenate(neighbor_lists)
        mask = j_idx > i_idx
        if np.any(mask):
            yield i_idx[mask], j_idx[mask]


def detections_for_removal(pm_arr, config):
    """Identifies and returns detections for removal based on proper motion
    limits. This function processes an array of proper motion fit results and
    their covariances, filtering out detections whose proper motion and
    associated errors fall below specified thresholds.

    Parameters
    ----------
    pm_arr : np.ndarray
        Array of shape (N, ...) where each element contains fit results and
        covariance matrices for proper motion measurements.
    config : dict
        Configuration dictionary containing the following keys:
        - 'pm_lim': float
            The upper limit for the magnitude of proper motion (in mas/yr)
            below which detections are considered for removal.
        - 'pm_err_lim': float
            The upper limit for the error in proper motion (in mas/yr) for both
            RA and Dec components.
    Returns
    -------
    removals : np.ndarray
        Array of detections that meet the criteria for removal. If no
        detections meet the criteria, an empty array is returned.
    Notes
    -----
    - The function multiplies proper motion values and errors by 1000 to
      convert from arcsec/yr to mas/yr.
    - If no detections meet the criteria, a message is printed and an empty
      array is returned.
    """

    if "pm_lim" not in config or "pm_err_lim" not in config:
        print("No proper motion or proper motion error limit set, skipping removal.")
        return np.array([])

    p_fits = np.vstack(pm_arr[:, 0])
    cov = np.linalg.inv(np.stack(pm_arr[:, 1]))

    pmra = 1000 * p_fits[:, 2]
    pmra_err = 1000 * np.sqrt(cov[:, 2, 2])
    pmdec = 1000 * p_fits[:, 3]
    pmdec_err = 1000 * np.sqrt(cov[:, 3, 3])

    to_concat = [
        pm_arr[i][6]
        for i in range(len(pm_arr))
        if np.logical_and(
            abs(pmra_err[i]) < config["pm_err_lim"],
            abs(pmdec_err[i]) < config["pm_err_lim"],
        )
        and np.hypot(pmra[i], pmdec[i]) < config["pm_lim"]
    ]

    try:
        removals = np.concatenate(to_concat)
    except ValueError:  # In case no removals are found
        print("No removals found.")
        removals = np.array([])

    return removals


def filter_list(L):
    """Filters a list of lists by removing any list that is a proper subset of
    another.

    Parameters
    ----------
    L : list of list
        A list containing lists of hashable elements.

    Returns
    -------
    us : list of list
        A list of lists where each list is not a proper subset of any other
        list in the input.

    Examples
    --------
    >>> filter_list([[1, 2], [1], [2], [1, 2, 3]])
    [[1, 2, 3], [1, 2]]
    """

    # Keep only maximal sets (drop any that is a proper subset of another).
    # Process largest-first and test each candidate only against already-kept
    # sets via an inverted index on its rarest element -- the old
    # `any(e < s for s in sets)` was O(n^2) over all pairs.
    sets = sorted({frozenset(e) for e in L}, key=len, reverse=True)
    kept = []
    postings = {}  # element -> indices of kept sets containing it
    us = []
    for e in sets:
        if e:
            rarest = min(e, key=lambda x: len(postings.get(x, ())))
            sub = any(e < kept[k] for k in postings.get(rarest, ()))
        else:
            sub = bool(kept)  # empty set is a proper subset of any non-empty set
        if sub:
            continue
        k = len(kept)
        kept.append(e)
        for x in e:
            postings.setdefault(x, []).append(k)
        us.append(list(e))
    return us


def new_posvel(pairs, x, y, t, cov_xy, config):
    """Compute average positions, proper motions, and their covariances for
     pairs of detections. Given pairs of detection indices, positions, times,
     and covariance matrices, this function calculates the average position and
     proper motion for each pair, along with the associated covariance
     estimates. It also returns the time difference for each pair and a boolean
     mask indicating valid pairs.

     Parameters
     ----------
     pairs : ndarray of shape (N, 2)
         Array of index pairs, where each row contains two indices (i, j)
         referencing detections.
     x : ndarray of shape (M,)
         Array of x positions for each detection.
     y : ndarray of shape (M,)
         Array of y positions for each detection.
     t : ndarray of shape (M,)
         Array of observation times.
     cov_xy : ndarray of shape (M, 3)
         Covariance matrix for each detection, where the first column is the
         variance in x and the second column is the variance in y.
     config : dict
         Configuration dictionary containing the following keys:
         - 'mjd_ref': float, optional
             Reference time (in MJD) for normalization. Default is MJD_REF_DEFAULT (Gaia DR4 epoch J2017.5).
    Returns
     -------
     posvel : ndarray of shape (K, 4)
         Array containing average x, average y, proper motion in x, and proper
         motion in y for each valid pair.
     cov : ndarray of shape (K, 6)
         Per-axis covariance of posvel: var(x), var(y), var(vx), var(vy),
         cov(x, vx), cov(y, vy). The x and y axes are treated as independent.
     dt : ndarray of shape (K,)
         Absolute time differences between the pairs.
     good_pairs : ndarray of bool, shape (N,)
         Boolean mask indicating which pairs have non-zero time difference and
         were used in the calculations.
     Notes
     -----
     Pairs with zero time difference are excluded from the output.
    """
    if "mjd_ref" not in config:
        config["mjd_ref"] = MJD_REF_DEFAULT
        print(f"No MJD reference set, using default {MJD_REF_DEFAULT}")

    i, j = pairs.T

    dt = t[j] - t[i]
    dx = x[j] - x[i]
    dy = y[j] - y[i]

    good_pairs = dt != 0
    i = i[good_pairs]
    j = j[good_pairs]
    dx = dx[good_pairs]
    dy = dy[good_pairs]
    dt = dt[good_pairs]

    vx = dx / dt
    vy = dy / dt

    # Full per-axis covariance of (position at mjd_ref, velocity). With
    # variances a, b of the two detections, the midpoint m has var (a+b)/4,
    # v has var (a+b)/dt^2 and cov(m, v) = (b-a)/(2 dt). The position is
    # extrapolated as p = m - v*tau (tau = midpoint time - reference time), so
    #     var(p)    = var(m) - 2 tau cov(m, v) + tau^2 var(v)
    #     cov(p, v) = cov(m, v) - tau var(v)
    # Leaving out the tau terms (as an earlier version did) understates the
    # position error of any pair far from the reference epoch, so even a
    # star's own pairs failed to link to each other.
    tau = (t[i] + t[j]) / 2.0 - config["mjd_ref"] / 365.2425
    cols = []
    for k in (0, 1):
        a, b = cov_xy[i, k], cov_xy[j, k]
        var_v = (a + b) / dt**2
        cov_mv = (b - a) / (2 * dt)
        cols.append(((a + b) / 4 - 2 * tau * cov_mv + tau**2 * var_v, var_v, cov_mv - tau * var_v))
    (var_x, var_vx, cov_xvx), (var_y, var_vy, cov_yvy) = cols

    cov = np.array([var_x, var_y, var_vx, var_vy, cov_xvx, cov_yvy]).T

    avg_x = (x[i] + x[j]) / 2 - vx * (
        (t[i] + t[j]) / 2.0 - config["mjd_ref"] / 365.2425
    )
    avg_y = (y[i] + y[j]) / 2 - vy * (
        (t[i] + t[j]) / 2.0 - config["mjd_ref"] / 365.2425
    )

    posvel = np.array([avg_x, avg_y, vx, vy]).T

    return posvel, cov, np.abs(dt), good_pairs


def pair_parallax_shift(pairs, t, par_x, par_y, config):
    """Shift of each pair's new_posvel vector per arcsec of parallax.

    A star at x(t) = x0 + v*t + plx*PAR(t) gives new_posvel
    posvel_true + plx * g, with (per axis, P the detection's parallax factor)

        g_v   = (P_j - P_i) / dt
        g_pos = (P_i + P_j) / 2 - g_v * ((t_i + t_j) / 2 - t_ref)

    i.e. the same two formulas new_posvel applies to the positions, applied to
    the parallax factors. pairs must already have dt != 0 (new_posvel's
    good_pairs). Returns an (N, 4) array ordered like posvel.
    """
    i, j = pairs.T
    dt = t[j] - t[i]
    t_off = (t[i] + t[j]) / 2.0 - config["mjd_ref"] / 365.2425
    gvx = (par_x[j] - par_x[i]) / dt
    gvy = (par_y[j] - par_y[i]) / dt
    gx = (par_x[i] + par_x[j]) / 2 - gvx * t_off
    gy = (par_y[i] + par_y[j]) / 2 - gvy * t_off
    return np.array([gx, gy, gvx, gvy]).T


def _posvel_quadratic(u, w, S):
    """u^T S^-1 w per row, for posvel-like (N, 4) vectors u, w and a combined
    covariance S: (N, 6) per-axis blocks [[var_x, c_x], [c_x, var_vx]] (and
    the same for y), or (N, 4) diagonal variances."""
    var = np.maximum(S[:, :4], 1e-12)
    if S.shape[1] == 4:
        return np.sum(u * w / var, axis=1)
    out = 0.0
    for p, v, c in ((0, 2, 4), (1, 3, 5)):
        P, V, C = var[:, p], var[:, v], S[:, c]
        # ponytail: floor guards 0/0 when both pairs report exactly zero
        # variance; a valid covariance has P*V >= C^2.
        det = np.maximum(P * V - C * C, 1e-24)
        out = out + (V * u[:, p] * w[:, p] - C * (u[:, p] * w[:, v] + u[:, v] * w[:, p])
                     + P * u[:, v] * w[:, v]) / det
    return out


def exact_link(posvel, cov, i, j, eps, g=None, plx_max=0.0):
    """Exact linking test for candidate pair-of-pairs (i, j): the Mahalanobis
    distance between their posvel vectors under the summed covariance
    (cov[i] + cov[j], full per-axis blocks from new_posvel or diagonal),
    minimized over a parallax in [0, plx_max] when g is given. Returns
    (mask, dist) with mask = dist < eps.

    With parallax plx, pair k's posvel is true_k + plx * g_k, so the residual
    is d - plx*dg (d, dg the j-i differences). Its squared distance
    C - 2*plx*B + plx^2*A is a quadratic in plx, minimized in closed form at
    clip(B/A, 0, plx_max): an exact minimum over the interval, no sampling.
    """
    diff = posvel[j] - posvel[i]
    S = cov[i] + cov[j]
    d2 = _posvel_quadratic(diff, diff, S)
    if g is not None and plx_max > 0:
        dg = g[j] - g[i]
        A = _posvel_quadratic(dg, dg, S)
        B = _posvel_quadratic(diff, dg, S)
        plx = np.clip(np.divide(B, A, out=np.zeros_like(B), where=A > 0), 0.0, plx_max)
        d2 = np.maximum(d2 - 2 * plx * B + plx**2 * A, 0.0)
    dist = np.sqrt(d2)
    return dist < eps, dist


def link_pairs(posvel, cov, eps, eps_pad, batch_size, workers, g=None, plx_max=0.0):
    """Find pair-of-pairs that pass exact_link. Returns (i, j, dist) with
    i < j, or None if nothing links.

    Candidates come from a KD-tree on posvel whitened by each dimension's
    median variance, searched with one fixed radius eps*eps_pad; exact_link
    (full covariance) then decides. A pair whose combined variance exceeds
    about eps_pad**2 times the median can be missed: that is the price of a
    simple, fast search.

    With a parallax bound each pair traces the segment posvel - plx*g,
    plx in [0, plx_max]. The tree holds segment midpoints and the radius grows
    by both half-lengths. Pairs are grouped by half-length (powers of 2) so a
    few long segments don't widen the search for everyone.
    """
    sigma0 = np.sqrt(np.maximum(np.median(cov[:, :4], axis=0), 1e-12))
    radius = eps * eps_pad
    i_kept, j_kept, D_kept = [], [], []

    def keep(i_b, j_b):
        mask, dist = exact_link(posvel, cov, i_b, j_b, eps, g, plx_max)
        if np.any(mask):
            i_kept.append(i_b[mask])
            j_kept.append(j_b[mask])
            D_kept.append(dist[mask])

    if g is None or plx_max <= 0:
        tree = spspace.KDTree(posvel / sigma0)
        for i_b, j_b in chunked_pairs(tree, radius, batch_size, workers=workers):
            keep(i_b, j_b)
    else:
        half = 0.5 * plx_max
        mid = (posvel - half * g) / sigma0
        h = half * np.linalg.norm(g / sigma0, axis=1)
        # group k holds half-lengths in (radius/8 * 2**(k-1), radius/8 * 2**k]
        group = np.ceil(np.log2(np.maximum(h, radius / 8) / (radius / 8))).astype(int)
        members = [np.flatnonzero(group == k) for k in np.unique(group)]
        h_max = [h[m].max() for m in members]
        trees = [spspace.KDTree(mid[m]) for m in members]
        for a, (m_a, tree_a) in enumerate(zip(members, trees)):
            r_aa = radius + 2 * h_max[a]
            for i_b, j_b in chunked_pairs(tree_a, r_aa, batch_size, workers=workers):
                keep(m_a[i_b], m_a[j_b])
            for b in range(a + 1, len(members)):
                m_b, r_ab = members[b], radius + h_max[a] + h_max[b]
                for start in range(0, len(m_a), batch_size):
                    pts = tree_a.data[start:start + batch_size]
                    nbrs = trees[b].query_ball_point(pts, r=r_ab, workers=workers)
                    counts = np.fromiter(map(len, nbrs), dtype=np.int64, count=len(nbrs))
                    if counts.sum() == 0:
                        continue
                    i_b = m_a[np.repeat(np.arange(start, start + len(nbrs)), counts)]
                    j_b = m_b[np.concatenate(nbrs).astype(np.int64)]
                    keep(np.minimum(i_b, j_b), np.maximum(i_b, j_b))

    if not i_kept:
        return None
    return np.concatenate(i_kept), np.concatenate(j_kept), np.concatenate(D_kept)
