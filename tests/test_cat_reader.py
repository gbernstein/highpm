"""Tests for highpm.cat_reader."""

import numpy as np

from highpm.cat_reader import thin_exposures_by_pointing


def test_thin_exposures_by_pointing():
    """Cap per pointing cluster per month keeps the lowest-error exposures."""
    # Two pointing clusters (far apart), 8 exposures each within one month.
    # Cap=5 per cluster-month should keep exactly 5 from each, favoring the
    # exposures with the smallest error_size.
    n_exp_per_cluster = 8
    rows = []
    pointing_xi, pointing_eta = {}, {}
    for cluster_center in [(0.0, 0.0), (10.0, 10.0)]:
        for exp in range(n_exp_per_cluster):
            expnum = cluster_center[0] * 1000 + exp  # unique per cluster
            ra_err = 0.01 + 0.001 * exp  # increasing (worst last)
            pointing_xi[expnum] = cluster_center[0]
            pointing_eta[expnum] = cluster_center[1]
            for _ in range(3):  # detections per exposure
                rows.append((expnum, 59001.0 + exp, ra_err, ra_err, 0.0))  # same month (2020-06)

    dtype = [
        ("EXPNUM", "f8"),
        ("MJD", "f8"),
        ("BEST_RA_ERR", "f8"),
        ("BEST_DEC_ERR", "f8"),
        ("BEST_RA_DEC_CORR", "f8"),
    ]
    cat = np.array(rows, dtype=dtype)

    keepmask = thin_exposures_by_pointing(
        cat, 5, pointing_xi, pointing_eta, linklength_arcmin=5.0
    )
    kept_expnums = np.unique(cat["EXPNUM"][keepmask])
    assert len(kept_expnums) == 10, kept_expnums  # 5 kept per cluster x 2 clusters
    for cluster_center in [(0.0, 0.0), (10.0, 10.0)]:
        cluster_kept = kept_expnums[
            (kept_expnums >= cluster_center[0] * 1000)
            & (kept_expnums < cluster_center[0] * 1000 + n_exp_per_cluster)
        ]
        assert sorted(cluster_kept) == [
            cluster_center[0] * 1000 + i for i in range(5)
        ], cluster_kept  # lowest-error (lowest exp index) 5 survive

    # A colocated cluster split across two calendar months should not be
    # thinned if neither month alone exceeds the cap.
    rows = []
    pointing_xi2, pointing_eta2 = {}, {}
    for exp, mjd in enumerate([59000.0, 59001.0, 59002.0, 59032.0, 59033.0]):
        pointing_xi2[exp], pointing_eta2[exp] = 0.0, 0.0
        for _ in range(3):
            rows.append((exp, mjd, 0.01, 0.01, 0.0))
    cat2 = np.array(rows, dtype=dtype)
    keepmask2 = thin_exposures_by_pointing(
        cat2, 3, pointing_xi2, pointing_eta2, linklength_arcmin=5.0
    )
    assert np.all(keepmask2)  # 3 in Jan, 2 in Feb 2020 (mjd 59032-33) -- both under cap
