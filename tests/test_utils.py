"""Tests for highpm.utils."""

import random

import numpy as np

from highpm.utils import (
    MJD_REF_DEFAULT,
    exact_link,
    filter_list,
    new_posvel,
    season_labels,
    season_subsample,
)


def _filter_list_ref(L):
    """Brute-force filter_list reference."""
    sets = {frozenset(e) for e in L}
    return [list(e) for e in sets if not any(e < s for s in sets)]


def _canon(ll):
    return sorted(tuple(sorted(s)) for s in ll)


def test_filter_list():
    """filter_list matches the brute-force reference."""
    # filter_list must match the brute-force reference (order-independent).

    ex = [[1, 2], [1], [2], [1, 2, 3]]
    assert _canon(filter_list(ex)) == _canon(_filter_list_ref(ex)) == _canon([[1, 2, 3]])
    for _ in range(500):
        L = [
            [random.randint(0, 8) for _ in range(random.randint(0, 5))]
            for _ in range(random.randint(0, 12))
        ]
        assert _canon(filter_list(L)) == _canon(_filter_list_ref(L)), L


def test_season_labels_and_subsample():
    """Season labels and per-season subsampling."""
    # season_labels: points within gap_days of a season's start share a
    # label; a lone point past the gap starts a new one.
    mjd = np.array([0, 1, 2, 100, 101, 200])
    labels = season_labels(mjd, gap_days=5)
    assert np.array_equal(labels, [0, 0, 0, 1, 1, 2]), labels

    # season_subsample: frac=1 is a no-op; frac<1 keeps ~frac per season,
    # never drops a singleton season, and returns real subset indices.
    assert np.array_equal(season_subsample(mjd, 5, 1.0), np.arange(len(mjd)))
    rng = np.random.default_rng(0)
    kept = season_subsample(mjd, 5, 0.5, rng=rng)
    kept_labels = season_labels(mjd, 5)[kept]
    assert len(kept) < len(mjd) and len(np.unique(kept)) == len(kept)
    for sid, n in zip(*np.unique(season_labels(mjd, 5), return_counts=True)):
        assert np.sum(kept_labels == sid) == max(1, round(n * 0.5))


def test_new_posvel_covariance():
    """new_posvel's covariance matches a Monte Carlo; 4-dof cross-pair distance."""
    # new_posvel's covariance matches a Monte Carlo of noisy detections,
    # including the extrapolation (tau) terms and the position-velocity
    # correlation; the cross-pair Mahalanobis distance of one star's pairs is
    # then chi-distributed with 4 dof (median ~1.83).
    rng = np.random.default_rng(1)
    t_det = np.array([2013.7, 2014.9, 2017.8, 2019.1])
    sig = np.array([[0.03, 0.05], [0.02, 0.02], [0.06, 0.04], [0.03, 0.03]])
    cov_det = np.column_stack([sig[:, 0] ** 2, sig[:, 1] ** 2, np.zeros(4)])
    cfg = {"mjd_ref": MJD_REF_DEFAULT}
    pairs4 = np.array([[0, 2], [1, 3], [0, 3], [1, 2]])
    n_mc = 20000
    noise = rng.normal(size=(n_mc, 4, 2)) * sig
    pv_mc = np.array([new_posvel(pairs4, 1.0 + 3.0 * t_det + nz[:, 0], -2.0 * t_det + nz[:, 1],
                                 t_det, cov_det, cfg)[0] for nz in noise])  # (n_mc, 4 pairs, 4)
    cov_f = new_posvel(pairs4, t_det, t_det, t_det, cov_det, cfg)[1]
    for k in range(len(pairs4)):
        emp = np.cov(pv_mc[:, k, :].T)
        want = np.diag(cov_f[k, :4])
        want[0, 2] = want[2, 0] = cov_f[k, 4]
        want[1, 3] = want[3, 1] = cov_f[k, 5]
        assert np.allclose(emp, want, rtol=0.05, atol=0.03 * np.sqrt(np.outer(np.diag(want), np.diag(want))).max()), (k, emp, want)
    # Pairs (0,2) and (1,3) share no detection, so their difference is an
    # honest 4-dof chi.
    a, b = np.zeros(n_mc, int), np.ones(n_mc, int)
    d_mc = np.array([exact_link(pv_mc[m], cov_f, a[:1], b[:1], 1e9)[1][0] for m in range(2000)])
    assert 1.6 < np.median(d_mc) < 2.05, np.median(d_mc)
