"""Tests for highpm.crossmatch."""

import numpy as np

from highpm.crossmatch import mutual_nearest_neighbor


def test_mutual_nearest_neighbor():
    pts1 = np.array([[0, 0], [0.3, 0], [10, 10]])
    pts2 = np.array([[0, 0], [5, 5]])
    matched, idx, _ = mutual_nearest_neighbor(pts1, pts2, tolerance=1.0)
    assert matched.tolist() == [True, False, False]
    assert idx[0] == 0
