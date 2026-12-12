"""Tests for highpm.friends_of_friends."""

import numpy as np
import scipy.spatial as spspace

from highpm.friends_of_friends import find_friend, friends_of_friends, query_pairs_groups


def test_friends_of_friends_and_query_pairs_groups():
    assert friends_of_friends([[1, 2], [0, 2], [0, 1, 3], [2]]) == [[0, 1, 2, 3]]
    assert sorted(friends_of_friends([[0, 1], [0, 1], [2], [3, 4], [3, 4]])) == [
        [0, 1],
        [2],
        [3, 4],
    ]

    pts = np.array(
        [[0.0, 0.0], [0.01, 0.0], [1.0, 1.0], [1.01, 1.0], [1.0, 1.01], [10.0, 10.0]]
    )
    tree = spspace.KDTree(pts)
    length = 0.1
    expected = friends_of_friends(find_friend(tree, length, cores=None))
    got = query_pairs_groups(tree, length)
    assert {frozenset(g) for g in got} == {frozenset(g) for g in expected}

    far_pts = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
    far_tree = spspace.KDTree(far_pts)
    isolated = query_pairs_groups(far_tree, 0.1)
    assert sorted(isolated) == [[0], [1], [2]]
