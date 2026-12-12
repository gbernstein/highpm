"""Tests for highpm.fast (candidate merging, pair search, linking, sub-pixel split)."""

import contextlib
import io

import healpy as hp
import numpy as np
from scipy import spatial as spspace

from highpm.fast import (
    _clean_overlapping_sets,
    _clean_overlapping_sets_indexed,
    _clean_partitions,
    _fast_candidates,
    _fast_candidates_subpixel,
    _merge_across_units,
    cleanOverlapping,
)
from highpm.gnomonic_converter import gnomonic_plate2sky
from highpm.utils import (
    MJD_REF_DEFAULT,
    arborist,
    chunked_pairs,
    exact_link as _exact_link,
    filter_list,
    link_pairs as _link_pairs,
)


def _clean_overlapping_reference(cands, min_overlap):
    """Verbatim copy of the old O(n^2) loop (on copies); tests only."""
    partition_candidates = [set(c) for c in cands]
    for i in range(len(partition_candidates)):
        for j in range(i, len(partition_candidates)):
            min_len_id = 0 if len(partition_candidates[i]) <= len(partition_candidates[j]) else 1
            min_len = len(partition_candidates[[i, j][min_len_id]])
            overlap = len(partition_candidates[i] & partition_candidates[j]) / min_len
            if overlap > min_overlap:
                partition_candidates[[i, j][min_len_id]] = (
                    partition_candidates[i] | partition_candidates[j]
                )
    return partition_candidates


def _rand_cands(seed):
    r = np.random.default_rng(seed)
    n = int(r.integers(0, 201))
    universe = int(r.choice([30, 150, 150, 400]))
    out = []
    for _ in range(n):
        k = int(r.integers(2, 16))
        out.append(set(r.integers(0, universe, size=k).tolist()))
    # chains: set i grows, then overlaps later sets it did not share with
    base = 1000
    for c in range(int(r.integers(0, 6))):
        a = set(range(base, base + 4))
        b = set(range(base + 3, base + 12))     # overlaps a on one element
        later = set(range(base + 8, base + 12)) | {base + 100 + c}
        out += [a, b, later]
        base += 200
    perm = r.permutation(len(out))
    return [out[p] for p in perm] if seed % 2 else out


def _forward(ra, dec, ra0, dec0):
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    a0, d0 = np.deg2rad(ra0), np.deg2rad(dec0)
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cosc
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cosc
    return np.rad2deg(xi), np.rad2deg(eta)


def _synthetic(ra_c, dec_c, seed, pm_lo, pm_hi, n_mov=16):
    rng = np.random.default_rng(seed)
    # centre the field on an nside=64 pixel vertex so tracks cross boundaries
    pix0 = hp.ang2pix(64, ra_c, dec_c, nest=True, lonlat=True)
    edge = hp.boundaries(64, pix0, step=8, nest=True)  # (3, 32)
    elon, elat = hp.vec2ang(edge.T, lonlat=True)
    ra0, dec0 = float(elon[0]), float(elat[0])
    epochs = np.sort(rng.uniform(56500, 56500 + 3652.4, size=60))
    n_bg = 4000
    rows = [np.column_stack([
        rng.uniform(-0.5, 0.5, n_bg), rng.uniform(-0.5, 0.5, n_bg), rng.choice(epochs, n_bg)
    ])]
    exi, eeta = _forward(elon, elat, ra0, dec0)
    # starting points: nside-64 edge points (first half) and nside-512
    # pixel edge midpoints scattered over the field (second half)
    starts = []
    for k in range(n_mov):
        if k < n_mov // 2:
            e = rng.integers(len(exi))
            starts.append((exi[e] + rng.normal(0, 0.005), eeta[e] + rng.normal(0, 0.005)))
        else:
            cx, cy = rng.uniform(-0.4, 0.4, 2)
            cr, cd = gnomonic_plate2sky(cx, cy, ra0, dec0)[:2]
            p512 = hp.ang2pix(512, float(cr), float(cd), nest=True, lonlat=True)
            bl, bb = hp.vec2ang(hp.boundaries(512, p512, step=2, nest=True).T, lonlat=True)
            bx, by = _forward(bl[1], bb[1], ra0, dec0)
            starts.append((float(bx), float(by)))
    for xi0, eta0 in starts:
        speed = rng.uniform(pm_lo, pm_hi) / 3600.0  # deg/yr
        ang = rng.uniform(0, 2 * np.pi)
        ep = np.concatenate([epochs[:1], rng.choice(epochs[1:-1], rng.integers(12, 22), replace=False), epochs[-1:]])
        dt = (ep - np.median(ep)) / 365.2425
        rows.append(np.column_stack([
            xi0 + speed * np.cos(ang) * dt, eta0 + speed * np.sin(ang) * dt, ep
        ]))
    arr = np.concatenate(rows)
    cat = np.zeros(len(arr), dtype=[
        ("XI", "f8"), ("ETA", "f8"), ("MJD", "f8"),
        ("BEST_RA_ERR", "f8"), ("BEST_DEC_ERR", "f8"), ("BEST_RA_DEC_CORR", "f8"),
    ])
    cat["XI"], cat["ETA"], cat["MJD"] = arr.T
    nb = n_bg
    cat["XI"][nb:] += rng.normal(0, 0.05 / 3600, len(arr) - nb)
    cat["ETA"][nb:] += rng.normal(0, 0.05 / 3600, len(arr) - nb)
    cat["BEST_RA_ERR"] = cat["BEST_DEC_ERR"] = 0.05
    config = {
        "n_detections": 5, "cores": 2, "mjd_ref": MJD_REF_DEFAULT, "min_overlap": 0.79,
        "ra0": ra0, "dec0": dec0,
        "fast": {
            "pairlength": 20.0, "min_pairs": 4, "min_sep": 1.0, "max_sep": 20.0,
            "eps": 2.0, "min_dt": 0.8, "season_sample_frac": 1.0,
        },
    }
    r, d = gnomonic_plate2sky(cat["XI"][:5], cat["ETA"][:5], ra0, dec0)[:2]
    x2, y2 = _forward(np.asarray(r), np.asarray(d), ra0, dec0)
    assert np.allclose(x2, cat["XI"][:5], atol=1e-9)
    off = np.concatenate([[0], np.cumsum([len(r_) for r_ in rows])])
    truth = [np.arange(off[i], off[i + 1]) for i in range(1, len(rows))]
    return cat, config, truth


def _groups(cands):
    return {frozenset(map(int, c)) for c in cands}


def _run_split(cat, config):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        got = _fast_candidates_subpixel(cat, config, 500)
    m = [ln for ln in buf.getvalue().splitlines() if "padded/total" in ln]
    return _groups(got), m[-1].split("=")[-1].strip()


def test_clean_overlapping_sets():
    """Set-merging matches the original O(n^2) loop, incl. chains and thresholds."""
    # requirement 2: set 2 shares nothing with set 0 at first; set 0 (smaller)
    # absorbs set 1, grows to contain 10 and 11, then set 2 merges with it.
    _chain = [{1, 2}, {2, 3, 10, 11}, {10, 11, 20, 21}]
    _ref = _clean_overlapping_reference(_chain, 0.4)
    assert not ({1, 2} & _chain[2]) and 1 in _ref[2], _ref
    assert _clean_overlapping_sets(_chain, 0.4) == _ref
    assert _chain == [{1, 2}, {2, 3, 10, 11}, {10, 11, 20, 21}]  # not mutated

    # boundary: 3/4 with t=0.75 must NOT merge, just below must; 2/3 likewise
    assert _clean_overlapping_sets([{1, 2, 3, 4}, {1, 2, 3, 9}], 0.75) == [{1, 2, 3, 4}, {1, 2, 3, 9}]
    assert _clean_overlapping_sets([{1, 2, 3, 4}, {1, 2, 3, 9}], 0.7499)[0] == {1, 2, 3, 4, 9}
    assert _clean_overlapping_sets([{1, 2, 3}, {1, 2, 8}], 2 / 3) == [{1, 2, 3}, {1, 2, 8}]
    for seed in range(100):
        cands = _rand_cands(seed)
        orig = [set(c) for c in cands]
        for mo in (0.79, 0.0):
            assert _clean_overlapping_sets(cands, mo) == _clean_overlapping_reference(cands, mo), (seed, mo)
            assert _clean_overlapping_sets_indexed(cands, mo) == _clean_overlapping_reference(cands, mo), (seed, mo, "idx")
        assert cands == orig  # not mutated


def test_clean_overlapping_wrapper():
    """cleanOverlapping on a partition matches the reference."""
    _cfg = {"min_overlap": 0.79, "cores": 4}
    for seed in range(20):
        cands = _rand_cands(seed)
        if not cands:
            continue
        part = np.random.default_rng(seed).permutation(len(cands))[: max(1, len(cands) // 2)]
        _sub = [cands[p] for p in part]
        assert cleanOverlapping(part, cands, _cfg) == _clean_overlapping_reference(_sub, 0.79)


def test_parallel_partitions():
    """Pooled partition cleaning equals serial."""
    _cfg = {"min_overlap": 0.79, "cores": 4}
    _cands = _rand_cands(7) + _rand_cands(8) + _rand_cands(9)
    _parts = np.array_split(np.random.default_rng(1).permutation(len(_cands)), 4) + [np.array([], dtype=int)]
    _serial = _clean_partitions(_parts, _cands, _cfg)
    _par = _clean_partitions(_parts, _cands, _cfg, force_pool=True)
    assert _par == _serial
    assert _serial == [_clean_overlapping_reference([_cands[p] for p in part], 0.79) for part in _parts]


def test_merge_across_units():
    """Cross-unit merge equals the reference; same-unit pairs never merge."""
    for seed in range(40):
        cands = _rand_cands(seed)
        for mo in (0.79, 0.3):
            assert _merge_across_units(cands, {"min_overlap": mo}) == filter_list(
                _clean_overlapping_reference(cands, mo)
            ), (seed, mo)
    # same-unit pairs are never merged; different-unit pairs still are
    # (overlap 5/6 > 0.79 and neither is a subset, so only a merge joins them)
    _u = [{1, 2, 3, 4, 5, 6}, {1, 2, 3, 4, 5, 7}]
    _c = {"min_overlap": 0.79}
    assert sorted(map(sorted, _merge_across_units(_u, _c, [0, 0]))) == [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7]]
    assert sorted(map(sorted, _merge_across_units(_u, _c, [0, 1]))) == [[1, 2, 3, 4, 5, 6, 7]]
    assert sorted(map(sorted, _merge_across_units(_u, _c))) == [[1, 2, 3, 4, 5, 6, 7]]


def test_chunked_pairs():
    """chunked_pairs returns query_pairs' pairs for any batch size."""
    # _chunked_pairs must return the same pairs as query_pairs, in any order,
    # regardless of batch size.
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 100, size=(500, 2))
    tree = arborist(pts[:, 0], pts[:, 1])
    r = 8.0

    expected = {tuple(sorted(p)) for p in tree.query_pairs(r)}
    for batch_size in (1, 7, 500, 10_000):
        got = set()
        for i_idx, j_idx in chunked_pairs(tree, r, batch_size):
            got.update(zip(i_idx.tolist(), j_idx.tolist()))
        assert got == expected, (batch_size, len(got), len(expected))


def test_whitened_radius():
    """Whitened search keeps every pair an exact Mahalanobis scan keeps."""
    rng = np.random.default_rng(0)
    rng.uniform(0, 100, size=(500, 2))  # same stream as before
    # Whitened-radius search (fast_movers' 4D linking step) must not drop any
    # pair a brute-force exact Mahalanobis scan would keep, as long as no
    # pair's combined variance exceeds eps_pad**2 times the pixel's median --
    # the guarantee eps_pad is meant to provide.
    n_pts, eps, eps_pad = 300, 2.0, 3.0
    posvel = rng.uniform(-50, 50, size=(n_pts, 4))
    med_var = 0.05
    cov = rng.uniform(0.5 * med_var, 2.0 * med_var, size=(n_pts, 4))  # max/median ratio < eps_pad**2

    i_all, j_all = np.triu_indices(n_pts, k=1)
    diff = posvel[j_all] - posvel[i_all]
    invcov = 1.0 / (cov[i_all] + cov[j_all])
    true_dist = np.sqrt(np.sum(diff * invcov * diff, axis=1))
    true_matches = {(i, j) for i, j, d in zip(i_all, j_all, true_dist) if d < eps}

    sigma0 = np.sqrt(np.maximum(np.median(cov, axis=0), 1e-12))
    whitened_tree = spspace.KDTree(posvel / sigma0)
    found_matches = set()
    for i_batch, j_batch in chunked_pairs(whitened_tree, eps * eps_pad, 37):
        diff = posvel[j_batch] - posvel[i_batch]
        invcov = 1.0 / (cov[i_batch] + cov[j_batch])
        dist = np.sqrt(np.sum(diff * invcov * diff, axis=1))
        mask = dist < eps
        found_matches.update(zip(i_batch[mask].tolist(), j_batch[mask].tolist()))

    assert found_matches == true_matches, (
        len(found_matches), len(true_matches), found_matches ^ true_matches
    )


def test_bounded_parallax_linking():
    """Closed-form parallax minimum, grouped search == brute force, plx_max=0 == no parallax."""
    eps, eps_pad, med_var = 2.0, 3.0, 0.05
    # Bounded-parallax linking. (a) _exact_link's closed form is the minimum
    # over plx in [0, plx_max] (checked against a fine scan). (b) _link_pairs
    # finds exactly the pairs a brute-force _exact_link over all pairs finds:
    # the grouped midpoint search never skips one. (c) plx_max=0 reproduces
    # the parallax-free linking.
    rng = np.random.default_rng(7)
    n_grp, per, plx_max = 80, 6, 1.0
    base = np.repeat(rng.uniform(-30, 30, size=(n_grp, 4)), per, axis=0)
    plx_true = np.repeat(rng.uniform(0, plx_max, n_grp), per)
    g = rng.normal(0, 1, size=(n_grp * per, 4)) * rng.choice([0.1, 1.0, 5.0, 20.0], size=(n_grp * per, 1))
    n_tot = n_grp * per
    # (1) diagonal covariances within eps_pad**2 of the median, where the
    # fixed radius is exact; (2) full blocks with correlations and scales
    # spread over ~30x, where it may miss a few links but never adds one.
    scale = rng.choice([0.3, 1.0, 3.0, 10.0], size=(n_tot, 1))
    var4 = rng.uniform(0.5 * med_var, 2.0 * med_var, size=(n_tot, 4)) * scale
    rho = rng.uniform(-0.95, 0.95, size=(n_tot, 2))
    covs = {
        "diagonal": rng.uniform(0.5 * med_var, 2.0 * med_var, size=(n_tot, 4)),
        "full": np.column_stack([var4, rho[:, 0] * np.sqrt(var4[:, 0] * var4[:, 2]),
                                 rho[:, 1] * np.sqrt(var4[:, 1] * var4[:, 3])]),
    }
    for kind, cov in covs.items():
        pv = base + plx_true[:, None] * g + rng.normal(0, np.sqrt(cov[:, :4]))
        i_all, j_all = np.triu_indices(len(pv), k=1)
        brute_mask, brute_dist = _exact_link(pv, cov, i_all, j_all, eps, g, plx_max)

        # (a) closed form == fine scan over plx
        scan = np.linspace(0, plx_max, 2001)
        sub = rng.choice(len(i_all), 400, replace=False)
        ii, jj = i_all[sub], j_all[sub]
        scan_min = np.array([
            _exact_link(pv - p * g, cov, ii, jj, np.inf)[1] for p in scan
        ]).min(axis=0)
        assert np.all(brute_dist[sub] <= scan_min + 1e-9)
        assert np.allclose(brute_dist[sub], scan_min, rtol=1e-3, atol=1e-3)

        # (b) grouped search finds exactly the brute-force links
        want = set(zip(i_all[brute_mask].tolist(), j_all[brute_mask].tolist()))
        got_i, got_j, got_d = _link_pairs(pv, cov, eps, eps_pad, 97, 1, g=g, plx_max=plx_max)
        got = set(zip(got_i.tolist(), got_j.tolist()))
        assert got <= want and len(got) == len(got_i), (kind, len(got - want))
        if kind == "diagonal":
            assert got == want, (kind, len(want - got))
        dist_of = dict(zip(zip(i_all[brute_mask].tolist(), j_all[brute_mask].tolist()), brute_dist[brute_mask]))
        assert np.allclose(got_d, [dist_of[k] for k in zip(got_i.tolist(), got_j.tolist())])
        recall = len(got) / max(len(want), 1)

        # (c) plx_max=0 == parallax-free test
        flat = _exact_link(pv, cov, i_all, j_all, eps)[0]
        assert flat.sum() < brute_mask.sum()
        li, lj, _ = _link_pairs(pv, cov, eps, eps_pad, 97, 1, g=g, plx_max=0.0)
        lset, fset = set(zip(li.tolist(), lj.tolist())), set(zip(i_all[flat].tolist(), j_all[flat].tolist()))
        assert lset <= fset and (kind != "diagonal" or lset == fset)


def test_subpixel_split():
    """Sub-pixel split reproduces the unsplit candidate groups (plus a long-track measurement)."""
    # A mover's track must fit in the padding ring: one nside*16 pixel at the
    # owning unit, as narrow as ~18" at the nside-512 floor (8192 pixels, ~26"
    # resolution), so the identity check uses PM <= 2.5"/yr (half-span 5 yr
    # -> <= 12.5" from the median).
    for ra_c, dec_c, seed in ((280.0, -15.0, 1), (45.0, -89.0, 2)):
        cat, config, truth = _synthetic(ra_c, dec_c, seed, 1.5, 2.5)
        unsplit, _, _ = _fast_candidates(cat, config)
        assert unsplit is not None
        want = _groups(unsplit)
        n_rec = sum(any(len(set(tr.tolist()) & g) >= 0.8 * len(tr) for g in want) for tr in truth)
        assert n_rec >= len(truth) - 2, (n_rec, len(truth))
        got, ratio = _run_split(cat, config)
        assert config["fast"]["subpixel_max_nside"] > 64, config["fast"]
        assert config["fast"]["subpixel_n_units"] > 1
        assert got == want, (len(got), len(want), len(got ^ want))

        # Measurement (not an assertion): movers with tracks longer than the
        # ring may be truncated or lost by the split.
        cat, config, truth = _synthetic(ra_c, dec_c, seed + 10, 6.0, 15.0)
        unsplit, _, _ = _fast_candidates(cat, config)
        want = _groups(unsplit)
        got, ratio = _run_split(cat, config)
        ts = [set(tr.tolist()) for tr in truth]
        rec_u = sum(any(len(t & g) >= 0.8 * len(t) for g in want) for t in ts)
        rec_s = sum(any(len(t & g) >= 0.8 * len(t) for g in got) for t in ts)
        print(  # shown with pytest -s
            f"long-track (dec0={config['dec0']:.1f}, PM 6-15\"/yr): {len(ts)} movers, "
            f"recovered unsplit={rec_u}, split={rec_s}; identical groups "
            f"{len(want & got)}/{len(want)}; padded/len(cat)={ratio}"
        )
