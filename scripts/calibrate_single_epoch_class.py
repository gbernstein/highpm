"""
Fit a single-epoch version of the DES extended classifier (wavg_extended_class_y6a2,
highpm/cat_reader.py) against the DES Y6 Gold coadd classes:

    class = [SM + n1 SME > t1] + [SM + n2 SME > t2] + [SM + n3 SME > t3]

with SM, SME the detection's SPREAD_MODEL, SPREADERR_MODEL. The WAVG classifier uses
(n1, t1, n2, t2, n3, t3) = (3, 0.005, 1, 0.003, -0.5, 0.001), set for weighted-average
quantities; a single exposure's SME is several times larger, so its +SME terms alone
push faint true stars to class 2 (an SM = 0 star with g-band SME > 0.003, g >~ 23, is
class 2). Only the star/galaxy split that clean_cat uses (class <= 1 kept) matters, so the six
numbers are refit per band to reject as many coadd galaxies (EXT_MASH 3-4) as possible
while keeping coadd point sources (EXT_MASH 0-1): in every quantile bin of SME at most
--max-star-loss of the point sources may be rejected. Where SM cannot separate the two
the constraint makes the cut pass everything, so uncertain detections are kept. On top
of that, above a per-band SME limit sme_max a detection is a failure (-9), which
clean_cat keeps.
sme_max is where SPREAD_MODEL stops separating coadd stars (EXT_MASH 0-1) from coadd
galaxies (3-4): the SME at which the ROC AUC of SM, in quantile bins of SME, falls to
MIN_AUC. Without it, the fit (like the WAVG classifier) calls nearly every faint,
unclassifiable detection class 2 and the class cut throws faint stars away.

Sample: --per-band exposures lying entirely in Y6 Gold (as calibrate_snr_threshold.py),
drawn round-robin over processing tag x exposure-time bins. Truth: isolated Y6 Gold objects
of every class (FLAGS_GOLD == 0, no other gold object within ISOLATION_ARCSEC) on the
exposure's CCDs. Detections: skim detections matched within 1" that reach PM.py's first
modest-mover round's class cut, i.e. pass FLAGS < 4, IMAFLAGS_ISO == 0 and PSF S/N >=
MIN_SNR.

Fit (detections with SME <= sme_max): minimise the galaxy pass fraction averaged over the
SME bins plus a penalty on each bin's point-source loss above --max-star-loss, by
Nelder-Mead on a sigmoid-smoothed classifier annealed to a sharp one, from the WAVG
values and from a significance-only start; the start whose sharp classifier scores best
is kept.

Writes data/single_epoch_class.fits (read by highpm.cat_reader.single_epoch_extended_class)
and dev/single_epoch_class.png.
"""

import argparse
import os
import sys
from multiprocessing import Pool

import fitsio
import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from calibrate_snr_threshold import (CORNERS, DEPTH, EXPTIME_BINS, GOLD,  # noqa: E402
                                     ISOLATION_ARCSEC, MIN_SNR)
from highpm.cat_reader import (SINGLE_EPOCH_CLASS_PATH, extended_class,  # noqa: E402
                               wavg_extended_class_y6a2)
from measure_exposure_depth import NSIDE, SKIM, match  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PLOT = os.path.join(REPO, "dev", "single_epoch_class.png")
WAVG = (3.0, 0.005, 1.0, 0.003, -0.5, 0.001)
SOFTNESS = (1e-3, 3e-4, 1e-4)  # sigmoid widths (in SPREAD_MODEL units), annealed in turn
NCLASS = 4
MIN_AUC = 0.75  # SM's star/galaxy ROC AUC below which a detection counts as unclassifiable
SME_QUANTILE_BINS = 40
FIT_SME_BINS = 20  # quantile bins of point-source SME in which the star loss is constrained
PENALTY = 100.0  # weight of star loss above the limit, per bin
# reject only when SM is well above zero in units of SME: the cut needs two terms firing
SIGNIFICANCE_START = (-1.0, 0.002, -2.0, 0.001, -3.0, 0.0)


def detections_for(args):
    """(band, tag, SM, SME, target class, gold PSF mag) for one exposure's matched detections."""
    row, cc = args
    e, b = int(row["expnum"]), str(row["band"])
    B = b.upper()
    pix = np.unique(hp.ang2pix(NSIDE, cc["ra"][:, :4].ravel(), cc["dec"][:, :4].ravel(), lonlat=True))
    cols = ["ALPHAWIN_J2000", "DELTAWIN_J2000", "EXT_MASH", "FLAGS_GOLD", "SOURCE", f"PSF_MAG_APER_8_{B}"]
    g = np.concatenate([fitsio.read(GOLD.format(p), columns=cols) for p in pix if os.path.exists(GOLD.format(p))])
    ra, dec = g["ALPHAWIN_J2000"], g["DELTAWIN_J2000"]
    on = np.zeros(len(g), bool)
    for r in cc:
        on |= Path(np.c_[r["ra"][:4], r["dec"][:4]]).contains_points(np.c_[ra, dec])
    # isolation against every gold object (any class)
    cosd = np.cos(np.radians(np.median(dec[on])))
    nn = cKDTree(np.c_[ra[on] * cosd, dec[on]]).query(np.c_[ra[on] * cosd, dec[on]], k=2)[0][:, 1]
    keep = np.zeros(len(g), bool)
    keep[on] = nn > ISOLATION_ARCSEC / 3600
    keep &= ((g["EXT_MASH"] >= 0) & (g["FLAGS_GOLD"] == 0)
             & (np.char.strip(g["SOURCE"].astype(str)) == "Y6_GOLD"))
    g = g[keep]

    s = fitsio.read(SKIM.format(B=B, e=e, b=b), columns=["RA", "DEC", "FLAGS", "IMAFLAGS_ISO", "FLUX_PSF",
                                                         "FLUXERR_PSF", "SPREAD_MODEL", "SPREADERR_MODEL"])
    snr = s["FLUX_PSF"] / np.where(s["FLUXERR_PSF"] > 0, s["FLUXERR_PSF"], np.inf)
    idx = match(g["ALPHAWIN_J2000"], g["DELTAWIN_J2000"], s["RA"], s["DEC"])
    j = np.maximum(idx, 0)
    ok = (idx >= 0) & (s["FLAGS"][j] < 4) & (s["IMAFLAGS_ISO"][j] == 0) & (snr[j] >= MIN_SNR)
    sm, sme = s["SPREAD_MODEL"][j][ok], s["SPREADERR_MODEL"][j][ok]
    good = wavg_extended_class_y6a2(sm, sme) != -9  # failures pass the cut regardless of thresholds
    n = good.sum()
    out = np.zeros(n, [("band", "U1"), ("tag", "U8"), ("sm", "f4"), ("sme", "f4"), ("target", "i1"),
                       ("mag", "f4")])
    out["band"], out["tag"] = b, str(row["tag"]).strip()
    out["sm"], out["sme"] = sm[good], sme[good]
    out["target"] = np.minimum(g["EXT_MASH"][ok][good], NCLASS - 1)
    out["mag"] = g[f"PSF_MAG_APER_8_{B}"][ok][good]
    return out


def class_probs(p, sm, sme, softness):
    """P(class = 0..3) for three independent sigmoid-smoothed terms (Poisson-binomial)."""
    q = [1 / (1 + np.exp(-np.clip((sm + p[2 * i] * sme - p[2 * i + 1]) / softness, -50, 50)))
         for i in range(3)]
    p0 = (1 - q[0]) * (1 - q[1]) * (1 - q[2])
    p3 = q[0] * q[1] * q[2]
    p1 = q[0] * (1 - q[1]) * (1 - q[2]) + (1 - q[0]) * q[1] * (1 - q[2]) + (1 - q[0]) * (1 - q[1]) * q[2]
    return np.stack([p0, p1, 1 - p0 - p1 - p3, p3])


def split_loss(keep, d, bins, max_star_loss):
    """Mean galaxy pass fraction over SME bins + PENALTY x star loss above the limit."""
    star, gal = d["target"] <= 1, d["target"] == 3
    ns = np.bincount(bins[star], minlength=FIT_SME_BINS)
    ng = np.bincount(bins[gal], minlength=FIT_SME_BINS)
    star_loss = 1 - np.bincount(bins[star], keep[star], FIT_SME_BINS) / np.maximum(ns, 1)
    gal_kept = np.bincount(bins[gal], keep[gal], FIT_SME_BINS) / np.maximum(ng, 1)
    return (np.mean(gal_kept[ng > 0])
            + PENALTY * np.sum(np.maximum(star_loss - max_star_loss, 0)[ns > 0]))


def loss(p, d, bins, max_star_loss, softness):
    probs = class_probs(p, d["sm"], d["sme"], softness)
    return split_loss(probs[0] + probs[1], d, bins, max_star_loss)


def hard_loss(p, d, bins, max_star_loss):
    return split_loss((extended_class(d["sm"], d["sme"], p) <= 1).astype(float), d, bins, max_star_loss)


def sme_bins(d):
    """Bin index of each detection in quantile bins of point-source SME."""
    edges = np.quantile(d["sme"][d["target"] <= 1], np.linspace(0, 1, FIT_SME_BINS + 1))
    return np.clip(np.searchsorted(edges, d["sme"], side="right") - 1, 0, FIT_SME_BINS - 1)


def confusion_undecided(pred, target):
    """Rows EXT_MASH 0,1,2,3-4; columns class 0..3 and undecided (-9); row-normalised."""
    m = np.zeros((NCLASS, NCLASS + 1))
    col = np.where(pred < 0, NCLASS, np.clip(pred, 0, NCLASS - 1))
    np.add.at(m, (target, col), 1)
    return m / np.maximum(m.sum(1, keepdims=True), 1)


def auc(star, gal):
    """ROC AUC of SM for galaxies (larger SM) against stars; 0.5 = no separation."""
    ranks = np.argsort(np.argsort(np.concatenate([star, gal]))) + 1
    return (ranks[len(star):].sum() - len(gal) * (len(gal) + 1) / 2) / (len(star) * len(gal))


def sme_limit(d):
    """(sme_max, table of (bin centre, AUC)): SME where SM's star/galaxy AUC falls to MIN_AUC."""
    sg = d[(d["target"] <= 1) | (d["target"] == 3)]
    edges = np.quantile(sg["sme"], np.linspace(0, 1, SME_QUANTILE_BINS + 1))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = sg[(sg["sme"] >= lo) & (sg["sme"] < hi)]
        st, ga = b["sm"][b["target"] <= 1], b["sm"][b["target"] == 3]
        if len(st) >= 50 and len(ga) >= 50:
            rows.append((np.median(b["sme"]), auc(st, ga), len(st), len(ga)))
    rows = np.array(rows)
    below = np.flatnonzero(rows[:, 1] < MIN_AUC)
    if len(below) == 0:
        return np.inf, rows
    k = below[0]
    if k == 0:
        return rows[0, 0], rows
    # interpolate between the last bin above MIN_AUC and the first below it
    return float(np.interp(MIN_AUC, rows[[k, k - 1], 1], rows[[k, k - 1], 0])), rows


def class_weights(target):
    counts = np.bincount(target, minlength=NCLASS).astype(float)
    return (counts.sum() / (NCLASS * np.maximum(counts, 1)))[target]


def confusion(pred, target):
    m = np.zeros((NCLASS, NCLASS))
    np.add.at(m, (target, np.clip(pred, 0, NCLASS - 1)), 1)
    return m / np.maximum(m.sum(1, keepdims=True), 1)


def fit_band(d, max_star_loss):
    bins = sme_bins(d)
    best = []
    for start in (WAVG, SIGNIFICANCE_START):
        p = np.array(start)
        for s in SOFTNESS:
            p = minimize(loss, p, args=(d, bins, max_star_loss, s), method="Nelder-Mead",
                         options=dict(maxiter=6000, xatol=1e-6, fatol=1e-6, adaptive=True)).x
        # the smoothed optimum is a starting point; judge it with the sharp classifier
        best += [(hard_loss(p, d, bins, max_star_loss), tuple(p)),
                 (hard_loss(np.array(start), d, bins, max_star_loss), start)]
    return np.array(min(best)[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-band", type=int, default=300, help="exposures per band")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-j", "--jobs", type=int, default=32)
    ap.add_argument("--max-star-loss", type=float, default=0.02,
                    help="largest fraction of coadd point sources the cut may reject in any SME bin")
    ap.add_argument("--fit-rows", type=int, default=300_000,
                    help="detections per band drawn for the fit; plenty for six parameters")
    ap.add_argument("--cache", help="npy file of matched detections; read if it exists, else written")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    depth = fitsio.read(DEPTH)
    usable = (np.isfinite(depth["m1"]) & (depth["y6_frac"] == 1) & (depth["n_ccd"] >= 50)
              & (depth["n_zp"] >= 50))
    pick = []
    for b in "griz":
        bins = []
        for tag in np.unique(depth["tag"]):
            for lo, hi in zip(EXPTIME_BINS[:-1], EXPTIME_BINS[1:]):
                sel = np.where(usable & (depth["band"] == b) & (depth["tag"] == tag)
                               & (depth["exptime"] >= lo) & (depth["exptime"] < hi))[0]
                if len(sel):
                    bins.append(list(rng.permutation(sel)))
        n = 0
        while n < args.per_band and any(bins):
            for q in bins:
                if q and n < args.per_band:
                    pick.append(q.pop()); n += 1
    sample = depth[np.sort(pick)]
    print(f"sample: {len(sample)} exposures", flush=True)

    if args.cache and os.path.exists(args.cache):
        det = np.load(args.cache)
    else:
        corners = fitsio.read(CORNERS, ext=1, columns=["expnum", "ccdnum", "ra", "dec"])
        corners = corners[np.isin(corners["expnum"], sample["expnum"])]
        jobs = [(r, corners[corners["expnum"] == r["expnum"]]) for r in sample]
        with Pool(args.jobs) as pool:
            det = np.concatenate(list(pool.imap_unordered(detections_for, jobs)))
        if args.cache:
            np.save(args.cache, det)
    print(f"{len(det)} matched detections", flush=True)

    limits, samples = {}, []
    for b in "griz":
        d = det[det["band"] == b]
        limits[b] = sme_limit(d)
        dec = d[d["sme"] <= limits[b][0]]
        samples.append((dec if len(dec) <= args.fit_rows else dec[rng.choice(len(dec), args.fit_rows, replace=False)],
                        args.max_star_loss))
    with Pool(4) as pool:
        params = dict(zip("griz", pool.starmap(fit_band, samples)))

    fits = []
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, b in zip(axes, "griz"):
        d = det[det["band"] == b]
        sme_max, auc_rows = limits[b]
        print(f"\n{b}: SM star/galaxy AUC vs SME (median SME: AUC): "
              + ", ".join(f"{r[0]:.4f}: {r[1]:.2f}" for r in auc_rows[::4]))
        p = params[b]
        fits.append((b, *p, sme_max))
        old = wavg_extended_class_y6a2(d["sm"], d["sme"])
        new = extended_class(d["sm"], d["sme"], p, sme_max=sme_max)
        w = class_weights(d["target"])
        print(f"{b}: n1={p[0]:+.3f} t1={p[1]:.5f}  n2={p[2]:+.3f} t2={p[3]:.5f}  n3={p[4]:+.3f} t3={p[5]:.5f}"
              f"  sme_max={sme_max:.5f}  ({len(d)} detections, {np.mean(d['sme'] > sme_max):.3f} undecided)")
        for name, c in (("WAVG", old), ("single-epoch", new)):
            dd = c >= 0
            cm = confusion_undecided(c, d["target"])
            print(f"  {name:12s} decided: weighted mean |class - EXT_MASH| = "
                  f"{np.sum((w * np.abs(c - d['target']))[dd]) / w[dd].sum():.3f}, balanced accuracy = "
                  f"{np.mean(np.diag(confusion(c[dd], d['target'][dd]))):.3f}")
            print("    rows EXT_MASH 0,1,2,3-4; cols class 0..3, undecided: "
                  + " | ".join(" ".join(f"{v:.2f}" for v in r) for r in cm))
        bins = sme_bins(d)
        for k in range(0, FIT_SME_BINS, 2):
            st, ga = (bins == k) & (d["target"] <= 1), (bins == k) & (d["target"] == 3)
            print(f"    SME bin {k:2d} (median {np.median(d['sme'][bins == k]):.4f}): star loss "
                  f"{1 - np.mean(new[st] <= 1):.3f} (WAVG {1 - np.mean(old[st] <= 1):.3f}), galaxies kept "
                  f"{np.mean(new[ga] <= 1):.2f} (WAVG {np.mean(old[ga] <= 1):.2f})")
        for tag in np.unique(d["tag"]):
            t = d["tag"] == tag
            print(f"    {tag:8s} star(0-1) kept {np.mean(new[t & (d['target'] <= 1)] <= 1):.3f} "
                  f"(WAVG {np.mean(old[t & (d['target'] <= 1)] <= 1):.3f}), galaxy(3-4) kept "
                  f"{np.mean(new[t & (d['target'] == 3)] <= 1):.3f} (WAVG {np.mean(old[t & (d['target'] == 3)] <= 1):.3f})")
        bins_ = np.arange(17, 25.01, 0.5)
        for lo in bins_[:-1]:
            m = (d["mag"] >= lo) & (d["mag"] < lo + 0.5)
            st, ga = m & (d["target"] <= 1), m & (d["target"] == 3)
            if st.sum() >= 50 and ga.sum() >= 50:
                print(f"    {b} {lo:.1f}-{lo + 0.5:.1f}: stars kept {np.mean(new[st] <= 1):.2f} (WAVG {np.mean(old[st] <= 1):.2f}, "
                      f"undecided {np.mean(new[st] < 0):.2f}), galaxies kept {np.mean(new[ga] <= 1):.2f} "
                      f"(WAVG {np.mean(old[ga] <= 1):.2f}); galaxy/star detections {ga.sum() / st.sum():.1f}")

        bins = np.arange(17, 25.01, 0.25)
        mid = 0.5 * (bins[1:] + bins[:-1])
        for sel, label, color in ((d["target"] <= 1, "coadd stars", "#2a78d6"), (d["target"] == 3, "coadd galaxies", "#eb6834")):
            n, _ = np.histogram(d["mag"][sel], bins)
            for c, ls, tag in ((old, "--", "WAVG"), (new, "-", "single-epoch")):
                k, _ = np.histogram(d["mag"][sel & (c <= 1)], bins)
                f = np.divide(k, n, out=np.full(len(n), np.nan), where=n >= 50)
                ax.plot(mid, f, ls, color=color, label=f"{label}, {tag}")
        ax.set_xlabel(f"{b} (coadd PSF mag)")
        ax.set_title(b)
    axes[0].set_ylabel("fraction with class <= 1 or undecided")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(PLOT, dpi=130)

    out = np.array(fits, dtype=[("band", "U1"), ("n1", "f8"), ("t1", "f8"), ("n2", "f8"), ("t2", "f8"),
                                ("n3", "f8"), ("t3", "f8"), ("sme_max", "f8")])
    fitsio.write(SINGLE_EPOCH_CLASS_PATH, out, clobber=True)
    print(f"\nwrote {SINGLE_EPOCH_CLASS_PATH} and {PLOT}")


if __name__ == "__main__":
    main()
