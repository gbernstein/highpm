"""Paper figures comparing a PM run's five-parameter astrometry to Gaia DR3.

Matches modest1_movers to Gaia (unique match within --match-arcsec, 5/6-parameter
Gaia solutions, RUWE < --max-ruwe, G >= --gmin since our errors are unreliable
for brighter stars, and fit chi^2 p-value >= --min-chi2-p) and caches the matched sample, then makes:

  gaia_offsets_vs_G       median offset (ours - Gaia) vs G, with healpix-bootstrap errors
  gaia_uncertainties_vs_G median formal errors, ours vs Gaia, vs G
  gaia_pulls              offsets normalized by the combined formal error, and their
                          robust width (1.4826 MAD) vs G

Gaia positions are propagated from J2016.0 to our fit's MJD_REF before differencing.
Robust pull statistics are printed for use in captions.

    python dev/plot_gaia_comparison_paper.py --run-dir /data8/shared/decampm/PM_RA0box \
        -o /data8/shared/decampm/PM_RA0box/figs
"""

import argparse
import contextlib
import io
import os
import sys
from multiprocessing import Pool

import fitsio
import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from matplotlib.lines import Line2D
from scipy.stats import chi2, norm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from healpix_region_data import load_movers  # noqa: E402

GAIA_DIR = "/data8/shared/decampm/Gaia/"
GAIA_REF_MJD = 57388.5  # J2016.0
OURS_COLOR = "#0e9aa7"  # teal and salmon, as in the other chapters
GAIA_COLOR = "#fe8a71"
PRIOR_COLOR = "#fe8a71"  # never drawn with GAIA_COLOR

# (key, offset label, pull label, unit)
PARAMS = [
    ("ra", r"$\Delta\alpha^*$", r"$\Delta\alpha^*/\sigma$", "mas"),
    ("dec", r"$\Delta\delta$", r"$\Delta\delta/\sigma$", "mas"),
    ("pmra", r"$\Delta\mu_{\alpha^*}$", r"$\Delta\mu_{\alpha^*}/\sigma$", r"mas yr$^{-1}$"),
    ("pmdec", r"$\Delta\mu_\delta$", r"$\Delta\mu_\delta/\sigma$", r"mas yr$^{-1}$"),
    ("plx", r"$\Delta\varpi$", r"$\Delta\varpi/\sigma$", "mas"),
]


def _match_healpix(args):
    """Matched (ours, Gaia) values and errors for one healpix, as a structured array."""
    hpix, pm_dir, nside, match_arcsec, max_ruwe, gmin = args
    pm_file = os.path.join(pm_dir, f"real_PM_hp{hpix:05d}.fits")
    if not os.path.exists(pm_file):
        return None
    with contextlib.redirect_stdout(io.StringIO()):  # load_movers is chatty per call
        try:
            movers = load_movers(pm_dir, nside, {hpix}, pattern=f"real_PM_hp{hpix:05d}.fits",
                                 exts=("modest1_movers",))
        except RuntimeError:
            return None
    header = fitsio.read_header(pm_file, 0)
    mjd_ref, old_plx_prior = header["MJD_REF"], header["FITTING.PARALLAX_PRIOR"]

    # Pixel plus neighbors, so movers near the pixel edge still find their Gaia counterpart.
    pixels = [hpix] + [p for p in hp.get_all_neighbours(nside, hpix) if p >= 0]
    parts = [fitsio.read(f) for f in (os.path.join(GAIA_DIR, f"GaiaSource_{p:05d}.fits") for p in pixels)
             if os.path.exists(f)]
    if not parts or len(movers) == 0:
        return None
    gaia = np.concatenate(parts)
    gaia = gaia[np.isfinite(gaia["RA"]) & np.isfinite(gaia["DEC"])]

    mc = SkyCoord(movers["ra"] * u.deg, movers["dec"] * u.deg)
    gc = SkyCoord(gaia["RA"] * u.deg, gaia["DEC"] * u.deg)
    idx, d2d, _ = mc.match_to_catalog_sky(gc)
    _, d2d2, _ = mc.match_to_catalog_sky(gc, nthneighbor=2)
    ok = (d2d.arcsecond < match_arcsec) & (d2d2.arcsecond >= match_arcsec)
    m, g = movers[ok], gaia[idx[ok]]

    # The local Gaia dump stores 2-parameter (position-only) solutions with zeros, not NaN.
    keep = ((g["PMRA"] != 0) & (g["PMDEC"] != 0) & np.isfinite(g["PMRA"]) & np.isfinite(g["PARALLAX"])
            & (g["RUWE"] < max_ruwe) & (g["PHOT_G_MEAN_MAG"] >= gmin))
    m, g = m[keep], g[keep]

    dt_yr = (mjd_ref - GAIA_REF_MJD) / 365.25
    gdec = g["DEC"] + g["PMDEC"] * dt_yr / 3.6e6
    gra = g["RA"] + g["PMRA"] * dt_yr / 3.6e6 / np.cos(np.radians(g["DEC"]))

    out = np.zeros(len(m), dtype=[("hpix", "i4"), ("ra", "f8"), ("dec", "f8"), ("G", "f4"), ("BP_RP", "f4"), ("chisq", "f8"), ("dof", "i4")]
                   + [(f"{k}_{s}", "f8") for k, *_ in PARAMS for s in ("diff", "err", "gaia_err")]
                   + [(f"{k}_shift_plxprior", "f8") for k, *_ in PARAMS[:4]])
    out["hpix"] = hpix
    out["ra"], out["dec"] = m["ra"], m["dec"]
    out["G"] = g["PHOT_G_MEAN_MAG"]
    out["BP_RP"] = g["BP_RP"]
    out["chisq"] = m["chisqTotal"]
    out["dof"] = m["dof"]
    out["ra_diff"] = ((m["ra"] - gra + 180) % 360 - 180) * np.cos(np.radians(m["dec"])) * 3.6e6
    out["dec_diff"] = (m["dec"] - gdec) * 3.6e6
    out["pmra_diff"] = m["pmra"] - g["PMRA"]
    out["pmdec_diff"] = m["pmdec"] - g["PMDEC"]
    out["plx_diff"] = 1000 * m["parallax"] - g["PARALLAX"]
    for k, col in (("ra", "c_xx"), ("dec", "c_yy"), ("pmra", "c_vxvx"), ("pmdec", "c_vyvy"), ("plx", "c_pipi")):
        out[f"{k}_err"] = 1000 * np.sqrt(m[col])  # arcsec -> mas
    for k, col in (("ra", "RA_ERROR"), ("dec", "DEC_ERROR"), ("pmra", "PMRA_ERROR"), ("pmdec", "PMDEC_ERROR"),
                   ("plx", "PARALLAX_ERROR")):
        out[f"{k}_gaia_err"] = g[col]
    shift = gaia_parallax_prior_shift(m, g["PARALLAX"], g["PARALLAX_ERROR"], old_plx_prior)
    for j, (k, *_) in enumerate(PARAMS[:4]):
        out[f"{k}_shift_plxprior"] = 1000 * shift[:, j]  # arcsec(/yr) -> mas(/yr)
    return out


def gaia_parallax_prior_shift(m, gaia_plx, gaia_plx_err, old_prior):
    """Change in our (xi, eta, vx, vy) [arcsec, arcsec/yr] from replacing the fit's own weak
    zero-mean parallax prior (std old_prior, arcsec) with Gaia's parallax (mas) as the prior.

    Exact from the stored 5x5 covariance: the fit is linear-Gaussian and a prior on parallax
    alone commutes with marginalizing over the other fitted terms (color), so
        P_lik = C^-1 - e e^T / old_prior^2,   b = C^-1 theta   (old prior mean is 0)
        theta_new = (P_lik + e e^T / s_g^2)^-1 (b + e plx_g / s_g^2)."""
    names = ("x", "y", "vx", "vy", "pi")
    cov = np.empty((len(m), 5, 5))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            key = f"c_{a}{b}" if f"c_{a}{b}" in m.dtype.names else f"c_{b}{a}"
            cov[:, i, j] = m[key]
    # The fit (and cov) is in the tangent frame: pmxi/pmeta since 2026-11-09, pmra/pmdec before that.
    vx, vy = ("pmxi", "pmeta") if "pmxi" in m.dtype.names else ("pmra", "pmdec")
    theta = np.stack([np.zeros(len(m)), np.zeros(len(m)), m[vx] / 1000, m[vy] / 1000, m["parallax"]],
                     axis=1)  # position shift is relative to our fitted (xi, eta), so they start at 0
    prec = np.linalg.inv(cov)
    b = np.einsum("nij,nj->ni", prec, theta)
    prec[:, 4, 4] += (gaia_plx_err / 1000) ** -2 - old_prior ** -2
    b[:, 4] += (gaia_plx / 1000) / (gaia_plx_err / 1000) ** 2
    theta_new = np.linalg.solve(prec, b[..., None])[..., 0]
    return (theta_new - theta)[:, :4]


def binned_percentiles(x, y, edges, q=(16, 50, 84), min_n=20):
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(x, edges) - 1
    out = np.full((len(q), len(centers)), np.nan)
    for i in range(len(centers)):
        sel = idx == i
        if sel.sum() >= min_n:
            out[:, i] = np.percentile(y[sel], q)
    return centers, out


def _weighted_median(v_sorted, w):
    """Median of sorted values v_sorted with integer weights w, for each row of w."""
    cw = np.cumsum(w, axis=-1)
    return v_sorted[np.argmax(cw >= 0.5 * cw[..., -1:], axis=-1)]


def binned_median_bootstrap(g, y, hpix, edges, n_boot=500, min_n=20, seed=1):
    """Median of y in G bins and its 1-sigma uncertainty from a bootstrap over healpix.

    Resampling whole healpix (not stars) keeps spatially correlated astrometric errors
    (e.g. turbulence, CCD-level residuals) in the uncertainty instead of averaging them
    down as if every star were independent. Returns (centers, median, sigma)."""
    rng = np.random.default_rng(seed)
    pix, pix_idx = np.unique(hpix, return_inverse=True)
    # Each bootstrap draw is a weight per healpix = how many times it was drawn.
    draws = rng.integers(0, len(pix), size=(n_boot, len(pix)))
    pix_w = np.stack([np.bincount(d, minlength=len(pix)) for d in draws])
    centers = 0.5 * (edges[:-1] + edges[1:])
    med, sig = np.full(len(centers), np.nan), np.full(len(centers), np.nan)
    bin_idx = np.digitize(g, edges) - 1
    for i in range(len(centers)):
        sel = bin_idx == i
        if sel.sum() < min_n:
            continue
        order = np.argsort(y[sel])
        v, p = y[sel][order], pix_idx[sel][order]
        med[i] = np.median(v)
        boot = np.concatenate([_weighted_median(v, pix_w[j:j + 50, p]) for j in range(0, n_boot, 50)])
        sig[i] = 0.5 * np.diff(np.percentile(boot, [16, 84]))[0]
    return centers, med, sig


def robust_std(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def style():
    """The look of the other dissertation chapters' figures: Computer Modern, 10 pt text with
    11 pt axis labels, outward ticks, no top/right spines, capped error bars."""
    from thesis_style import THESIS_RC
    plt.rcParams.update({
        **THESIS_RC, "font.size": 10, "axes.labelsize": 11, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "errorbar.capsize": 2,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    plt.close(fig)
    print(f"Saved {os.path.join(out_dir, name)}.pdf/.png")


def plot_offsets(d, edges, out_dir):
    # Single-column page: positions left, PMs right, parallax centered underneath.
    fig = plt.figure(figsize=(6.5, 6.0))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 0.38, 1], hspace=0.12, wspace=1.6)  # row 2: spacer for G labels
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[1, 0:2]),
            fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[3, 1:3])]
    for ax in axes[1:]:
        ax.sharex(axes[0])
    for ax in (axes[0], axes[2]):
        ax.tick_params(labelbottom=False)
    dx = 0.04 * (edges[1] - edges[0]) / 0.25  # small horizontal offset so the two sets don't overlap
    for ax, (k, label, _, unit) in zip(axes, PARAMS):
        ax.axhline(0, color="0.5", lw=0.6, ls="--")
        # Median single-star formal errors, for scale: ours as a band, Gaia as lines.
        # (Gaia's in dark gray, since salmon is the Gaia-prior series here.)
        centers, (s_ours,) = binned_percentiles(d["G"], d[f"{k}_err"], edges, q=(50,))
        _, (s_gaia,) = binned_percentiles(d["G"], d[f"{k}_gaia_err"], edges, q=(50,))
        # Shown at 1/10 scale so the offsets stay readable.
        s_ours, s_gaia = s_ours / 10, s_gaia / 10
        ax.fill_between(centers, -s_ours, s_ours, color=OURS_COLOR, alpha=0.15, lw=0,
                        label=r"$\pm\sigma/10$, this work")
        ax.plot(centers, s_gaia, color="0.25", lw=0.8, ls=":", label=r"$\pm\sigma/10$, Gaia DR3")
        ax.plot(centers, -s_gaia, color="0.25", lw=0.8, ls=":")
        sets =[(d[f"{k}_diff"], "o", OURS_COLOR, "This work", -dx if k != "plx" else 0)]
        if f"{k}_shift_plxprior" in d.dtype.names:
            sets.append((d[f"{k}_diff"] + d[f"{k}_shift_plxprior"], "s", PRIOR_COLOR,
                         r"With Gaia $\varpi$ prior", dx))
        for y, marker, color, name, off in sets:
            centers, med, sig = binned_median_bootstrap(d["G"], y, d["hpix"], edges)
            print(f"{k:6s} {name:24s} median offset: {np.array2string(med, precision=3, max_line_width=250)}")
            print(f"{'':31s} bootstrap sigma: {np.array2string(sig, precision=3, max_line_width=250)}")
            ax.errorbar(centers + off, med, yerr=sig, fmt="none", color=color, elinewidth=0.9,  # bars only
                        label=name)
        ax.set_ylabel(f"{label}\n[{unit}]")  # two lines: the units are long next to 5 stacked panels
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.9), ncol=2, handletextpad=0.2)
    for i in (1, 3, 4):
        axes[i].set_xlabel(r"$G$")
    fig.align_ylabels(axes[:2])
    fig.align_ylabels(axes[2:4])
    save(fig, out_dir, "gaia_offsets_vs_G")


def plot_uncertainties(d, edges, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3), sharex=True)
    fig.subplots_adjust(wspace=0.32)
    panels = [(("ra", "dec"), r"$\sigma_{\rm pos}$ [mas]"),
              (("pmra", "pmdec"), r"$\sigma_\mu$ [mas yr$^{-1}$]"),
              (("plx",), r"$\sigma_\varpi$ [mas]")]
    for ax, (keys, ylabel) in zip(axes, panels):
        for k, ls in zip(keys, ("-", "--")):
            centers, (lo, med, hi) = binned_percentiles(d["G"], d[f"{k}_err"], edges)
            if ls == "-":  # one band per panel; the components' spreads are nearly identical
                ax.fill_between(centers, lo, hi, color=OURS_COLOR, alpha=0.15, lw=0)
            ax.plot(centers, med, color=OURS_COLOR, lw=1.2, ls=ls)
            centers, (gmed,) = binned_percentiles(d["G"], d[f"{k}_gaia_err"], edges, q=(50,))
            ax.plot(centers, gmed, color=GAIA_COLOR, lw=1.2, ls=ls)
        ax.set_yscale("log")
        ax.set_xlabel(r"$G$")
        ax.set_ylabel(ylabel)
    handles = [Line2D([], [], color=OURS_COLOR, lw=1.2, label="This work"),
               Line2D([], [], color=GAIA_COLOR, lw=1.2, label="Gaia DR3"),
               Line2D([], [], color="k", lw=1, ls="-", label=r"$\alpha^*$"),
               Line2D([], [], color="k", lw=1, ls="--", label=r"$\delta$")]
    axes[0].legend(handles=handles, frameon=False, loc="upper left")
    save(fig, out_dir, "gaia_uncertainties_vs_G")


def plot_pulls(d, edges, out_dir, rng=6.0):
    fig, axes = plt.subplots(2, len(PARAMS), figsize=(7.1, 3.8), sharey="row",
                             gridspec_kw={"hspace": 0.45, "wspace": 0.08})
    bins = np.linspace(-rng, rng, 61)
    x = np.linspace(-rng, rng, 300)
    for (ax, wax), (k, _, label, _) in zip(axes.T, PARAMS):
        pull = d[f"{k}_diff"] / np.hypot(d[f"{k}_err"], d[f"{k}_gaia_err"])
        ok = np.isfinite(pull)
        pull, g = pull[ok], d["G"][ok]
        print(f"{k:6s} pull: N={len(pull)}, median={np.median(pull):+.3f}, robust std={robust_std(pull):.3f}, "
              f"frac(|pull|>5)={np.mean(np.abs(pull) > 5):.4f}")
        ax.hist(pull, bins=bins, density=True, histtype="step", color=OURS_COLOR, lw=1.2)
        ax.plot(x, norm.pdf(x), color="k", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1)
        ax.set_xlim(-rng, rng)
        ax.set_xticks([-4, 0, 4])
        ax.set_xlabel(label)

        centers = 0.5 * (edges[:-1] + edges[1:])
        idx = np.digitize(g, edges) - 1
        width = np.array([robust_std(pull[idx == i]) if np.sum(idx == i) >= 20 else np.nan
                          for i in range(len(centers))])
        wax.plot(centers, width, color=OURS_COLOR, lw=1.2)
        wax.axhline(1, color="k", lw=0.8, ls="--")
        wax.set_ylim(0.6, 1.4)
        wax.set_xticks([16, 18, 20])
        wax.set_xlabel(r"$G$")
    axes[0, 0].set_ylabel("Density")
    axes[1, 0].set_ylabel("Pull width")
    save(fig, out_dir, "gaia_pulls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="Run base dir containing PMCatalog/ and figs_inputs/")
    parser.add_argument("--healpix-npy", default=None, help="Default: the run dir's *_healpix.npy")
    parser.add_argument("--nside", type=int, default=32)
    parser.add_argument("--match-arcsec", type=float, default=0.3)
    parser.add_argument("--max-ruwe", type=float, default=1.4)
    parser.add_argument("--gmin", type=float, default=16.0)
    parser.add_argument("--min-chi2-p", type=float, default=1e-3,
                        help="Goodness-of-fit cut: drop stars whose fit chi^2 p-value (given its dof) is below this")
    parser.add_argument("--gbin", type=float, default=0.25, help="G bin width for running statistics")
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument("--rebuild", action="store_true", help="Redo the match even if the cache exists")
    parser.add_argument("-o", "--out-dir", required=True)
    args = parser.parse_args()

    cache = os.path.join(args.run_dir, "figs_inputs", "gaia_matched.fits")
    if args.rebuild or not os.path.exists(cache):
        npy = args.healpix_npy or next(os.path.join(args.run_dir, f) for f in sorted(os.listdir(args.run_dir))
                                       if f.endswith("_healpix.npy"))
        pm_dir = os.path.join(args.run_dir, "PMCatalog")
        tasks = [(int(h), pm_dir, args.nside, args.match_arcsec, args.max_ruwe, args.gmin) for h in np.load(npy)]
        with Pool(args.processes) as pool:
            parts = [p for p in pool.map(_match_healpix, tasks) if p is not None]
        matched = np.concatenate(parts)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        fitsio.write(cache, matched, clobber=True)
        print(f"Matched {len(matched)} stars from {len(parts)} healpix -> {cache}")
    d = fitsio.read(cache)
    d = d[d["G"] >= args.gmin]
    print(f"{len(d)} matched stars with G >= {args.gmin}")
    good_fit = chi2.sf(d["chisq"], d["dof"]) >= args.min_chi2_p
    print(f"[chi2] dropping {(~good_fit).sum()} / {len(d)} with fit chi^2 p-value < {args.min_chi2_p}")
    d = d[good_fit]

    gmax = np.ceil(np.percentile(d["G"], 99.9) / args.gbin) * args.gbin
    edges = np.arange(args.gmin, gmax + args.gbin / 2, args.gbin)
    os.makedirs(args.out_dir, exist_ok=True)
    style()
    plot_offsets(d, edges, args.out_dir)
    plot_uncertainties(d, edges, args.out_dir)
    plot_pulls(d, edges, args.out_dir)
