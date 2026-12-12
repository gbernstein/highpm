"""Precision plot (measured sigma_pm vs magnitude) for an explicit list of
healpixels, rather than everything within a disc radius. Same hexbin +
forecast-curve overlay as healpix_precision_plot.py, useful when only a
handful of specific pixels (e.g. fully-covered ones) should be shown.

The Gaia DR3 curve is measured, not forecast: the running median of Gaia
PMRA_ERROR in bins of Gaia G, for Gaia sources (with a PM) matched to the same
coadd star selection over the same healpixels, then shifted to i with the
forecast's solar G-i (like the DR5 curve). Binning in G rather than the coadd
mag avoids Gaia's G~20.7 limit selecting ever-bluer stars at fixed i, which
makes a median-vs-i curve dip near i~20 and flatten beyond.
"""

import argparse
import contextlib
import io
import os
import sys
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
import fitsio
from matplotlib.ticker import ScalarFormatter

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from healpix_region_data import load_movers
from plot_gaia_comparison_paper import style

DEFAULT_FORECAST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "attic", "pm_plot.npz")
GAIA_COLS = ["PHOT_G_MEAN_MAG", "PMRA_ERROR", "PMDEC_ERROR"]


def _match_healpix(task):
    """Coadd-matched confident stars (mag, c_vxvx, c_vyvy) and Gaia sources with a PM matched
    to those coadd stars (G, PMRA_ERROR, PMDEC_ERROR) for one healpix."""
    h, a = task
    coadd_f = os.path.join(a.coadd_dir, f"cat_hpx_{h:05d}.fits")
    pm_f = os.path.join(a.pmcatalog_dir, f"real_PM_hp{h:05d}.fits")
    if not (os.path.exists(coadd_f) and os.path.exists(pm_f)):
        print(f"hp{h:05d}: missing PM or coadd file, skipping")
        return None
    with contextlib.redirect_stdout(io.StringIO()):  # load_movers is chatty per call
        movers = load_movers(a.pmcatalog_dir, a.nside, {h}, pattern=os.path.basename(pm_f))
    coadd = fitsio.read(coadd_f, columns=["RA", "DEC", a.mag_col, a.class_col])
    coadd = coadd[(coadd[a.mag_col] < 90) & (coadd[a.class_col] >= 0) & (coadd[a.class_col] <= a.class_max)]
    coadd_sc = SkyCoord(ra=coadd["RA"] * u.degree, dec=coadd["DEC"] * u.degree)
    idx, d2d, _ = SkyCoord(ra=movers["ra"] * u.degree, dec=movers["dec"] * u.degree).match_to_catalog_sky(coadd_sc)
    close = d2d.arcsecond < a.match_arcsec
    stars = np.zeros(close.sum(), dtype=[("mag", "f8"), ("c_vxvx", "f8"), ("c_vyvy", "f8")])
    stars["mag"] = coadd[a.mag_col][idx[close]]
    stars["c_vxvx"], stars["c_vyvy"] = movers["c_vxvx"][close], movers["c_vyvy"][close]

    gaia_f = os.path.join(a.gaia_dir, f"GaiaSource_{h:05d}.fits")
    gaia = np.zeros(0, dtype=[(c, "f8") for c in GAIA_COLS])
    if os.path.exists(gaia_f):
        g = fitsio.read(gaia_f, columns=["RA", "DEC"] + GAIA_COLS)
        g = g[g["PMRA_ERROR"] > 0]  # 2-parameter solutions (no PM) are stored as 0
        _, gd2d, _ = SkyCoord(ra=g["RA"] * u.degree, dec=g["DEC"] * u.degree).match_to_catalog_sky(coadd_sc)
        g = g[gd2d.arcsecond < a.gaia_arcsec]
        gaia = np.zeros(len(g), dtype=gaia.dtype)
        for c in GAIA_COLS:
            gaia[c] = g[c]
    return stars, gaia


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--healpix", type=int, nargs="+", required=True, help="Explicit healpix indices to plot")
    parser.add_argument("--pmcatalog-dir", default="/data8/shared/decampm/PMSculptor/PMCatalog/")
    parser.add_argument("--coadd-dir", default="/data8/shared/decampm/COADDS/")
    parser.add_argument("--forecast", default=DEFAULT_FORECAST)
    parser.add_argument("--gaia-dir", default="/data8/shared/decampm/Gaia/")
    parser.add_argument("--gaia-arcsec", type=float, default=1.0,
                        help="Gaia-coadd match radius (loose: Gaia positions are at epoch 2016)")
    parser.add_argument("--gaia-bin", type=float, default=0.25, help="Mag bin width of the measured Gaia median")
    parser.add_argument("--gaia-min-count", type=int, default=20, help="Min Gaia stars for a bin to be drawn")
    parser.add_argument("--nside", type=int, default=32)
    parser.add_argument("--match-arcsec", type=float, default=0.1)
    # COADDS/*.fits is a DELVE quick-object catalog: RA/DEC (not ALPHAWIN_J2000/
    # DELTAWIN_J2000) and EXTENDED_CLASS_<band> (0=star..3=galaxy, not EXT_MASH),
    # so match_to_coadd's hardcoded DES-Gold column names don't apply here --
    # matching is done directly below instead.
    parser.add_argument("--mag-col", default="MAG_PSF_I")
    parser.add_argument("--class-col", default="EXTENDED_CLASS_I")
    parser.add_argument("--class-max", type=int, default=1, help="Max coadd class kept (0 = high-confidence star)")
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument("-o", "--out", default="precision_plot_selected_healpix.png")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    # Match each healpix's movers and Gaia sources to its own coadd file in parallel, then aggregate.
    with Pool(args.processes) as pool:
        parts = [p for p in pool.map(_match_healpix, [(h, args) for h in sorted(set(args.healpix))]) if p is not None]
    stars_matched = np.concatenate([p[0] for p in parts])
    gaia = np.concatenate([p[1] for p in parts])
    gaia_G = gaia["PHOT_G_MEAN_MAG"]
    print(f"[match] {len(parts)} healpix: {len(stars_matched)} coadd-matched {args.class_col}<={args.class_max} stars, "
          f"{len(gaia)} Gaia sources with PM matched to them")

    forecast = np.load(args.forecast, allow_pickle=True)
    Gi = float(forecast["Gi"])

    imag = forecast["imag"]
    med_dec = forecast["med_dec"]
    med_lsst = forecast["med_lsst"]
    dr5_G = forecast["dr5_G"]
    dr5_sigpm = forecast["dr5_sigpm"]

    edges = np.arange(16 + Gi, 24 + Gi + args.gaia_bin, args.gaia_bin)
    which = np.digitize(gaia_G, edges) - 1
    gaia_x, gaia_med = [], []
    for k in range(len(edges) - 1):
        in_bin = which == k
        if in_bin.sum() >= args.gaia_min_count:
            gaia_x.append(0.5 * (edges[k] + edges[k + 1]) - Gi)
            gaia_med.append(np.median(gaia["PMRA_ERROR"][in_bin]))
    print(f"[gaia] {len(gaia)} Gaia sources with PM matched to coadd stars; median drawn for "
          f"i = {gaia_x[0]:.2f}-{gaia_x[-1]:.2f} (G - {Gi})")

    style()  # dissertation figure style (serif/STIX, 7-8 pt, inward ticks on all sides)
    fig, ax = plt.subplots(figsize=(4.5, 3.3))
    ax.spines[["top", "right"]].set_visible(True)  # full frame: the hexbin otherwise just ends at the top and right
    ax.hexbin(
        stars_matched["mag"], 1000 * np.sqrt(stars_matched["c_vxvx"]),
        extent=(16, 24, np.log10(0.02), np.log10(50.0)),
        yscale="log", mincnt=5, cmap="managua", gridsize=100, edgecolors="none", rasterized=True,
    )
    ax.semilogy(imag, med_dec[:, 0], "c-", lw=1.5, label="DECam")
    ax.semilogy(imag, med_lsst[:, 1], "m--", lw=1.2, label="LSST 1yr")
    ax.semilogy(imag, med_dec[:, 1], "m-", lw=1.5, label="LSST 1yr + DECam")
    ax.semilogy(imag, med_dec[:, 10], "k-", lw=1.5, label="LSST 10yr + DECam")
    ax.semilogy(dr5_G - Gi, dr5_sigpm, "g:", lw=2, label="Gaia DR5")
    ax.semilogy((dr5_G - Gi)[-1], dr5_sigpm[-1], "g*", ms=7)
    ax.semilogy(gaia_x, gaia_med, "r:", lw=2, label="Gaia DR3 (measured)")
    ax.semilogy(gaia_x[-1], gaia_med[-1], "r*", ms=7)

    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlim(16, 24)
    ax.set_ylim(0.02, 50)
    ax.set_xlabel(rf"${args.mag_col.split('_')[-1].lower()}$")
    ax.set_ylabel(r"$\sigma_{\mu_{\alpha^*}}$ [mas yr$^{-1}$]")
    ax.grid(lw=0.3, color="0.8")
    ax.legend(loc="upper left", framealpha=0.85, edgecolor="none")  # sits over the hexbin
    if args.title:
        ax.set_title(args.title)
    for ext in ("png", "pdf"):
        fig.savefig(f"{os.path.splitext(args.out)[0]}.{ext}")
    print(f"Saved {os.path.splitext(args.out)[0]}.png/.pdf")
