"""When, and in which band, a run's exposures were taken, in declination strips.

One row per --dec-step strip (north at top), assigned by exposure pointing center; each row is a
stacked histogram of exposure counts vs date, split by band. Only pointings centered inside --box
are counted.

    python dev/plot_exposure_schedule_by_dec.py \
        --exposures /data8/shared/decampm/PM_RA0box/pmra0box_exposures.npy \
        -o /data8/shared/decampm/PM_RA0box/figs
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from astropy.time import Time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from highpm.detection_packaging import read_exposure_table  # noqa: E402
from plot_gaia_comparison_paper import save, style  # noqa: E402

DES_EXPOSURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pixmappy", "pixmappy", "data",
                             "delveExposures.hdf5")
BANDS = "griz"
BAND_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4, fixed order

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exposures", required=True, help=".npy of the run's exposure numbers")
    parser.add_argument("--des-exposures", default=DES_EXPOSURES)
    parser.add_argument("--box", type=float, nargs=4, default=(-15.0, 15.0, -10.0, 20.0),
                        metavar=("RA_MIN", "RA_MAX", "DEC_MIN", "DEC_MAX"))
    parser.add_argument("--dec-step", type=float, default=5.0)
    parser.add_argument("--tbin", type=float, default=0.25, help="Histogram bin width [yr]")
    parser.add_argument("-o", "--out-dir", required=True)
    args = parser.parse_args()

    tab = read_exposure_table(args.des_exposures)
    tab = tab[np.isin(tab["expnum"], np.load(args.exposures))]
    pole = np.asarray(tab["pole"])
    ra = (pole[:, 0] + 180) % 360 - 180
    dec = pole[:, 1]
    ra_min, ra_max, dec_min, dec_max = args.box
    inside = (ra >= ra_min) & (ra < ra_max) & (dec >= dec_min) & (dec < dec_max)
    year = Time(np.asarray(tab["mjdmid"]), format="mjd").decimalyear
    band = np.asarray(tab["band"]).astype(str)
    print(f"{inside.sum()} / {len(tab)} exposures centered inside the box")

    dec_edges = np.arange(dec_min, dec_max + args.dec_step / 2, args.dec_step)
    t_edges = np.arange(np.floor(year[inside].min()), np.ceil(year[inside].max()) + args.tbin / 2, args.tbin)
    strips = list(zip(dec_edges[:-1], dec_edges[1:]))[::-1]  # north on top

    style()
    fig, axes = plt.subplots(len(strips), 1, figsize=(7.1, 1.0 * len(strips) + 0.4), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.08)
    for ax, (lo, hi) in zip(axes, strips):
        s = inside & (dec >= lo) & (dec < hi)
        bottom = np.zeros(len(t_edges) - 1)
        for b, color in zip(BANDS, BAND_COLORS):
            h, _ = np.histogram(year[s & (band == b)], bins=t_edges)
            ax.bar(t_edges[:-1], h, width=args.tbin, bottom=bottom, align="edge", color=color,
                   edgecolor="white", linewidth=0.3, label=b)
            bottom += h
        label = rf"${lo:.0f}^\circ$ to ${hi:.0f}^\circ$".replace("-", "\N{MINUS SIGN}")
        ax.text(0.01, 0.9, label, transform=ax.transAxes, ha="left", va="top")
        print(f"Dec {lo:+.0f}..{hi:+.0f}: {s.sum()} exposures; " +
              ", ".join(f"{b} {np.sum(s & (band == b))}" for b in BANDS))
    axes[-1].set_xlabel("Year")
    fig.supylabel("Exposures per quarter", x=0.05, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.885), ncol=len(BANDS), frameon=False,
               handlelength=1.0, columnspacing=1.2)
    save(fig, args.out_dir, "exposure_schedule_by_dec")
