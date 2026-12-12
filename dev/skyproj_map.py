"""Sky map of a per-position quantity in the McBryde-Thomas projection and
frame of Rubin RTN-011 Figure 7 (skyproj, lon_0=0, RA increasing left).

Input is a table (FITS, pixmappy-style HDF5, CSV, or whitespace .txt/.dat with a
'#' column-name header line) with either --ra/--dec columns (binned into healpixels: counts,
or the per-pixel mean of --value) or a --pixel column of healpix RING
indices plus a --value column.
"""

import argparse

import matplotlib.pyplot as plt
import fitsio
import h5py
from thesis_style import THESIS_RC  # noqa: E402  Computer Modern, as in the other chapters
plt.rcParams.update(THESIS_RC)
import numpy as np
import skyproj
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize

EXTENT = (-180, 180, -75, 40)  # reproduces RTN-011 Fig. 7's frame


def ellipse_outline(region, n=181):
    """(ra, dec) of an exclusion region's boundary (config/exclusion_regions.yaml
    convention: full-axis diameters, PA East of North), via the inverse gnomonic
    projection about its center. RA is left unwrapped around the center."""
    t = np.linspace(0, 2 * np.pi, n)
    pa = np.radians(region["pa_deg"])
    u = np.radians(region["major_arcmin"] / 120.0) * np.cos(t)
    v = np.radians(region["minor_arcmin"] / 120.0) * np.sin(t)
    xi, eta = u * np.sin(pa) + v * np.cos(pa), u * np.cos(pa) - v * np.sin(pa)
    a0, d0 = np.radians(region["ra"]), np.radians(region["dec"])
    den = np.cos(d0) - eta * np.sin(d0)
    ra = a0 + np.arctan2(xi, den)
    dec = np.arctan2(np.sin(d0) + eta * np.cos(d0), np.hypot(xi, den))
    return np.degrees(ra), np.degrees(dec)


def draw_regions(sp, regions, extent):
    """Outline exclusion ellipses at true size inside extent, each with a ring
    marker and its name so arcminute-scale ellipses stay findable on wide maps."""
    lon0, lon1, lat0, lat1 = extent
    for r in regions:
        lon = (r["ra"] - 180) % 360 - 180 if lon0 < 0 else r["ra"]
        if not (lon0 <= lon <= lon1 and lat0 <= r["dec"] <= lat1):
            continue
        ra, dec = ellipse_outline(r)
        sp.ax.plot(ra, dec, color="k", lw=0.8)
        sp.ax.plot([r["ra"]], [r["dec"]], marker="o", ms=9, mfc="none", mec="k", mew=0.7)
        sp.ax.annotate(r["name"], (r["ra"], r["dec"]), xytext=(6, 4), textcoords="offset points",
                       fontsize=0.7 * plt.rcParams["xtick.labelsize"])


def draw_skymap(ax, ra=None, dec=None, values=None, pixels=None, nside=32, label="", extent=EXTENT,
                norm="linear", vmin=None, vmax=None, cmap="viridis", title=None, cbar_ticks=None,
                cbar_ticklabels=None, xsize=1000, regions=None, fontsize=11, labelsize=14, cbar=True):
    """Draw one map on ax: raw (ra, dec[, values]) points binned at nside (counts, or mean
    of values per pixel), or sparse (pixels, values) healpix RING pixels.
    xsize is the raster width skyproj resamples the map onto; raise it for high nside.
    regions (load_exclusion_regions output) are outlined by draw_regions."""
    sp = skyproj.McBrydeSkyproj(ax=ax, extent=list(extent))
    kw = dict(nside=nside, xsize=xsize, zoom=False, norm=norm, vmin=vmin, vmax=vmax, cmap=cmap)
    if pixels is not None:
        sp.draw_hpxpix(pixels=np.asarray(pixels), values=np.asarray(values, dtype="f8"), **kw)
    else:
        sp.draw_hpxbin(np.asarray(ra), np.asarray(dec), C=values, **kw)
    if regions:
        draw_regions(sp, regions, extent)
    # skyproj default pad=0 butts the colorbar against the projection edge
    if cbar:
        cb = sp.draw_colorbar(label=label, ticks=cbar_ticks, pad=0.04, shrink=0.6, fontsize=fontsize)
        if cbar_ticklabels is not None:
            cb.set_ticklabels(cbar_ticklabels)
    sp.ax.set_xlabel("Right Ascension", fontsize=labelsize)
    sp.ax.set_ylabel("Declination", fontsize=labelsize)
    if title:
        sp.ax.set_title(title, pad=25, fontsize=labelsize)  # clear the top RA tick labels
    return sp


def _save(fig, out, dpi):
    # skyproj's outer RA tick labels sit outside the tight bbox; pad so they are not cut
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"Saved {out}")


def plot_skymap(out="skymap.png", dpi=300, **kw):
    """One map (draw_skymap keywords) saved to out."""
    fig, ax = plt.subplots(figsize=(10, 6))
    draw_skymap(ax, **kw)
    _save(fig, out, dpi)


def plot_skymap_pair(panels, out, dpi=300, title=None, figsize=(16, 6), fontsize=11, wspace=None,
                     shared_cbar=False, **shared):
    """Two maps side by side in one figure: panels is a pair of draw_skymap keyword dicts,
    shared holds keywords common to both (nside, extent, xsize, ...). fontsize sets the RA/Dec
    and colorbar tick labels and colorbar label (axis labels and titles get +2); pick it from the
    print scale, e.g. ~14 for a figure about 11 in wide printed at 6.5 in. wspace narrows the gap.
    shared_cbar draws one colorbar right of both maps from the first panel's norm, cmap, vmin,
    vmax, label and ticks; the panels must then share that colour scale."""
    with plt.rc_context({"xtick.labelsize": fontsize, "ytick.labelsize": fontsize}):
        fig, axes = plt.subplots(1, 2, figsize=figsize, gridspec_kw=dict(wspace=wspace))
        for ax, p in zip(axes, panels):
            draw_skymap(ax, **{"fontsize": fontsize, "labelsize": fontsize + 2, **shared, **p, "cbar": not shared_cbar})
        if shared_cbar:
            p = {**shared, **panels[0]}
            norm = (LogNorm if p.get("norm") == "log" else Normalize)(p["vmin"], p["vmax"])
            # skyproj axes ignore fig.colorbar(ax=...) space stealing; place the bar by hand
            fig.subplots_adjust(right=0.9)
            fig.canvas.draw()
            box = axes[1].get_position()
            cax = fig.add_axes([0.915, box.y0 + 0.2 * box.height, 0.012, 0.6 * box.height])
            cb = fig.colorbar(ScalarMappable(norm=norm, cmap=p.get("cmap", "viridis")), cax=cax,
                              ticks=p.get("cbar_ticks"))
            if p.get("cbar_ticklabels") is not None:
                cb.set_ticklabels(p["cbar_ticklabels"])
            cb.ax.tick_params(labelsize=fontsize)
            cb.set_label(p.get("label", ""), fontsize=fontsize)
        if title:
            fig.suptitle(title, fontsize=fontsize + 2)
        _save(fig, out, dpi)


def _read_table(path):
    """Structured array from FITS, HDF5 (single dataset or '__astropy_table__'), CSV or '#'-header text."""
    if path.endswith((".txt", ".dat", ".csv")):
        delim = "," if path.endswith(".csv") else None
        return np.genfromtxt(path, names=True, dtype=None, encoding=None, delimiter=delim, ndmin=1)
    if path.endswith((".hdf5", ".h5")):
        with h5py.File(path, "r") as f:
            key = "__astropy_table__" if "__astropy_table__" in f else next(iter(f))
            return f[key][:]
    return fitsio.read(path, ext=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", help="Input table (FITS, HDF5, CSV, or .txt with a '#' column-name header)")
    parser.add_argument("--ra", help="RA column (deg); binned with --dec")
    parser.add_argument("--dec", help="Dec column (deg)")
    parser.add_argument("--pixel", help="Healpix RING pixel column (instead of --ra/--dec)")
    parser.add_argument("--value", help="Value column (required with --pixel; with --ra/--dec, plot its per-pixel mean)")
    parser.add_argument("--nside", type=int, default=32)
    parser.add_argument("--extent", type=float, nargs=4, default=EXTENT, metavar=("LON0", "LON1", "LAT0", "LAT1"))
    parser.add_argument("--norm", choices=["linear", "log"], default="linear")
    parser.add_argument("--vmin", type=float)
    parser.add_argument("--vmax", type=float)
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--label", default=None, help="Colorbar label (default: value column, or 'count')")
    parser.add_argument("--title")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--xsize", type=int, default=1000, help="Raster width of the drawn map (raise for high nside)")
    parser.add_argument("-o", "--out", default="skymap.png")
    args = parser.parse_args()

    if (args.pixel is None) == (args.ra is None or args.dec is None):
        parser.error("give either --pixel or both --ra and --dec")
    if args.pixel is not None and args.value is None:
        parser.error("--pixel requires --value")

    tab = _read_table(args.table)
    values = None if args.value is None else np.asarray(tab[args.value], dtype="f8")
    label = args.label if args.label is not None else (args.value or "count")
    plot_skymap(
        ra=None if args.ra is None else tab[args.ra], dec=None if args.dec is None else tab[args.dec],
        values=values, pixels=None if args.pixel is None else tab[args.pixel], nside=args.nside,
        label=label, out=args.out, extent=args.extent, norm=args.norm, vmin=args.vmin, vmax=args.vmax,
        cmap=args.cmap, title=args.title, dpi=args.dpi, xsize=args.xsize,
    )
