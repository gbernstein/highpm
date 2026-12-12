"""Completeness plot: fraction of coadd stars recovered as PM movers (and
optionally Gaia, and injected fake stars), within radius degrees of a center
on the sky.

Pulls only the PMCatalog/coadd_skims healpixel files needed for the region.
"""

import argparse
import os
import sys

import fitsio
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from healpix_region_data import _files_in_pixels, disc_pixels, load_coadd, load_movers

# Fixed per-curve colors (validated categorical slots 1-3), so a curve keeps its color
# in every figure; line styles differ too, for grayscale print and CVD readers.
COLORS = {"decam": "#2a78d6", "fakes": "#eb6834", "gaia": "#1baf7a"}
FIG_SIZE = (3.4, 2.5)  # inches: one AAS-journal column


def use_aas_style():
    """AAS-journal figure style: Times-like serif (AASTeX's font) at 8-9 pt, inward ticks
    on all four sides, thin axes; pdf.fonttype 42 embeds TrueType fonts in the PDF."""
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
        "ytick.minor.visible": True, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.minor.size": 2, "ytick.minor.size": 2, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


MATCH_ARCSEC = 0.5  # a faint star's fitted position scatters ~0.1" off the coadd's; 0.1" lost ~0.2 mag of depth
MAX_PM_ERR_MAS = None  # no PM-error cut: recovered = reaches the mover stage, as in the pipeline
K_NEIGHBORS = 15  # fakes averaged per coadd star in fake_completeness


def _unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


def has_neighbor(ra, dec, cat_ra, cat_dec, match_arcsec):
    """True for each (ra, dec) with some (cat_ra, cat_dec) within match_arcsec. Counting per
    truth star (coadd or injected), not per mover, keeps two movers on one star from
    counting twice."""
    from scipy.spatial import cKDTree
    if len(cat_ra) == 0:
        return np.zeros(len(ra), bool)
    d, _ = cKDTree(_unit(cat_ra, cat_dec)).query(_unit(ra, dec), distance_upper_bound=np.radians(match_arcsec / 3600))
    return np.isfinite(d)


def _pm_err_mas(movers):
    # c_vxvx/c_vyvy are sigma_pmra^2/sigma_pmdec^2 in (arcsec/yr)^2
    return 1000 * np.sqrt(movers["c_vxvx"] + movers["c_vyvy"])


def fake_completeness(
    pmcatalog_dir, pixels, nside, coadd, mag_range, bins,
    match_arcsec=MATCH_ARCSEC, max_pm_err_mas=MAX_PM_ERR_MAS, ext_mash_max=1,
    mag_col="PSF_MAG_APER_8_G", match_col="PSF_MAG_APER_8_{}", k_neighbors=K_NEIGHBORS,
    footprint_nside=2048,
):
    """Injected-star completeness predicted for the curve's own coadd point sources
    (EXT_MASH <= ext_mash_max), binned by mag_col like the real curve.

    Each coadd star's recovery probability is the recovered fraction of the
    k_neighbors injected fakes (fake_stars_hp*.fits) nearest it in (g, r, i, z)
    magnitude (match_col, using only the bands the star has measured). Recovered =
    some injection mover (with PM error < max_pm_err_mas, if set) within
    match_arcsec of the fake's reference-epoch position: the same test
    completeness() applies to real stars. Only fakes in pixels with an injection
    file, and in footprint_nside cells holding coadd objects, count, so both
    curves cover the same sky.

    Matching in magnitude space replaces the 3D (g-i, r-i, r-z) KDE weights:
    fake_star.py derives r-i and r-z from g-i on a fixed locus, so the fakes lie on
    a curve in that space, where a real/fake density ratio is ill-defined; the
    weights pulled faint fakes ~0.6 mag too red in g-i, so ~0.5 mag too deep in g.
    """
    from scipy.spatial import cKDTree
    import healpy as hp

    movers = load_movers(pmcatalog_dir, nside, pixels, pattern="injection_PM_hp*.fits")
    if max_pm_err_mas is not None:
        movers = movers[_pm_err_mas(movers) < max_pm_err_mas]
    injected = {idx for _, idx in _files_in_pixels(pmcatalog_dir, pixels, "injection_PM_hp*.fits")}
    fakes = np.concatenate([fitsio.read(f, ext=1)
                            for f, idx in _files_in_pixels(pmcatalog_dir, pixels, "fake_stars_hp*.fits")
                            if idx in injected])
    n_all = len(fakes)
    if footprint_nside is not None:
        footprint = np.zeros(hp.nside2npix(footprint_nside), bool)
        footprint[hp.ang2pix(footprint_nside, coadd["ALPHAWIN_J2000"], coadd["DELTAWIN_J2000"], lonlat=True)] = True
        fakes = fakes[footprint[hp.ang2pix(footprint_nside, fakes["ra"], fakes["dec"], lonlat=True)]]
    recovered = has_neighbor(fakes["ra"], fakes["dec"], movers["ra"], movers["dec"], match_arcsec)

    stars = coadd[(coadd["EXT_MASH"] >= 0) & (coadd["EXT_MASH"] <= ext_mash_max)]
    star_mag = np.column_stack([stars[match_col.format(b)] for b in "GRIZ"]).astype(float)
    measured = np.isfinite(star_mag) & (star_mag < 90)
    fake_mag = np.column_stack([fakes[f"{b}_mag"] for b in "griz"]).astype(float)
    k = min(k_neighbors, len(fakes))
    p = np.full(len(stars), np.nan)
    radius = np.full(len(stars), np.nan)
    for bands in np.unique(measured, axis=0):
        if not bands.any():
            continue
        rows = np.all(measured == bands, axis=1)
        dist, idx = cKDTree(fake_mag[:, bands]).query(star_mag[rows][:, bands], k=k)
        p[rows] = recovered[idx].mean(axis=1)
        radius[rows] = dist[:, -1]
    where = f" of {n_all} inside the coadd footprint" if footprint_nside is not None else ""
    print(f"[fake_completeness] {len(fakes)} fakes{where}, {recovered.sum()} recovered; "
          f"{np.isfinite(p).sum()} of {len(stars)} point sources predicted from their {k} nearest fakes "
          f"({measured.all(axis=1).mean():.3f} with all of griz), median match radius {np.nanmedian(radius):.2f} mag")

    edges = np.linspace(*mag_range, bins + 1)
    x, has = stars[mag_col], np.isfinite(p)
    total, _ = np.histogram(x[has], bins=edges)
    found, _ = np.histogram(x[has], bins=edges, weights=p[has])
    return np.divide(found, total, out=np.full(bins, np.nan), where=total > 0)


def completeness(
    ra0, dec0, radius, pmcatalog_dir, coadd_dir, gaia_file=None, nside=32,
    match_arcsec=MATCH_ARCSEC, mag_col="PSF_MAG_APER_8_G", mag_range=(18, 28), bins=100,
    pm_pattern="*.fits", coadd_pattern="*.fits", ext_mash_max=1,
    min_snr=None, err_col=None, max_pm_err_mas=MAX_PM_ERR_MAS, fakes_dir=None,
):
    """Fraction of coadd point sources (EXT_MASH <= ext_mash_max) with a PM mover of
    PM error < max_pm_err_mas (if set) within match_arcsec (and, with gaia_file, a Gaia PM),
    binned by mag_col; fakes_dir adds the injected-star curve, with the same test."""
    pixels = disc_pixels(nside, ra0, dec0, radius)
    movers = load_movers(pmcatalog_dir, nside, pixels, pattern=pm_pattern)
    if max_pm_err_mas is not None:
        movers = movers[_pm_err_mas(movers) < max_pm_err_mas]
    coadd = load_coadd(coadd_dir, pixels, pattern=coadd_pattern)

    coadd_sel = (coadd["EXT_MASH"] >= 0) & (coadd["EXT_MASH"] <= ext_mash_max)
    if min_snr is not None:
        # SNR ~ 1.0857 / mag_err (delta-mag to delta-flux)
        coadd_sel &= (1.0857 / coadd[err_col]) >= min_snr
    coadd_stars = coadd[coadd_sel]
    ra, dec = coadd_stars["ALPHAWIN_J2000"], coadd_stars["DELTAWIN_J2000"]
    found = has_neighbor(ra, dec, movers["ra"], movers["dec"], match_arcsec)
    print(f"[completeness] {found.sum()} of {len(coadd_stars)} coadd point sources have a mover within {match_arcsec}\"")

    coadd_hist, edges = np.histogram(coadd_stars[mag_col], bins=bins, range=mag_range)
    mover_hist, _ = np.histogram(coadd_stars[mag_col][found], bins=bins, range=mag_range)
    centers = 0.5 * (edges[:-1] + edges[1:])

    gaia_hist = None
    if gaia_file:
        gaia = fitsio.read(gaia_file)
        gaia = gaia[~np.isnan(gaia["pmra"])]
        in_gaia = has_neighbor(ra, dec, gaia["ra"], gaia["dec"], match_arcsec)
        gaia_hist, _ = np.histogram(coadd_stars[mag_col][in_gaia], bins=bins, range=mag_range)

    fake_comp = None
    if fakes_dir:
        fake_comp = fake_completeness(fakes_dir, pixels, nside, coadd_stars, mag_range, bins,
                                      match_arcsec=match_arcsec, max_pm_err_mas=max_pm_err_mas,
                                      ext_mash_max=ext_mash_max, mag_col=mag_col)

    return centers, coadd_hist, mover_hist, gaia_hist, coadd_stars, fake_comp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ra0", type=float, help="Center RA in degrees")
    parser.add_argument("dec0", type=float, help="Center Dec in degrees")
    parser.add_argument("radius", type=float, help="Radius in degrees")
    parser.add_argument("pmcatalog_dir", help="Dir of PM mover FITS files (one per healpixel)")
    parser.add_argument("coadd_dir", help="Dir of coadd skim FITS files (one per healpixel)")
    parser.add_argument("--gaia", help="Gaia result FITS (ra/dec/pmra) for a second completeness curve")
    parser.add_argument("--fakes-dir",
                         help="PMCatalog dir with fake_stars_hp*/injection_PM_hp*.fits for an injected-star "
                              "completeness curve, predicted per coadd star from magnitude-matched fakes")
    parser.add_argument("--nside", type=int, default=32)
    parser.add_argument("--match-arcsec", type=float, default=MATCH_ARCSEC)
    parser.add_argument("--mag-col", default="PSF_MAG_APER_8_G")
    parser.add_argument("--mag-min", type=float, default=18.0)
    parser.add_argument("--mag-max", type=float, default=28.0)
    parser.add_argument("--bins", type=int, default=100)
    parser.add_argument("--pm-pattern", default="*.fits",
                         help="Glob restricting which files count as PM movers, e.g. 'real_PM_hp*.fits' "
                              "to exclude fake-star injection test files in the same dir")
    parser.add_argument("--coadd-pattern", default="*.fits", help="Glob restricting which coadd files to read")
    parser.add_argument("-o", "--out", default="completeness_plot.png")
    parser.add_argument("--thesis-style", action="store_true",
                        help="dissertation look (plot_gaia_comparison_paper.style, teal/salmon as the chapter's other figures)")
    args = parser.parse_args()

    centers, coadd_hist, mover_hist, gaia_hist, _, fake_comp = completeness(
        args.ra0, args.dec0, args.radius, args.pmcatalog_dir, args.coadd_dir,
        gaia_file=args.gaia, nside=args.nside, match_arcsec=args.match_arcsec,
        mag_col=args.mag_col, mag_range=(args.mag_min, args.mag_max), bins=args.bins,
        pm_pattern=args.pm_pattern, coadd_pattern=args.coadd_pattern, fakes_dir=args.fakes_dir,
    )

    if args.thesis_style:
        from plot_gaia_comparison_paper import style, OURS_COLOR, GAIA_COLOR
        style()
        COLORS.update(decam=OURS_COLOR, gaia=GAIA_COLOR, fakes="0.35")
        FIG_SIZE = (4.5, 3.0)
    else:
        use_aas_style()
    MIN_COADD = 20  # bins with fewer coadd stars are noise, not completeness
    frac = lambda h: np.divide(h, coadd_hist, out=np.full(len(h), np.nan), where=coadd_hist >= MIN_COADD)
    band = args.mag_col.rsplit("_", 1)[-1].lower() if args.mag_col.startswith(("PSF_MAG", "MAG_")) else None
    xlabel = f"${band}$ (mag)" if band else args.mag_col

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.plot(centers, frac(mover_hist), color=COLORS["decam"], lw=1.3, ls="-", label="DECam proper motions")
    if fake_comp is not None:
        ax.plot(centers, np.where(coadd_hist >= MIN_COADD, fake_comp, np.nan), color=COLORS["fakes"],
                lw=1.3, ls="--", label="Injected stars")
    if gaia_hist is not None:
        ax.plot(centers, frac(gaia_hist), color=COLORS["gaia"], lw=1.3, ls="-.", label="Gaia")
    ok = coadd_hist >= MIN_COADD
    ax.set_xlim(centers[ok].min() - 0.05, centers[ok].max() + 0.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Completeness")
    ax.legend(loc="lower left", frameon=False, handlelength=2.6)
    def crossing(c, level, after=20.0):
        """Faintest-first: first magnitude past `after` where curve c drops below level (linear interpolation)."""
        k = np.flatnonzero((centers > after) & np.isfinite(c) & (c < level))
        if not len(k) or k[0] == 0:
            return np.nan
        i = k[0]; x0, x1, y0, y1 = centers[i - 1], centers[i], c[i - 1], c[i]
        return x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    curves = {"decam": frac(mover_hist)}
    if fake_comp is not None:
        curves["fakes"] = np.where(coadd_hist >= MIN_COADD, fake_comp, np.nan)
    if gaia_hist is not None:
        curves["gaia"] = frac(gaia_hist)
    for name, c in curves.items():
        print(f"[completeness] {name}: 90% at {crossing(c, 0.9, 19 if name == 'gaia' else 20):.2f}, "
              f"50% at {crossing(c, 0.5, 19 if name == 'gaia' else 20):.2f}, median plateau 19-23: "
              f"{np.nanmedian(c[(centers > 19) & (centers < (21 if name == 'gaia' else 23))]):.3f}")
    fig.savefig(args.out, dpi=300)
    pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf)
    print(f"Saved {args.out} and {pdf}")
