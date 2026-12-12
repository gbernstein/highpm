"""All-sky skyproj maps (status, and fraction processed) of nside-32 healpixels whose exposures are all in GPR2/CAT.

An exposure belongs to a healpixel the same way the packing step picks them
(get_exposures_near_healpix: center in the pixel or one of its 8 neighbors).
The exposure universe is the skims in /data8/shared/decampm/{G,R,I,Z}/.
"""
import glob
import os
import re
import sys

import healpy as hp
import numpy as np
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from highpm.detection_packaging import exposure_radec, read_exposure_table  # noqa: E402
from skyproj_map import plot_skymap  # noqa: E402

D = "/data8/shared/decampm/"
NSIDE = 32
OUT = "gpr2_complete_allsky"
EXTENT = (-180, 180, -90, 40)  # RTN-011 frame extended to the south pole, as in skims_disc_map.py


def expnums_in(pattern, regex):
    return {int(re.search(regex, os.path.basename(f)).group(1)) for f in glob.glob(pattern)}


skims = set().union(*(expnums_in(f"{D}{b}/D*_{b.lower()}_cat.fits", r"D(\d+)_") for b in "GRIZ"))
gpr = set().union(*(expnums_in(f"{D}GPR2/CAT/{b}/gpr*_*_{b}.fits", r"gprx?_(\d+)_") for b in "griz"))

en, ra, dec = exposure_radec(read_exposure_table(
    "/home2/vwetzell/gitrepos/pixmappy/pixmappy/data/delveExposures.hdf5"))
keep = np.isin(en, list(skims))
en, ra, dec = en[keep], ra[keep], dec[keep]
print(f"{len(skims)} skims, {len(set(en))} with pointings; {len(gpr)} GPR2 exposures, "
      f"{len(gpr - skims)} of them not in skims")

npix = hp.nside2npix(NSIDE)
pix = hp.ang2pix(NSIDE, ra, dec, lonlat=True)
done = np.isin(en, list(gpr))
n_tot = np.bincount(pix, minlength=npix)
n_done = np.bincount(pix[done], minlength=npix)

# Sum over each pixel plus its 8 neighbors (the exposures that pixel needs).
nbrs = np.vstack([hp.get_all_neighbours(NSIDE, np.arange(npix)), np.arange(npix)])
valid = nbrs >= 0
need_tot = np.where(valid, n_tot[np.where(valid, nbrs, 0)], 0).sum(axis=0)
need_done = np.where(valid, n_done[np.where(valid, nbrs, 0)], 0).sum(axis=0)

has_exp = n_tot > 0  # only pixels with an exposure centered in them, as for pixel targets
frac = np.divide(need_done, need_tot, out=np.zeros(npix), where=need_tot > 0)
complete = has_exp & (need_done == need_tot)
partial = has_exp & ~complete & (need_done > 0)
print(f"{has_exp.sum()} healpixels with exposures: {complete.sum()} complete, "
      f"{partial.sum()} partial, {(has_exp & (need_done == 0)).sum()} untouched")

np.save(f"{OUT}.npy", np.nonzero(complete)[0])
np.savetxt(f"{OUT}.txt", np.c_[np.nonzero(has_exp)[0], need_tot[has_exp], need_done[has_exp]],
           fmt="%d", header="healpix n_needed n_in_gpr2")

pix = np.nonzero(has_exp)[0]
status = np.zeros(npix)
status[partial] = 1
status[complete] = 2
plot_skymap(extent=EXTENT, pixels=pix, values=status[pix], nside=NSIDE, vmin=-0.5, vmax=2.5,
            cmap=ListedColormap(["lightgray", "tab:orange", "tab:green"]), cbar_ticks=[0, 1, 2],
            cbar_ticklabels=["none", "partial", "complete"], label="Exposures in GPR2/CAT",
            title=f"All exposures in GPR2/CAT: {complete.sum()} / {has_exp.sum()} healpixels",
            out=f"{OUT}.png")
plot_skymap(extent=EXTENT, pixels=pix, values=frac[pix], nside=NSIDE, vmin=0, vmax=1,
            label="Fraction in GPR2/CAT", out=f"{OUT}_fraction.png")
print(f"saved {OUT}.npy, {OUT}.txt")
