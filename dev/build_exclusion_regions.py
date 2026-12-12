#!/usr/bin/env python
"""Build config/exclusion_regions.yaml: large resolved galaxies + globular-cluster cores.

SExtractor shreds large nearby galaxies (e.g. NGC 300) into many spurious
detections, and globular-cluster cores are too crowded for reliable detections;
neither yields usable proper motions, and the dense patches break the pipeline.
Each such source becomes an exclusion ellipse (see
highpm.detection_packaging.exclusion_region_mask).

Galaxies follow the DES Y6 metadetection "big galaxy" extra masks
(github.com/beckermr/des-y6-analysis, 2024_04_22_big_ellip_gals):
semi_major = factor * D25, semi_minor = semi_major / R25, PA from HyperLEDA,
factor 0.75 by default and DES's hand-tuned values for their objects. We
skip DES's small B-mag-dependent circles around every B<18 galaxy (a
weak-lensing-strength cut; compact galaxies are already removed by the
SPREAD_MODEL cut) and instead apply the ellipses to every galaxy with
D25 >= --min-d25-arcmin, minus Local Group dwarfs (resolved into stars; they
are science targets, not shredded galaxies): every Local Volume Database
(Pace et al., github.com/apace7/local_volume_database) dwarf within
LG_MAX_DISTANCE_KPC (M31's distance), matched on position and size, except the
LMC and SMC (LG_DWARFS_MASKED), which are masked like any other large galaxy.
This unmasks DES's IC1613.

Globular clusters come from Harris (2010) mwgc.dat: a circle of radius
--gc-rh-factor * r_h (floor --gc-min-radius-arcmin) masking only the crowded
core. (DES Y6 Gold masked GCs/dSphs to radii up to 0.7 deg, which would remove
e.g. all of Sculptor.)

Both catalogs are limited to dec < +30 and |b| > 10. --download fetches
HyperLEDA in 2-deg dec strips (cached, so reruns resume) into a FITS table, the
Harris catalog, and the LVDB.
"""

import argparse
import os
import urllib.parse
import urllib.request

import fitsio
import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEFAULT_LEDA = os.path.join(REPO, "data", "hyperleda_dec30_b10.fits")
DEFAULT_HARRIS = os.path.join(REPO, "data", "harris2010_mwgc.dat")
DEFAULT_LVDB = os.path.join(REPO, "data", "lvdb_comb_all.fits")
DEFAULT_OUT = os.path.join(REPO, "config", "exclusion_regions.yaml")

LEDA_URL = "http://atlas.obs-hp.fr/hyperleda/fG.cgi"
LEDA_FIELDS = ["pgc", "objname", "objtype", "al2000", "de2000", "l2", "b2",
               "bt", "logd25", "logr25", "pa", "v"]
HARRIS_URL = "https://physics.mcmaster.ca/~harris/mwgc.dat"
LVDB_URL = ("https://github.com/apace7/local_volume_database/releases/download/"
            "v1.1.1/comb_all.fits")

DEC_MAX = 30.0
ABS_B_MIN = 10.0

# DES Y6 hand-tuned factors from make_masks_big_gals.ipynb (their fourth object,
# IC1613, is a Local Group dwarf and so is not masked here).
DES_FACTORS = {"NGC0055": 0.75, "NGC0253": 0.65, "NGC0300": 0.75}
DEFAULT_FACTOR = 0.75

# LVDB dwarfs (MW and M31 satellites, LG field dwarfs) no farther than M31
# (785 kpc, McConnachie 2012) are not masked: their stars are resolved and are
# science targets. Farther LVDB "local-field dwarfs" (WLM, NGC 3109, ..., and
# NGC 55 / NGC 300 at ~2 Mpc) are masked like any other large galaxy.
LG_DWARF_TABLES = ("dwarf_mw", "dwarf_m31", "dwarf_local_field")
LG_MAX_DISTANCE_KPC = 785.0
# ...except these, masked anyway (LVDB names): too crowded across their bodies.
LG_DWARFS_MASKED = ("LMC", "SMC")

# A HyperLEDA galaxy is the LG dwarf itself (not a background galaxy seen
# through it) if its center lies within SAT_MATCH_SEP_RHALF half-light radii
# (at least 2') of the dwarf's LVDB center AND its own radius D25/2 is at least
# SAT_MATCH_SIZE_RHALF of the dwarf's r_h. Catalog centers differ by up to
# ~1 deg for the Clouds, so position alone is not enough.
SAT_MATCH_SEP_RHALF = 1.5
SAT_MATCH_SIZE_RHALF = 0.25
SAT_MATCH_MIN_ARCMIN = 2.0


def download_hyperleda(outfile, cache_dir, step=2):
    os.makedirs(cache_dir, exist_ok=True)
    for low in range(-92, int(DEC_MAX), step):
        high = min(low + step, DEC_MAX)
        fname = os.path.join(cache_dir, f"hleda_low{low}_high{high:g}.csv")
        if os.path.exists(fname):
            continue
        sql = (f"de2000<={high} and de2000>{low} and objtype='G' "
               f"and abs(b2)>{ABS_B_MIN}")
        query = urllib.parse.urlencode({
            "n": "meandata", "c": "o", "of": "1,leda,simbad", "nra": "l",
            "nakd": "1", "d": ", ".join(LEDA_FIELDS), "sql": sql, "ob": "",
            "a": "csv[,]",
        })
        print("querying", sql)
        with urllib.request.urlopen(f"{LEDA_URL}?{query}", timeout=1800) as resp:
            text = resp.read().decode()
        if "end of data table" not in text and "returns no record" not in text:
            raise RuntimeError(f"incomplete HyperLEDA response for {sql!r}")
        with open(fname + ".tmp", "w") as f:
            f.write(text)
        os.rename(fname + ".tmp", fname)

    rows = []
    for fname in sorted(os.listdir(cache_dir)):
        with open(os.path.join(cache_dir, fname)) as f:
            for line in f:
                vals = [v.strip() for v in line.rstrip("\n").split(",")]
                if not line.strip() or line[0] == "#" or vals[0] == "pgc":
                    continue
                assert len(vals) == len(LEDA_FIELDS), (fname, line)
                rows.append(vals)

    dtype = [("pgc", "i8"), ("objname", "U28"), ("objtype", "U4")]
    dtype += [(name, "f8") for name in LEDA_FIELDS[3:]]
    data = np.zeros(len(rows), dtype=dtype)
    for name, col in zip(LEDA_FIELDS, zip(*rows)):
        if data.dtype[name].kind == "f":
            data[name] = [float(v) if v else np.nan for v in col]
        else:
            data[name] = col
    data["al2000"] *= 15.0  # hours -> degrees
    data = data[np.unique(data["pgc"], return_index=True)[1]]
    print(f"writing {len(data)} HyperLEDA galaxies to {outfile}")
    fitsio.write(outfile, data, clobber=True)


def read_harris(fname):
    """Harris (2010) Part I positions joined with Part III r_c, r_h (arcmin)."""
    with open(fname) as f:
        lines = f.read().splitlines()

    def section(header_word):
        start = next(i for i, s in enumerate(lines)
                     if s.split()[:2] == ["ID", header_word]) + 1
        out = {}
        for s in lines[start:]:
            if s.startswith("____"):
                break
            if s.strip():
                out[s[1:12].strip()] = s
        return out

    def sexa(s, scale):
        d, m, sec = (float(x) for x in s.split())
        sign = -1.0 if s.strip().startswith("-") else 1.0
        return sign * (abs(d) + m / 60 + sec / 3600) * scale

    def num(s):
        s = s.strip()
        return float(s) if s else np.nan

    part1, part3 = section("Name"), section("v_r")
    rows = []
    for gc_id, s in part1.items():
        s3 = part3.get(gc_id, "")
        rows.append((gc_id, sexa(s[25:37], 15.0), sexa(s[38:50], 1.0),
                     num(s[59:67]), num(s3[59:65]), num(s3[65:71])))
    return np.array(rows, dtype=[("id", "U12"), ("ra", "f8"), ("dec", "f8"),
                                 ("b", "f8"), ("r_c", "f8"), ("r_h", "f8")])


def read_lg_dwarfs(fname):
    """LVDB Local Group dwarfs: MW/M31 satellites and field dwarfs within LG_MAX_DISTANCE_KPC."""
    lvdb = fitsio.read(fname, columns=["name", "ra", "dec", "rhalf", "table", "distance"])
    keep = (np.isin(np.char.strip(lvdb["table"].astype(str)), LG_DWARF_TABLES)
            & (np.nan_to_num(lvdb["distance"], nan=np.inf) <= LG_MAX_DISTANCE_KPC)
            & ~np.isin(np.char.strip(lvdb["name"].astype(str)), LG_DWARFS_MASKED))
    return lvdb[keep]


def match_satellite(ra, dec, radius_arcmin, sats):
    """Name of the LG dwarf a galaxy of this center and radius is, or None."""
    cos_sep = (np.sin(np.radians(dec)) * np.sin(np.radians(sats["dec"]))
               + np.cos(np.radians(dec)) * np.cos(np.radians(sats["dec"]))
               * np.cos(np.radians(ra - sats["ra"])))
    sep = np.degrees(np.arccos(np.clip(cos_sep, -1, 1))) * 60  # arcmin
    rhalf = np.nan_to_num(sats["rhalf"])
    hit = np.flatnonzero((sep < np.maximum(SAT_MATCH_SEP_RHALF * rhalf, SAT_MATCH_MIN_ARCMIN))
                         & (radius_arcmin >= SAT_MATCH_SIZE_RHALF * rhalf))
    return None if hit.size == 0 else sats["name"][hit[np.argmin(sep[hit])]].strip()


def galaxy_regions(leda, min_d25_arcmin, sats):
    big = leda[np.isfinite(leda["logd25"])
               & (leda["logd25"] >= np.log10(min_d25_arcmin / 0.1))
               & (leda["de2000"] < DEC_MAX) & (np.abs(leda["b2"]) > ABS_B_MIN)]
    big = np.sort(big, order="logd25")[::-1]

    regions = []
    for gal in big:
        name = gal["objname"].strip()
        d25 = 0.1 * 10 ** gal["logd25"]  # arcmin
        satellite = match_satellite(gal["al2000"], gal["de2000"], d25 / 2, sats)
        if satellite is not None:
            print(f"skipping {name}: Local Group dwarf {satellite}")
            continue
        semi_major = DES_FACTORS.get(name, DEFAULT_FACTOR) * d25
        aratio = 10 ** gal["logr25"] if np.isfinite(gal["logr25"]) else 1.0
        pa = gal["pa"] if np.isfinite(gal["pa"]) else 0.0
        regions.append(dict(name=str(name), kind="galaxy", ra=gal["al2000"], dec=gal["de2000"],
                            major_arcmin=2 * semi_major,
                            minor_arcmin=2 * semi_major / aratio, pa_deg=pa))
    return regions


def report_inside_satellites(regions, sats):
    """Print masked regions within a LG dwarf's half-light radius, for review."""
    for r in regions:
        for sat in sats:
            cos_sep = (np.sin(np.radians(r["dec"])) * np.sin(np.radians(sat["dec"]))
                       + np.cos(np.radians(r["dec"])) * np.cos(np.radians(sat["dec"]))
                       * np.cos(np.radians(r["ra"] - sat["ra"])))
            sep = np.degrees(np.arccos(np.clip(cos_sep, -1, 1))) * 60
            if sep < np.nan_to_num(sat["rhalf"]) + r["major_arcmin"] / 2:
                print(f"  note: {r['kind']} {r['name']} (a={r['major_arcmin'] / 2:.1f}') lies "
                      f"{sep:.0f}' from {sat['name'].strip()} (r_h={sat['rhalf']:.1f}')")


def gc_regions(harris, rh_factor, min_radius_arcmin):
    gcs = harris[(harris["dec"] < DEC_MAX) & (np.abs(harris["b"]) > ABS_B_MIN)]
    regions = []
    for gc in gcs:
        radius = rh_factor * gc["r_h"] if np.isfinite(gc["r_h"]) else 0.0
        radius = max(radius, min_radius_arcmin)
        regions.append(dict(name=str(gc["id"]), kind="globular_cluster", ra=gc["ra"], dec=gc["dec"],
                            major_arcmin=2 * radius, minor_arcmin=2 * radius,
                            pa_deg=0.0))
    return regions


def write_yaml(fname, galaxies, gcs, args):
    def entries(regions):
        return [
            f"- name: {r['name']!r}\n  kind: {r['kind']}\n  ra: {r['ra']:.6f}\n  dec: {r['dec']:.6f}\n"
            f"  major_arcmin: {r['major_arcmin']:.3f}\n"
            f"  minor_arcmin: {r['minor_arcmin']:.3f}\n  pa_deg: {r['pa_deg']:.2f}\n"
            for r in regions
        ]

    header = f"""\
# Known extended/crowded sources whose detections should be masked out of the
# proper-motion pipeline (see highpm.detection_packaging.exclusion_region_mask,
# wired into clean_cat via config['exclusion_regions_file']).
#
# GENERATED by dev/build_exclusion_regions.py -- edit that script, not this file.
#
# Each entry defines an on-sky exclusion ellipse:
#   name          : label only, not used by the code
#   kind          : galaxy | globular_cluster, label only
#   ra, dec       : ellipse center, J2000 degrees
#   major_arcmin  : full-axis major diameter, arcmin
#   minor_arcmin  : full-axis minor diameter, arcmin
#   pa_deg        : position angle of the major axis, degrees East of North
#
# All regions have dec < {DEC_MAX:g} and |b| > {ABS_B_MIN:g}.
"""
    gal_header = f"""
# Large galaxies: HyperLEDA D25 >= {args.min_d25_arcmin:g}', DES Y6 metadetection
# big-galaxy ellipses (semi-major = {DEFAULT_FACTOR} * D25 unless DES hand-tuned,
# semi-minor = semi-major / R25, HyperLEDA PA), Local Group dwarfs within
# {LG_MAX_DISTANCE_KPC:g} kpc (LVDB, out to M31's distance) excluded except the
# {" and ".join(LG_DWARFS_MASKED)}.
"""
    gc_header = f"""
# Globular-cluster cores: Harris (2010), radius = {args.gc_rh_factor:g} * r_h,
# at least {args.gc_min_radius_arcmin:g}'.
"""
    with open(fname, "w") as f:
        f.write(header + gal_header)
        f.writelines(entries(galaxies))
        f.write(gc_header)
        f.writelines(entries(gcs))
    print(f"wrote {len(galaxies)} galaxies + {len(gcs)} globular clusters to {fname}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true",
                        help="fetch HyperLEDA and Harris catalogs before building")
    parser.add_argument("--hyperleda", default=DEFAULT_LEDA)
    parser.add_argument("--harris", default=DEFAULT_HARRIS)
    parser.add_argument("--lvdb", default=DEFAULT_LVDB, help="Local Volume Database comb_all.fits")
    parser.add_argument("--cache-dir", default=os.path.join(REPO, "data", "hyperleda_csv"),
                        help="per-dec-strip HyperLEDA CSVs")
    parser.add_argument("--output", default=DEFAULT_OUT)
    parser.add_argument("--min-d25-arcmin", type=float, default=4.0)
    parser.add_argument("--gc-rh-factor", type=float, default=1.5)
    parser.add_argument("--gc-min-radius-arcmin", type=float, default=1.0)
    args = parser.parse_args()

    if args.download:
        download_hyperleda(args.hyperleda, args.cache_dir)
        urllib.request.urlretrieve(HARRIS_URL, args.harris)
        urllib.request.urlretrieve(LVDB_URL, args.lvdb)

    galaxies = galaxy_regions(fitsio.read(args.hyperleda), args.min_d25_arcmin,
                              read_lg_dwarfs(args.lvdb))
    gcs = gc_regions(read_harris(args.harris), args.gc_rh_factor, args.gc_min_radius_arcmin)
    report_inside_satellites(galaxies + gcs, read_lg_dwarfs(args.lvdb))
    write_yaml(args.output, galaxies, gcs, args)


if __name__ == "__main__":
    main()
