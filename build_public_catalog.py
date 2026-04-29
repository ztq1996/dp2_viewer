"""
Build public per-tract depth catalog for the DP2 footprint viewer.

Outputs data/dp2_public_catalog.parquet containing:
  - Tract geometry  (center RA/Dec, 4 vertex corners, area)
  - N visits per band
  - Mean airmass per band
  - Theoretical 5-sigma depth per band: point source and extended source

Inputs:
  ../data/dp2_visits_table.ecsv                   visit metadata
  ../data/dp2_tracts_table.ecsv                   which tracts have coadds
  ../footprint_viewer/data/tract_summary.parquet  tract geometry + area
  GALSIM_CATALOG                                  galaxy HLR distribution

Usage:
  python build_public_catalog.py
"""

import math
import os
import warnings

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from photerr import LsstErrorModel

# ===========================================================================
# USER-CONFIGURABLE: PSF FWHM PER BAND (arcsec)
# Represents the median effective seeing for each band.
# ===========================================================================
PSF_FWHM = {
    "u": 1.18,
    "g": 1.26,
    "r": 1.26,
    "i": 1.24,
    "z": 1.17,
    "y": 1.25,
}

# Path to GalSim real galaxy catalog (used to derive the median galaxy
# half-light radius for the extended-source depth correction).
# The file is real_galaxy_catalog_23.5_example.fits from:
#   https://github.com/GalSim-developers/GalSim/tree/main/examples/data
GALSIM_CATALOG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "GalSim", "examples", "data",
    "real_galaxy_catalog_23.5_example.fits",
)

# ===========================================================================
# FIXED PARAMETERS
# ===========================================================================
BANDS = ["u", "g", "r", "i", "z", "y"]
LSSTCAM_FOV_DEG     = 1.75   # LSSTCam field-of-view radius (degrees)
FALLBACK_HLR_ARCSEC = 0.60   # fallback median galaxy HLR if catalog not found

# Grid resolution for fractional-overlap (drizzle) computation.
# N_GRID × N_GRID points tile each tract bounding box.
# 20 → ~2 % fractional error; higher is more accurate but slower.
N_GRID = 20

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
DATA_DIR      = os.path.join(_ROOT, "data")
TRACT_SUMMARY = os.path.join(_ROOT, "footprint_viewer", "data", "tract_summary.parquet")
OUTFILE       = os.path.join(_HERE, "data", "dp2_public_catalog.parquet")


# ===========================================================================
# GALAXY HALF-LIGHT RADIUS
# ===========================================================================
def get_median_galaxy_hlr() -> float:
    """Return median half-light radius (arcsec) from GalSim example catalog."""
    if not os.path.exists(GALSIM_CATALOG):
        warnings.warn(
            f"\nGalSim catalog not found at:\n  {GALSIM_CATALOG}\n"
            f"Using fallback median HLR = {FALLBACK_HLR_ARCSEC} arcsec.\n"
            f"To use real galaxy sizes, download real_galaxy_catalog_23.5_example.fits\n"
            f"from https://github.com/GalSim-developers/GalSim/tree/main/examples/data",
            stacklevel=2,
        )
        return FALLBACK_HLR_ARCSEC

    with fits.open(GALSIM_CATALOG) as hdul:
        cat = hdul[1].data
        print(f"  GalSim catalog columns: {list(cat.names)}")

        hlr = None
        for col in ["half_light_radius", "hlr", "HLR", "HALF_LIGHT_RADIUS"]:
            if col in cat.names:
                hlr = np.array(cat[col], dtype=float)
                print(f"  Using column '{col}' (assumed arcsec)")
                break

        if hlr is None:
            for col in ["flux_radius", "FLUX_RADIUS"]:
                if col in cat.names:
                    # COSMOS pixel scale = 0.03 arcsec/pixel
                    hlr = np.array(cat[col], dtype=float) * 0.03
                    print(f"  Using column '{col}' × 0.03 arcsec/px (COSMOS native scale)")
                    break

        if hlr is None:
            warnings.warn(
                f"No half-light radius column found in {GALSIM_CATALOG}. "
                f"Using fallback {FALLBACK_HLR_ARCSEC} arcsec.",
                stacklevel=2,
            )
            return FALLBACK_HLR_ARCSEC

    hlr = hlr[np.isfinite(hlr) & (hlr > 0)]
    med = float(np.median(hlr))
    print(
        f"  HLR distribution (n={len(hlr)}): "
        f"p25={np.percentile(hlr, 25):.3f}  median={med:.3f}  "
        f"p75={np.percentile(hlr, 75):.3f} arcsec"
    )
    return med


# ===========================================================================
# FRACTIONAL VISIT COVERAGE (drizzle)
# ===========================================================================
def compute_tract_fractions(ra_ctr, dec_ctr, verts,
                             visit_ra, visit_dec, visit_band, visit_airmass):
    """
    Compute per-band effective N_visits and area-weighted mean airmass for one
    tract using a grid-drizzle approach.

    A N_GRID × N_GRID grid tiles the tract bounding box.  For each visit whose
    circular FOV (radius LSSTCAM_FOV_DEG) might overlap the tract, the fraction
    of grid points inside the FOV is added to that band's effective N_visits
    tally.  Airmass is averaged weighted by that same fractional coverage.

    Returns
    -------
    n_eff    : {band: float}  fractional effective N_visits (e.g. 3.7 means
                              coverage equivalent to 3.7 fully-covering visits)
    mean_air : {band: float}  area-weighted mean airmass; NaN if n_eff == 0
    """
    ras  = [v[0] for v in verts]
    decs = [v[1] for v in verts]

    # Handle RA wrap-around: shift to a contiguous range
    if max(ras) - min(ras) > 180:
        ras = [r - 360.0 if r > 180.0 else r for r in ras]

    ra_min,  ra_max  = min(ras),  max(ras)
    dec_min, dec_max = min(decs), max(decs)
    half_diag = 0.5 * math.sqrt((ra_max - ra_min) ** 2 + (dec_max - dec_min) ** 2)

    # Regular grid within bounding box (interior points only, hence [1:-1])
    ra_g  = np.linspace(ra_min,  ra_max,  N_GRID + 2)[1:-1]
    dec_g = np.linspace(dec_min, dec_max, N_GRID + 2)[1:-1]
    gra, gdec = np.meshgrid(ra_g, dec_g)
    gra  = gra.ravel() % 360.0   # back to [0, 360]
    gdec = gdec.ravel()
    n_pts = len(gra)              # = N_GRID²

    # Pre-filter: keep only visits whose centre is within (FOV + half-diagonal)
    # of the tract centre — eliminates the vast majority of the 28k visits
    d_ra_c = (visit_ra - ra_ctr + 180.0) % 360.0 - 180.0
    cos_c  = math.cos(math.radians(dec_ctr))
    rough  = np.sqrt((d_ra_c * cos_c) ** 2 + (visit_dec - dec_ctr) ** 2)
    cand   = np.where(rough < LSSTCAM_FOV_DEG + half_diag + 0.2)[0]

    n_eff    = {b: 0.0          for b in BANDS}
    mean_air = {b: float("nan") for b in BANDS}

    if len(cand) == 0:
        return n_eff, mean_air

    c_ra  = visit_ra[cand]
    c_dec = visit_dec[cand]
    c_bnd = visit_band[cand]
    c_air = visit_airmass[cand]

    # Vectorised: angular separation from every candidate centre to every
    # grid point.  Shapes: (n_cand, n_pts)
    d_ra_cg = (gra[None, :] - c_ra[:, None] + 180.0) % 360.0 - 180.0
    cos_cg  = np.cos(np.radians(c_dec))[:, None]   # (n_cand, 1)
    sep_cg  = np.sqrt((d_ra_cg * cos_cg) ** 2 + (gdec[None, :] - c_dec[:, None]) ** 2)

    # Fraction of grid points inside FOV for each candidate visit: (n_cand,)
    fracs = (sep_cg < LSSTCAM_FOV_DEG).sum(axis=1) / n_pts

    for b in BANDS:
        bm = c_bnd == b
        if not bm.any():
            continue
        fb    = fracs[bm]
        total = float(fb.sum())
        n_eff[b] = total
        if total > 0:
            mean_air[b] = float(np.dot(fb, c_air[bm]) / total)

    return n_eff, mean_air


# ===========================================================================
# DEPTH CALCULATION
# ===========================================================================
def compute_m5_point_source(n_visits: dict, mean_airmass: dict) -> dict:
    """
    Theoretical 5-sigma point-source depths via photerr.LsstErrorModel.

    Sets nVisYr per band (nYrObs=1 so total visits = nVisYr) and per-band
    airmass; uses PSF_FWHM from module-level config. Bands with 0 visits
    return NaN.
    """
    # Use minimum 1 visit for photerr call; override result with NaN below
    nvis = {b: max(int(n_visits[b]), 1) for b in BANDS}
    air  = {
        b: float(mean_airmass[b]) if math.isfinite(mean_airmass[b]) else 1.15
        for b in BANDS
    }

    em     = LsstErrorModel(nVisYr=nvis, nYrObs=1, airmass=air, theta=PSF_FWHM)
    m5_all = em.getLimitingMags(coadded=True)

    return {b: (float(m5_all[b]) if n_visits[b] > 0 else float("nan")) for b in BANDS}


def compute_m5_extended(m5_ps: dict, galaxy_hlr_arcsec: float) -> dict:
    """
    5-sigma depth for a Gaussian source with half-light radius galaxy_hlr_arcsec.

    For a Gaussian galaxy (σ_gal = HLR / √(2 ln 2)) convolved with a Gaussian
    PSF (σ_PSF = FWHM / (2√(2 ln 2))), the matched-filter noise scales as σ_obs,
    so the depth penalty relative to a point source is:

        Δm = 1.25 × log10(1 + (2 × HLR / FWHM)²)

    This follows directly from σ_obs² = σ_PSF² + σ_gal²  →  Δm = 2.5×log10(σ_obs/σ_PSF).
    """
    result = {}
    for b in BANDS:
        m5 = m5_ps[b]
        if not math.isfinite(m5):
            result[b] = float("nan")
        else:
            delta_m = 1.25 * math.log10(1.0 + (2.0 * galaxy_hlr_arcsec / PSF_FWHM[b]) ** 2)
            result[b] = m5 - delta_m
    return result


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    os.makedirs(os.path.join(_HERE, "data"), exist_ok=True)

    print("Loading tables ...")
    visits      = Table.read(os.path.join(DATA_DIR, "dp2_visits_table.ecsv"))
    tracts_meta = Table.read(os.path.join(DATA_DIR, "dp2_tracts_table.ecsv"))
    tract_sum   = pd.read_parquet(TRACT_SUMMARY)
    print(f"  {len(visits):,} visits | {len(tracts_meta):,} coadd tracts | "
          f"{len(tract_sum):,} tract_summary rows")

    print("\nGalaxy half-light radius:")
    galaxy_hlr = get_median_galaxy_hlr()
    print(f"  → using HLR = {galaxy_hlr:.3f} arcsec for extended-source correction\n")

    # Pre-extract numpy arrays for fast per-tract iteration
    visit_ra      = np.array(visits["ra"],      dtype=float)
    visit_dec     = np.array(visits["dec"],     dtype=float)
    visit_band    = np.array([str(b) for b in visits["band"]])
    visit_airmass = np.array(visits["airmass"], dtype=float)

    # Geometry lookup by tract ID
    ts_by_id = {int(row["tract"]): row for _, row in tract_sum.iterrows()}

    print(f"Computing per-tract depths for {len(tracts_meta)} tracts "
          f"(N_GRID={N_GRID}, {N_GRID**2} sample points per tract) ...")
    rows = []

    for i, tract_row in enumerate(tracts_meta):
        tid = int(tract_row["tractId"])
        if tid not in ts_by_id:
            continue

        ts      = ts_by_id[tid]
        ra_ctr  = float(ts["ra_ctr"])
        dec_ctr = float(ts["dec_ctr"])
        verts   = [(float(ts[f"ra_v{j}"]), float(ts[f"dec_v{j}"])) for j in range(4)]

        row = {
            "tract":        tid,
            "ra_ctr":       ra_ctr,
            "dec_ctr":      dec_ctr,
            "area_arcmin2": float(ts["area_arcmin2"]),
        }
        for j in range(4):
            row[f"ra_v{j}"]  = verts[j][0]
            row[f"dec_v{j}"] = verts[j][1]

        # Fractional effective N_visits via grid-drizzle overlap
        n_eff_frac, mean_airmass = compute_tract_fractions(
            ra_ctr, dec_ctr, verts,
            visit_ra, visit_dec, visit_band, visit_airmass,
        )

        # Floor to integer for the photerr depth calculation
        n_visits_int = {b: int(n_eff_frac[b]) for b in BANDS}

        for b in BANDS:
            row[f"n_visits_{b}"]     = round(n_eff_frac[b], 3)  # fractional float
            row[f"mean_airmass_{b}"] = mean_airmass[b]

        m5_ps  = compute_m5_point_source(n_visits_int, mean_airmass)
        m5_ext = compute_m5_extended(m5_ps, galaxy_hlr)

        for b in BANDS:
            row[f"m5_ps_{b}"]  = m5_ps[b]
            row[f"m5_ext_{b}"] = m5_ext[b]

        rows.append(row)

        if (i + 1) % 200 == 0 or (i + 1) == len(tracts_meta):
            print(f"  [{i+1}/{len(tracts_meta)}]")

    df = pd.DataFrame(rows)
    df.to_parquet(OUTFILE)
    print(f"\nSaved {len(df)} tracts → {OUTFILE}")

    n_i = df["m5_ps_i"].notna().sum()
    eff_i = df["n_visits_i"]
    print(f"  i-band coverage    : {n_i}/{len(df)} tracts have int(N_eff) ≥ 1")
    print(f"  i-band N_eff (frac): median={eff_i.median():.1f}  "
          f"p5={eff_i.quantile(0.05):.1f}  p95={eff_i.quantile(0.95):.1f}")
    print(f"  i-band m5_ps       : {df['m5_ps_i'].min():.2f} – {df['m5_ps_i'].max():.2f}")
    print(f"  i-band m5_ext      : {df['m5_ext_i'].min():.2f} – {df['m5_ext_i'].max():.2f}")


if __name__ == "__main__":
    main()
