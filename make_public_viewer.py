"""
Read data/dp2_public_catalog.parquet and produce a self-contained HTML
viewer of the DP2 footprint with theoretical depth predictions.

Run build_public_catalog.py first to create the input parquet.
"""

import json
import math
import os
import warnings

import numpy as np
import pandas as pd

_HERE   = os.path.dirname(os.path.abspath(__file__))
INFILE  = os.path.join(_HERE, "data", "dp2_public_catalog.parquet")
OUTFILE = os.path.join(_HERE, "data", "dp2_footprint_public.html")
DESI_FITS  = os.path.join(_HERE, "data", "LRG_SGC_clustering.dat.fits")
DESI_CACHE = os.path.join(_HERE, "data", "desi_sgc_footprint.json")

BANDS = ["u", "g", "r", "i", "z", "y"]


# ──────────────────────────────────────────────────────────────────────────────
# Galactic plane overlay
# ──────────────────────────────────────────────────────────────────────────────
def compute_galactic_lines():
    """
    Return {b_deg_str: [[ra, dec], ...]} for b = 0, ±15°.
    Points sampled every 0.5° in galactic longitude.
    """
    from astropy.coordinates import SkyCoord, Galactic
    import astropy.units as u

    l_vals = np.linspace(0, 360, 721, endpoint=False)
    result = {}
    for b_deg in [0, 15, -15]:
        coords = SkyCoord(l=l_vals * u.deg, b=b_deg * u.deg, frame=Galactic)
        eq = coords.icrs
        result[str(b_deg)] = [
            [round(float(r), 4), round(float(d), 4)]
            for r, d in zip(eq.ra.deg, eq.dec.deg)
        ]
    return result


# ──────────────────────────────────────────────────────────────────────────────
# DESI DR1 footprint overlay
# ──────────────────────────────────────────────────────────────────────────────
def compute_desi_footprint():
    """
    Build the DESI SGC footprint boundary from the LRG clustering catalog.

    Approach:
      1. Mark nside=64 HEALPix pixels occupied by ≥1 LRG.
      2. Sample the boolean mask onto a 0.25° RA/Dec grid.
      3. Smooth with a Gaussian filter (σ=1.5 grid cells) to round off pixel
         corners; extract contour at level 0.5.

    Returns a list of polylines [[ra, dec], ...].
    Cached to data/desi_sgc_footprint.json.

    # Commented out: original tiles-main.ecsv download approach
    # DESI_TILES_URL = (
    #     "https://data.desi.lbl.gov/public/dr1/survey/ops/surveyops/"
    #     "tags/1.0/ops/tiles-main.ecsv"
    # )
    # DESI_FOV_DEG = 1.6078
    # Downloads tile list, builds HEALPix mask via query_disc per tile,
    # then runs the same contour extraction below.
    """
    if os.path.exists(DESI_CACHE):
        print(f"  Loading cached DESI SGC footprint from {DESI_CACHE}")
        with open(DESI_CACHE) as f:
            return json.load(f)

    try:
        import healpy as hp
    except ImportError:
        warnings.warn("healpy not installed — DESI footprint overlay skipped.")
        return []

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import fitsio
    from scipy.ndimage import gaussian_filter

    print(f"  Reading {DESI_FITS} ...")
    d   = fitsio.read(DESI_FITS, columns=["RA", "DEC"])
    ra  = np.array(d["RA"],  dtype=float)
    dec = np.array(d["DEC"], dtype=float)
    print(f"  {len(ra)} LRG objects, RA=[{ra.min():.1f},{ra.max():.1f}], "
          f"Dec=[{dec.min():.1f},{dec.max():.1f}]")

    # Build HEALPix mask: mark any pixel touched by ≥1 LRG
    nside = 64  # pixel size ≈ 0.92°; no isolated pixels at this resolution
    pix   = hp.ang2pix(nside, np.radians(90 - dec), np.radians(ra))
    hpx   = np.zeros(hp.nside2npix(nside), dtype=bool)
    hpx[pix] = True
    print(f"  {hpx.sum()} / {len(hpx)} HEALPix pixels in footprint")

    # Sample mask onto a 0.25° RA/Dec grid
    ra_g  = np.linspace(0, 360, 1441)
    dec_g = np.linspace(-90, 90, 721)
    RA_g, DEC_g = np.meshgrid(ra_g, dec_g)
    pix_g  = hp.ang2pix(nside, np.radians(90 - DEC_g), np.radians(RA_g))
    mask_g = hpx[pix_g].astype(float)

    # Smooth to round off HEALPix pixel corners before contouring
    mask_sm = gaussian_filter(mask_g, sigma=1.5)

    # Extract boundary paths
    fig, ax = plt.subplots(1, 1)
    cs = ax.contour(ra_g, dec_g, mask_sm, levels=[0.5])
    paths = []
    for seg_list in cs.allsegs:
        for verts in seg_list:
            if len(verts) >= 3:
                paths.append([
                    [round(float(v[0]), 3), round(float(v[1]), 3)]
                    for v in verts
                ])
    plt.close(fig)
    print(f"  DESI SGC footprint: {len(paths)} segments, "
          f"{sum(len(p) for p in paths)} points")

    with open(DESI_CACHE, "w") as f:
        json.dump(paths, f)
    print(f"  Cached to {DESI_CACHE}")
    return paths


def add_tract_extras(tracts):
    """
    Compute and attach two per-tract scalar fields:
      gal_b   – |galactic latitude| of the tract centre (degrees)
      in_desi – 1 if the tract centre falls inside the DESI SGC footprint, else 0
    """
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    import healpy as hp
    import fitsio

    ra_arr  = np.array([t["ra_ctr"]  if t["ra_ctr"]  is not None else float("nan")
                        for t in tracts])
    dec_arr = np.array([t["dec_ctr"] if t["dec_ctr"] is not None else float("nan")
                        for t in tracts])
    valid = np.isfinite(ra_arr) & np.isfinite(dec_arr)

    # Galactic latitude |b|
    gal_b = np.full(len(tracts), float("nan"))
    if valid.any():
        coords = SkyCoord(ra=ra_arr[valid] * u.deg, dec=dec_arr[valid] * u.deg,
                          frame="icrs")
        gal_b[valid] = np.abs(coords.galactic.b.deg)

    # DESI SGC in-footprint: same nside=64 mask used for the boundary overlay
    in_desi = np.zeros(len(tracts), dtype=int)
    try:
        nside = 64
        d_fits = fitsio.read(DESI_FITS, columns=["RA", "DEC"])
        pix = hp.ang2pix(nside,
                         np.radians(90 - np.array(d_fits["DEC"], dtype=float)),
                         np.radians(np.array(d_fits["RA"],  dtype=float)))
        hpx = np.zeros(hp.nside2npix(nside), dtype=bool)
        hpx[pix] = True
        t_pix = hp.ang2pix(nside, np.radians(90 - dec_arr), np.radians(ra_arr))
        in_desi[valid] = hpx[t_pix[valid]].astype(int)
    except Exception as e:
        warnings.warn(f"Could not compute DESI in-footprint flags: {e}")

    for i, t in enumerate(tracts):
        t["gal_b"]   = None if np.isnan(gal_b[i]) else round(float(gal_b[i]), 2)
        t["in_desi"] = int(in_desi[i])
    return tracts


def nan_to_none(v, decimals=5):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    return round(f, decimals)


def main():
    df = pd.read_parquet(INFILE)
    print(f"Read {len(df)} tracts from {INFILE}")

    tracts = []
    for row in df.to_dict("records"):
        d = {
            "tract":   int(row["tract"]),
            "ra_ctr":  nan_to_none(row["ra_ctr"],  5),
            "dec_ctr": nan_to_none(row["dec_ctr"], 5),
            "area":    nan_to_none(row["area_arcmin2"], 1),
            "verts":   [
                [round(float(row[f"ra_v{j}"]),  5),
                 round(float(row[f"dec_v{j}"]), 5)]
                for j in range(4)
            ],
            "n":   {b: nan_to_none(row[f"n_visits_{b}"], 1) for b in BANDS},
            "air": {b: nan_to_none(row[f"mean_airmass_{b}"], 3) for b in BANDS},
            "ps":  {b: nan_to_none(row[f"m5_ps_{b}"],  2)   for b in BANDS},
            "ext": {b: nan_to_none(row[f"m5_ext_{b}"], 2)   for b in BANDS},
        }
        tracts.append(d)

    print("\nComputing per-tract galactic latitude and DESI flags ...")
    tracts = add_tract_extras(tracts)

    print("\nComputing galactic plane lines ...")
    gal_lines = compute_galactic_lines()

    print("\nComputing DESI DR1 footprint ...")
    desi_fp = compute_desi_footprint()

    tract_json = json.dumps(tracts)
    gal_json   = json.dumps(gal_lines)
    desi_json  = json.dumps(desi_fp)

    html = HTML_TEMPLATE.replace("__TRACT_DATA__",  tract_json)
    html = html.replace("__GALACTIC_LINES__", gal_json)
    html = html.replace("__DESI_FOOTPRINT__", desi_json)

    with open(OUTFILE, "w") as f:
        f.write(html)
    print(f"Wrote {OUTFILE}")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DP2 Footprint Viewer (Public)</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: 'Helvetica Neue', Arial, sans-serif; background: #f5f5f5; color: #222; }

#header { padding: 10px 20px; background: #fff; border-bottom: 1px solid #ddd;
          display: flex; align-items: center; gap: 20px; flex-wrap: wrap; }
#header h1 { font-size: 17px; font-weight: 600; color: #333; white-space: nowrap; }
.ctrl { display: flex; align-items: center; gap: 6px; font-size: 13px; }
.ctrl label { color: #555; }
.ctrl select { background:#fff; color:#333; border:1px solid #bbb; border-radius:4px;
               padding:4px 8px; font-size:13px; }
.ctrl button { background:#4a7cbf; color:#fff; border:none; border-radius:4px;
               padding:5px 12px; cursor:pointer; font-size:13px; }
.ctrl button:hover { background:#3a6aaa; }

#filters-bar { padding:6px 20px; background:#fafafa; border-bottom:1px solid #ddd;
               display:none; flex-wrap:wrap; gap:6px; align-items:center; }

#info-bar { padding:6px 20px; background:#e8eef5; font-size:13px; display:flex;
            gap:20px; border-bottom:1px solid #ddd; flex-wrap:wrap; }

#map-container { position:relative; width:100%; }
svg { display:block; }
.graticule { fill:none; stroke:#ccc; stroke-width:0.5; }
.outline   { fill:none; stroke:#999; stroke-width:1.2; }
.tract     { stroke:rgba(0,0,0,0.1); stroke-width:0.3; cursor:pointer; }
.tract.highlighted { stroke:#d32f2f; stroke-width:2.5; }
.tract:hover       { stroke:#333;    stroke-width:1.5; }

#tooltip {
  position:absolute; pointer-events:none; display:none;
  background:rgba(255,255,255,0.97); border:1px solid #aaa; border-radius:6px;
  padding:10px 14px; font-size:12px; line-height:1.6; max-width:400px;
  z-index:100; box-shadow:0 2px 8px rgba(0,0,0,0.15);
}
#tooltip .tt-title  { font-weight:700; font-size:14px; color:#1a5276; margin-bottom:4px; }
#tooltip .tt-meta   { color:#555; margin-bottom:6px; }
#tooltip table      { border-collapse:collapse; width:100%; font-size:11.5px; }
#tooltip th         { color:#888; font-weight:600; text-align:right; padding:1px 6px; border-bottom:1px solid #eee; }
#tooltip th:first-child { text-align:center; }
#tooltip td         { text-align:right; padding:1px 6px; font-family:monospace; }
#tooltip td:first-child { text-align:center; font-weight:600; color:#333; }
#tooltip tr.cur-band td { background:#eef4fb; }

#colorbar-container { position:absolute; right:20px; top:60px; }
#colorbar-canvas    { width:24px; height:220px; border:1px solid #aaa; border-radius:2px; display:block; }
#cb-title { font-size:11px; color:#666; text-align:right; margin-bottom:4px; }
#cb-labels { position:relative; width:52px; height:220px; flex-shrink:0; }

/* Overlay toggle buttons: green = on, grey = off */
.ctrl button.overlay-on  { background: #388e3c; }
.ctrl button.overlay-on:hover { background: #2e7d32; }
.ctrl button.overlay-off { background: #999; color: #eee; }
.ctrl button.overlay-off:hover { background: #777; }

/* Filter rows */
.filter-row { display:inline-flex; align-items:center; gap:4px; background:#e8eef5;
              border:1px solid #ccd; border-radius:4px; padding:3px 8px; font-size:13px; }
.filter-row select, .filter-row input {
  background:#fff; color:#333; border:1px solid #bbb; border-radius:3px;
  padding:2px 6px; font-size:12px; }
.filter-row input[type=number] { width:70px; }
.filter-row button { border:none; border-radius:3px; padding:2px 8px; cursor:pointer; font-size:12px; }
.filter-row .f-apply  { background:#4a7cbf; color:#fff; }
.filter-row .f-remove { background:#999;    color:#fff; }
.filter-row.active    { border-color:#4a7cbf; background:#dce8f5; }
</style>
</head>
<body>

<div id="header">
  <h1>DP2 Footprint Viewer (Public)</h1>

  <div class="ctrl">
    <label>Color by:</label>
    <select id="color-qty">
      <option value="ps"  selected>Point Source Depth (5σ)</option>
      <option value="ext">Extended Source Depth (5σ)</option>
      <option value="n"  >N Visits</option>
      <option value="air">Mean Airmass</option>
    </select>
  </div>
  <div class="ctrl">
    <label>Band:</label>
    <select id="color-band">
      <option>u</option><option>g</option><option>r</option>
      <option value="i" selected>i</option>
      <option>z</option><option>y</option>
    </select>
  </div>

  <div class="ctrl">
    <button id="toggle-gal-btn"  class="overlay-on">Galactic Plane</button>
    <button id="toggle-desi-btn" class="overlay-on">DESI SGC</button>
  </div>

  <div class="ctrl">
    <button id="add-filter-btn">+ Add Filter</button>
    <button id="toggle-filters-btn" style="background:#388e3c;">Filters: ON</button>
    <button id="clear-all-btn" style="background:#c62828;">Clear All</button>
  </div>
</div>

<div id="filters-bar"></div>

<div id="info-bar">
  <span>Tracts: <b id="total-tracts"></b></span>
  <span>Area: <b id="total-area"></b> deg²</span>
  <span id="sel-info" style="color:#c62828; font-weight:600;"></span>
</div>

<div id="map-container">
  <svg id="map"></svg>
  <div id="tooltip"></div>
  <div id="colorbar-container">
    <div id="cb-title"></div>
    <div style="display:flex; align-items:flex-start; gap:4px;">
      <div id="cb-labels"></div>
      <canvas id="colorbar-canvas"></canvas>
    </div>
  </div>
</div>

<footer style="padding:8px 20px; font-size:11px; color:#999; text-align:left; line-height:1.6;">
  <p>DP2 Footprint Viewer — depths are theoretical predictions based on N-visits and PSF FWHM presented in <a href="https://rtn-011.lsst.io/" target="_blank" style="color:#999;">rtn-011</a>, using the <a href="https://github.com/jfcrenshaw/photerr" target="_blank" style="color:#999;">photerr</a> LSST noise model.</p>
  <p>This viewer was created by Tianqing Zhang and Shrihan Agarwal. The data presented herein are intended for Rubin Observatory data rights holders.</p>
  <p>&copy; 2026 Vera C. Rubin Observatory. All rights reserved.</p>
</footer>

<script>
// ============================================================
// Data
// ============================================================
let DATA = __TRACT_DATA__;

const GALACTIC_LINES = __GALACTIC_LINES__;
const DESI_FOOTPRINT = __DESI_FOOTPRINT__;

const BANDS = ["u","g","r","i","z","y"];

const QTY_META = {
  ps:      { label: "Point Source Depth (5σ)", unit: "mag", fmt: 2 },
  ext:     { label: "Extended Source Depth (5σ)", unit: "mag", fmt: 2 },
  n:       { label: "N Visits",     unit: "",    fmt: 0 },
  air:     { label: "Mean Airmass", unit: "",    fmt: 3 },
  gal_b:   { label: "|Galactic latitude| (deg)", unit: "deg", fmt: 1, scalar: true },
  in_desi: { label: "In DESI SGC",  unit: "",    fmt: 0, scalar: true, bool: true },
};

// Data accessor: d[qty][band] for band-indexed; d[qty] for scalars.
function getValue(d, qty, band) {
  const raw = d[qty];
  if (raw == null) return null;
  if (typeof raw === "number") return isNaN(raw) ? null : raw;  // scalar
  const v = raw[band];
  return (v == null || (typeof v === "number" && isNaN(v))) ? null : v;
}

// ============================================================
// Mollweide projection (unchanged from original)
// ============================================================
const PI = Math.PI, HALF_PI = PI/2, DEG = PI/180, SQRT2 = Math.sqrt(2);

function mollweideRaw(lambda, phi) {
  let theta = phi;
  if (Math.abs(phi) < HALF_PI) {
    const k = PI * Math.sin(phi);
    for (let i = 0; i < 25; i++) {
      const t2 = 2*theta, d = (t2 + Math.sin(t2) - k)/(2 + 2*Math.cos(t2));
      theta -= d;
      if (Math.abs(d) < 1e-8) break;
    }
  }
  return [(2*SQRT2/PI)*lambda*Math.cos(theta), SQRT2*Math.sin(theta)];
}

function projectPoint(ra, dec) {
  let lon = ra > 180 ? ra - 360 : ra;
  return mollweideRaw(-lon*DEG, dec*DEG);
}

const WIDTH = 1200, HEIGHT = 600;
const SCALE = Math.min(WIDTH/(4*SQRT2), HEIGHT/(2*SQRT2)) * 0.90;
const CX = WIDTH/2, CY = HEIGHT/2;

function toSVG(ra, dec) {
  const [x,y] = projectPoint(ra, dec);
  return [CX + x*SCALE, CY - y*SCALE];
}

// ============================================================
// Graticule
// ============================================================
function makeGraticule() {
  const paths = [];
  for (let ra = 0; ra < 360; ra += 30) {
    let pts = [];
    for (let lat = -90; lat <= 90; lat += 1) pts.push(toSVG(ra, lat));
    paths.push(pts);
  }
  for (let lat = -60; lat <= 60; lat += 30) {
    let pts = [];
    for (let ra = 0; ra <= 360; ra += 1) pts.push(toSVG(ra, lat));
    paths.push(pts);
  }
  return paths;
}
function makeOutline() {
  let pts = [];
  for (let lat = -90; lat <= 90; lat += 0.5) pts.push(toSVG(180.001, lat));
  for (let lat = 90; lat >= -90; lat -= 0.5) pts.push(toSVG(179.999, lat));
  return pts;
}

// ============================================================
// Colormaps
// ============================================================
function colormap(t) {
  t = Math.max(0, Math.min(1, t));
  const stops = [
    [0.0,  0.18,0.0, 0.53],[0.15,0.0, 0.24,0.95],[0.30,0.0, 0.75,0.95],
    [0.45,0.0, 0.85,0.25],[0.60,0.55,0.90,0.0 ],[0.75,1.0, 0.85,0.0 ],
    [0.90,1.0, 0.45,0.0 ],[1.0, 0.8, 0.0, 0.0 ],
  ];
  for (let i = 0; i < stops.length-1; i++) {
    if (t <= stops[i+1][0]) {
      const f = (t-stops[i][0])/(stops[i+1][0]-stops[i][0]);
      const r = Math.round(255*(stops[i][1]+f*(stops[i+1][1]-stops[i][1])));
      const g = Math.round(255*(stops[i][2]+f*(stops[i+1][2]-stops[i][2])));
      const b = Math.round(255*(stops[i][3]+f*(stops[i+1][3]-stops[i][3])));
      return `rgb(${r},${g},${b})`;
    }
  }
  return `rgb(204,0,0)`;
}

// ============================================================
// Overlay helpers
// ============================================================
let galacticVisible = true;
let desiVisible     = true;

// Split a [[ra, dec], ...] polyline at the Mollweide seam (RA≈180°).
// Two consecutive projected points with |ΔX| > 200 px indicate a map-edge
// crossing that must not be connected.
function splitAtMapEdge(pts) {
  const segments = [];
  let cur = [];
  let prevX = null;
  for (const [ra, dec] of pts) {
    const [x] = toSVG(ra, dec);
    if (prevX !== null && Math.abs(x - prevX) > 200) {
      if (cur.length > 1) segments.push(cur);
      cur = [];
    }
    cur.push([ra, dec]);
    prevX = x;
  }
  if (cur.length > 1) segments.push(cur);
  return segments;
}

function ptsToPathD(pts) {
  return "M" + pts.map(([ra, dec]) => toSVG(ra, dec).join(",")).join("L");
}

function drawOverlays() {
  const NS  = "http://www.w3.org/2000/svg";
  const svg = document.getElementById("map");

  // Remove stale overlay groups
  for (const id of ["galactic-layer", "desi-layer"]) {
    const old = document.getElementById(id);
    if (old) old.remove();
  }

  // ── Galactic plane ──────────────────────────────────────────
  const galG = document.createElementNS(NS, "g");
  galG.id = "galactic-layer";
  galG.style.display = galacticVisible ? "" : "none";

  const galStyle = {
    "0":   { dash: "",    width: 1.8, opacity: 0.9  },
    "15":  { dash: "6,4", width: 1.1, opacity: 0.75 },
    "-15": { dash: "6,4", width: 1.1, opacity: 0.75 },
  };

  for (const [key, pts] of Object.entries(GALACTIC_LINES)) {
    const s = galStyle[key];
    for (const seg of splitAtMapEdge(pts)) {
      const el = document.createElementNS(NS, "path");
      el.setAttribute("d", ptsToPathD(seg));
      el.setAttribute("fill", "none");
      el.setAttribute("stroke", "#666666");
      el.setAttribute("stroke-width", s.width);
      el.setAttribute("stroke-opacity", s.opacity);
      if (s.dash) el.setAttribute("stroke-dasharray", s.dash);
      galG.appendChild(el);
    }
  }
  svg.appendChild(galG);

  // ── DESI DR1 footprint ──────────────────────────────────────
  const desiG = document.createElementNS(NS, "g");
  desiG.id = "desi-layer";
  desiG.style.display = desiVisible ? "" : "none";

  for (const pts of DESI_FOOTPRINT) {
    for (const seg of splitAtMapEdge(pts)) {
      const el = document.createElementNS(NS, "path");
      el.setAttribute("d", ptsToPathD(seg));
      el.setAttribute("fill", "none");
      el.setAttribute("stroke", "#2e7d32");
      el.setAttribute("stroke-width", 2.5);
      el.setAttribute("stroke-opacity", 0.85);
      desiG.appendChild(el);
    }
  }
  svg.appendChild(desiG);
}

function toggleGalactic() {
  galacticVisible = !galacticVisible;
  const g   = document.getElementById("galactic-layer");
  if (g) g.style.display = galacticVisible ? "" : "none";
  const btn = document.getElementById("toggle-gal-btn");
  btn.className = galacticVisible ? "overlay-on" : "overlay-off";
}

function toggleDESI() {
  desiVisible = !desiVisible;
  const g   = document.getElementById("desi-layer");
  if (g) g.style.display = desiVisible ? "" : "none";
  const btn = document.getElementById("toggle-desi-btn");
  btn.className = desiVisible ? "overlay-on" : "overlay-off";
}

// ============================================================
// Map rendering
// ============================================================
let tractEls = [];

function renderMap() {
  const svg = document.getElementById("map");
  svg.setAttribute("width", WIDTH);
  svg.setAttribute("height", HEIGHT);
  svg.setAttribute("viewBox", `0 0 ${WIDTH} ${HEIGHT}`);
  svg.style.background = "#fff";
  const NS = "http://www.w3.org/2000/svg";

  const outEl = document.createElementNS(NS,"path");
  outEl.setAttribute("class","outline");
  outEl.setAttribute("d","M"+makeOutline().map(p=>p.join(",")).join("L")+"Z");
  svg.appendChild(outEl);

  for (const pts of makeGraticule()) {
    const el = document.createElementNS(NS,"path");
    el.setAttribute("class","graticule");
    el.setAttribute("d","M"+pts.map(p=>p.join(",")).join("L"));
    svg.appendChild(el);
  }

  // RA labels
  for (let ra = 0; ra < 360; ra += 30) {
    const [x,y] = toSVG(ra,-5);
    const t = document.createElementNS(NS,"text");
    t.setAttribute("x",x); t.setAttribute("y",y);
    t.setAttribute("text-anchor","middle"); t.setAttribute("font-size","11"); t.setAttribute("fill","#999");
    t.textContent = ra+"°";
    svg.appendChild(t);
  }
  // Dec labels
  for (let dec = -60; dec <= 60; dec += 30) {
    if (dec === 0) continue;
    const [x,y] = toSVG(0,dec);
    const t = document.createElementNS(NS,"text");
    t.setAttribute("x",x+8); t.setAttribute("y",y+4);
    t.setAttribute("font-size","11"); t.setAttribute("fill","#999");
    t.textContent = (dec>0?"+":"")+dec+"°";
    svg.appendChild(t);
  }

  tractEls = [];
  const g = document.createElementNS(NS,"g");
  svg.appendChild(g);

  for (let i = 0; i < DATA.length; i++) {
    const verts = DATA[i].verts;
    const rasW  = verts.map(v => v[0]>180 ? v[0]-360 : v[0]);
    if (Math.max(...rasW)-Math.min(...rasW) > 180) { tractEls.push(null); continue; }
    const el = document.createElementNS(NS,"polygon");
    el.setAttribute("points", verts.map(v=>toSVG(v[0],v[1]).join(",")).join(" "));
    el.setAttribute("class","tract");
    el.dataset.idx = i;
    g.appendChild(el);
    tractEls.push(el);
  }

  g.addEventListener("mousemove", e => { if (e.target.dataset.idx!=null) showTooltip(+e.target.dataset.idx, e); });
  g.addEventListener("mouseleave", () => { document.getElementById("tooltip").style.display="none"; });

  const totalArea = DATA.reduce((s,d) => s+(d.area||0), 0);
  document.getElementById("total-tracts").textContent = DATA.length;
  document.getElementById("total-area").textContent   = (totalArea/3600).toFixed(1);

  updateColors();
  drawOverlays();
}

// ============================================================
// Color update
// ============================================================
function updateColors() {
  const qty  = document.getElementById("color-qty").value;
  const band = document.getElementById("color-band").value;
  const meta = QTY_META[qty];

  const vals   = DATA.map(d => getValue(d, qty, band));
  const finite = vals.filter(v => v!=null && isFinite(v)).sort((a,b)=>a-b);

  if (finite.length === 0) {
    tractEls.forEach(el => { if(el) { el.setAttribute("fill","#ddd"); el.setAttribute("fill-opacity","0.5"); }});
    return;
  }

  const vmin = finite[Math.floor(finite.length*0.02)];
  const vmax = finite[Math.floor(finite.length*0.98)];
  const range = vmax-vmin || 1;

  for (let i = 0; i < DATA.length; i++) {
    if (!tractEls[i]) continue;
    const v = vals[i];
    if (v==null || !isFinite(v)) {
      tractEls[i].setAttribute("fill","#ddd");
      tractEls[i].setAttribute("fill-opacity","0.5");
    } else {
      tractEls[i].setAttribute("fill", colormap((v-vmin)/range));
      tractEls[i].setAttribute("fill-opacity","0.85");
    }
  }

  const label = `${band}-band ${meta.label}`;
  drawColorbar(vmin, vmax, label, meta.fmt);
}

function drawColorbar(vmin, vmax, label, fmt) {
  const canvas = document.getElementById("colorbar-canvas");
  const ctx = canvas.getContext("2d");
  canvas.width = 24; canvas.height = 220;
  for (let y = 0; y < 220; y++) { ctx.fillStyle = colormap(1-y/219); ctx.fillRect(0,y,24,1); }
  document.getElementById("cb-title").textContent = label;
  const labelsDiv = document.getElementById("cb-labels");
  labelsDiv.innerHTML = "";
  for (let i = 0; i <= 5; i++) {
    const frac = i/5;
    const el = document.createElement("div");
    // top centres each label on the corresponding colour in the 220px gradient;
    // labels div is the same height as the canvas and sits directly beside it.
    el.style.cssText = `position:absolute; right:0; top:${Math.round(frac*220) - 7}px; font-size:11px; color:#555; font-family:monospace; text-align:right; white-space:nowrap;`;
    el.textContent = (vmax - frac*(vmax-vmin)).toFixed(fmt);
    labelsDiv.appendChild(el);
  }
}

// ============================================================
// Tooltip
// ============================================================
function fmtVal(v, fmt) {
  return (v==null || !isFinite(v)) ? "—" : Number(v).toFixed(fmt);
}

function showTooltip(i, evt) {
  const d    = DATA[i];
  const selBand = document.getElementById("color-band").value;

  let html = `<div class="tt-title">Tract ${d.tract}</div>`;
  html += `<div class="tt-meta">Center (${fmtVal(d.ra_ctr,3)}, ${fmtVal(d.dec_ctr,3)}) &nbsp;|&nbsp; Area ${fmtVal(d.area,0)} arcmin²</div>`;

  html += `<table>
    <tr><th>Band</th><th>N vis</th><th>Airmass</th><th>m5 (pt)</th><th>m5 (ext)</th></tr>`;
  for (const b of BANDS) {
    const cls = (b===selBand) ? ' class="cur-band"' : '';
    html += `<tr${cls}>
      <td>${b}</td>
      <td>${(d.n[b] != null && d.n[b] > 0) ? d.n[b].toFixed(1) : "—"}</td>
      <td>${fmtVal(d.air[b], 3)}</td>
      <td>${fmtVal(d.ps[b],  2)}</td>
      <td>${fmtVal(d.ext[b], 2)}</td>
    </tr>`;
  }
  html += `</table>`;

  const tooltip = document.getElementById("tooltip");
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  const rect = document.getElementById("map-container").getBoundingClientRect();
  let tx = evt.clientX-rect.left+15, ty = evt.clientY-rect.top+15;
  if (tx+410 > WIDTH) tx = evt.clientX-rect.left-420;
  if (ty+260 > HEIGHT) ty = evt.clientY-rect.top-270;
  tooltip.style.left = tx+"px";
  tooltip.style.top  = ty+"px";
}

// ============================================================
// Filter system
// ============================================================
const filters = [];
let filterCounter  = 0;
let filtersEnabled = true;
const filtersBar   = document.getElementById("filters-bar");

function makeQtyOptions() {
  return Object.entries(QTY_META)
    .map(([k,m]) => `<option value="${k}">${m.label}</option>`).join("")
    + `<option value="ra_ctr">RA center</option>`
    + `<option value="dec_ctr">Dec center</option>`;
}


function makeBandOptions(sel) {
  return BANDS.map(b=>`<option value="${b}"${b===sel?" selected":""}>${b}</option>`).join("");
}

function addFilter() {
  const id = filterCounter++;
  const f  = { id, type:"qty", qty:"ps", band:"i", op:"gt", val:NaN, active:false,
                coordMin:NaN, coordMax:NaN };
  filters.push(f);

  const row = document.createElement("div");
  row.className = "filter-row";
  row.dataset.id = id;
  row.innerHTML = `
    <select class="f-qty">${makeQtyOptions()}</select>
    <span class="f-band-wrap">
      <label style="font-size:12px;color:#666;">Band:</label>
      <select class="f-band">${makeBandOptions("i")}</select>
    </span>
    <span class="f-thresh-wrap">
      <select class="f-op"><option value="gt">&gt;</option><option value="lt">&lt;</option></select>
      <input type="number" class="f-val" step="any" placeholder="value">
    </span>
    <span class="f-range-wrap" style="display:none;">
      between <input type="number" class="f-min" step="any" placeholder="min" style="width:65px;">
      and <input type="number" class="f-max" step="any" placeholder="max" style="width:65px;">
    </span>
    <span class="f-bool-wrap" style="display:none;">
      <select class="f-bool">
        <option value="1">in footprint</option>
        <option value="0">outside footprint</option>
      </select>
    </span>
    <button class="f-apply">Apply</button>
    <button class="f-remove">&#xD7;</button>`;
  filtersBar.appendChild(row);
  filtersBar.style.display = "flex";

  const qtyEl      = row.querySelector(".f-qty");
  const bandWrap   = row.querySelector(".f-band-wrap");
  const threshWrap = row.querySelector(".f-thresh-wrap");
  const rangeWrap  = row.querySelector(".f-range-wrap");
  const boolWrap   = row.querySelector(".f-bool-wrap");

  function syncUI() {
    const v       = qtyEl.value;
    const isCoord = v === "ra_ctr" || v === "dec_ctr";
    const isBool  = QTY_META[v] && QTY_META[v].bool;
    const isScalar = QTY_META[v] && QTY_META[v].scalar;
    f.type = isCoord ? "coord" : isBool ? "bool" : "qty";
    bandWrap.style.display   = (isCoord || isScalar) ? "none" : "";
    threshWrap.style.display = (isCoord || isBool)   ? "none" : "";
    rangeWrap.style.display  = isCoord  ? "" : "none";
    boolWrap.style.display   = isBool   ? "" : "none";
  }

  qtyEl.addEventListener("change", e => { f.qty=e.target.value; syncUI(); });
  row.querySelector(".f-band").addEventListener("change", e => { f.band=e.target.value; });
  row.querySelector(".f-op").addEventListener("change",   e => { f.op=e.target.value; });
  row.querySelector(".f-val").addEventListener("input",   e => { f.val=parseFloat(e.target.value); });
  row.querySelector(".f-val").addEventListener("keyup",   e => { if(e.key==="Enter") applyFilter(f,row); });
  row.querySelector(".f-min").addEventListener("input",   e => { f.coordMin=parseFloat(e.target.value); });
  row.querySelector(".f-max").addEventListener("input",   e => { f.coordMax=parseFloat(e.target.value); });
  row.querySelector(".f-apply").addEventListener("click",  () => applyFilter(f,row));
  row.querySelector(".f-remove").addEventListener("click", () => removeFilter(f,row));

  syncUI();
}

function applyFilter(f, row) {
  f.qty  = row.querySelector(".f-qty").value;
  if (f.type === "coord") {
    f.coordMin = parseFloat(row.querySelector(".f-min").value);
    f.coordMax = parseFloat(row.querySelector(".f-max").value);
    if (isNaN(f.coordMin) || isNaN(f.coordMax)) return;
  } else if (f.type === "bool") {
    f.boolVal = parseInt(row.querySelector(".f-bool").value) === 1;
  } else {
    if (!(QTY_META[f.qty] && QTY_META[f.qty].scalar))
      f.band = row.querySelector(".f-band").value;
    f.op   = row.querySelector(".f-op").value;
    f.val  = parseFloat(row.querySelector(".f-val").value);
    if (isNaN(f.val)) return;
  }
  f.active = true;
  row.classList.add("active");
  updateHighlights();
}

function removeFilter(f, row) {
  const idx = filters.indexOf(f);
  if (idx>=0) filters.splice(idx,1);
  row.remove();
  if (filters.length===0) filtersBar.style.display="none";
  updateHighlights();
}

function clearAllFilters() {
  filters.length = 0;
  filtersBar.innerHTML = "";
  filtersBar.style.display = "none";
  updateHighlights();
}

function toggleFilters() {
  filtersEnabled = !filtersEnabled;
  const btn = document.getElementById("toggle-filters-btn");
  btn.textContent = filtersEnabled ? "Filters: ON" : "Filters: OFF";
  btn.style.background = filtersEnabled ? "#388e3c" : "#999";
  filtersBar.style.opacity = filtersEnabled ? "1" : "0.4";
  updateHighlights();
}

function passesFilter(d, f) {
  if (f.type === "coord") {
    const v = d[f.qty];
    if (v==null || !isFinite(v)) return false;
    if (f.coordMin <= f.coordMax) return v>=f.coordMin && v<=f.coordMax;
    return v>=f.coordMin || v<=f.coordMax;
  }
  if (f.type === "bool") {
    return d[f.qty] === (f.boolVal ? 1 : 0);
  }
  // qty / scalar filter
  const v = getValue(d, f.qty, f.band);
  if (v==null || !isFinite(v)) return false;
  return f.op==="gt" ? v>f.val : v<f.val;
}

function filterDesc(f) {
  if (f.type === "coord") {
    const name = f.qty==="ra_ctr" ? "RA" : "Dec";
    return `${name} ∈ [${f.coordMin}, ${f.coordMax}]`;
  }
  if (f.type === "bool") {
    return f.boolVal ? "In DESI SGC" : "Outside DESI SGC";
  }
  const meta = QTY_META[f.qty];
  const prefix = meta.scalar ? "" : `${f.band}-band `;
  return `${prefix}${meta.label} ${f.op==="gt"?">":"<"} ${f.val}`;
}

function updateHighlights() {
  const active = filtersEnabled ? filters.filter(f=>f.active) : [];
  let count=0, area=0;

  for (let i=0; i<DATA.length; i++) {
    if (!tractEls[i]) continue;
    let match = active.length>0;
    for (const f of active) {
      if (!passesFilter(DATA[i], f)) { match=false; break; }
    }
    tractEls[i].classList.toggle("highlighted", match);
    if (match) { count++; area+=DATA[i].area||0; }
  }

  const infoEl = document.getElementById("sel-info");
  if (active.length===0) {
    infoEl.textContent = "";
  } else {
    const desc = active.map(filterDesc).join(" AND ");
    infoEl.textContent = `Selected: ${count} tracts, ${(area/3600).toFixed(1)} deg² (${desc})`;
  }
}

// ============================================================
// Wire up controls
// ============================================================
document.getElementById("color-qty").addEventListener("change", updateColors);
document.getElementById("color-band").addEventListener("change", updateColors);
document.getElementById("toggle-gal-btn").addEventListener("click", toggleGalactic);
document.getElementById("toggle-desi-btn").addEventListener("click", toggleDESI);
document.getElementById("add-filter-btn").addEventListener("click", addFilter);
document.getElementById("toggle-filters-btn").addEventListener("click", toggleFilters);
document.getElementById("clear-all-btn").addEventListener("click", clearAllFilters);

renderMap();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
