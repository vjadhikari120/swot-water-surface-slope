"""
SWOT PIXC (.nc)  ->  main-channel water-surface slope (WSS) over 1 km up + 1 km down  +  an audit of what SWOT can and cannot do
=================================================================================================================================
Reads the PIXC .nc files (or .zip of .nc) DIRECTLY - no GPKG/shapefile of points needed - and for every overpass:

  1. keeps the pixels in a strip around the MAIN-CHANNEL centerline: UP_M upstream and DOWN_M downstream of the transect
     (default 1000 + 1000 m) and within +-BUFFER_M sideways (default 150 m)
  2. removes the part you do not want: a tributary / confluence mixing zone (EXCLUDE_POLYGON_SHP, EXCLUDE_S_RANGES_M)
  3. filters pixels step by step to USABLE water pixels with a RELIABLE height, and COUNTS every step (the funnel):
        water class 3-6 -> bright_land_flag=0 -> |layover_impact|<=0.2 -> water_frac>=0.5 -> phase_noise_std<=0.2
        -> dark_frac<=0.8 -> (optional quality flags) -> valid corrections
     true WSE = height - geoid - solid_earth_tide - load_tide_fes - pole_tide      (thresholds: Zhao et al., HYDROL86169)
  4. curvilinear coordinates: s = distance ALONG the river polyline (follows the bends), n = signed distance ACROSS the river.
     Regression  WSE = a + b*s + c*n  on all points;  WSS = -b  (+ = water falls downstream).
     The satellite's cross-track distance is used as a SENSITIVITY term (SWOT has cross-track height errors that can alias into
     the slope); the date is flagged if adding it changes the slope.
     The same points are re-fitted for several other windows (500+500, 250+250, 0+1000, 1000+0) = sensitivity of the slope to the window.
  5. AUDIT of SWOT (the part for thesis/documentation): per overpass and per season
        * did the swath cover the site?  * how many water pixels exist?  * how many survive each filter?
        * did a slope come out, and is it reliable?   * how noisy is the WSE (residual scatter, CI)?
        * (optional) does SWOT WSE follow the gauge stage?   * (optional) does it depend on the river width (PlanetScope)?

Outputs (OUT_DIR):  wss_by_date.csv (primary 1+1 km) | wss_window_sensitivity.csv | pixc_funnel_by_date.csv | wss_diagnostics.csv
                    audit/ (season tables, figures, SWOT_findings_autosummary.md) | plots/ (one QC figure per date)

Needs: numpy pandas geopandas shapely>=2 scipy xarray netCDF4 pyproj matplotlib
Run:   python pixc_main_channel_slope.py
"""

import glob
import os
import re
import warnings
import zipfile

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from pyproj import Transformer
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from shapely.ops import linemerge

# 0. SETTINGS  (edit this block only)
DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

CONFIG = dict(
    # inputs
    NC_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "zips"),
    TRANSECT_SHP=os.path.join(DATA_DIR, "psscenes_and_swot", "ADCP_shp", "verticals_transect.shp"),
    CENTERLINE_SHP=os.path.join(
        DATA_DIR, "psscenes_and_swot", "aoi", "Centreline_2km_utm.shp"
    ),  # MAIN channel, must run >= 1 km each side of the transect
    OUT_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "wss_main_channel"),
    UTM_CRS="EPSG:32645",
    REVERSE_CENTERLINE=False,  # True if the centerline is drawn UPSTREAM (s must increase downstream)
    # window / main channel
    UP_M=1000.0,
    DOWN_M=1000.0,  # PRIMARY window: 1 km up + 1 km down (2 km)
    SENSITIVITY_WINDOWS=[
        (500.0, 500.0),
        (250.0, 250.0),
        (0.0, 1000.0),
        (1000.0, 0.0),
    ],  # (up, down) re-fits from the same points
    BUFFER_M=150.0,  # keep only points within +-BUFFER_M of the centerline (main channel). 300 = old value
    RESAMPLE_M=5.0,
    SMOOTH_M=50.0,  # centerline resampling / smoothing
    # tributary / confluence (the dark-blue river that joins just above the transect)
    EXCLUDE_POLYGON_SHP=None,  # polygon(s) drawn over the tributary (and its mixing zone); points inside are DROPPED. None = off
    EXCLUDE_S_RANGES_M=[],  # e.g. [(-450.0, -100.0)]: drop this stretch of the main channel (s, m; negative = upstream)
    KEEP_POLYGON_SHP=None,  # alternative: polygon of the MAIN channel; ONLY points inside are kept. None = off
    # quality filter (true-WSE points)
    KEEP_CLASSES=[
        3,
        4,
        5,
        6,
    ],  # 3 water near land, 4 open water, 5 dark water, 6 low-coherence water near land
    REQUIRE_BRIGHT_LAND_ZERO=True,
    LAYOVER_MAX=0.5,  # protocol: layover_impact < 0.5
    LAYOVER_ABS=False,  # True = use abs(layover_impact) < LAYOVER_MAX (stricter)
    # --- extra per-pixel filters, NOT in the protocol: None = off. (Zhao et al. values: 0.5 / 0.2 / 0.8)
    WATER_FRAC_MIN=None,
    PHASE_NOISE_MAX=None,
    DARK_FRAC_MAX=None,
    H_UNC_MAX=None,  # per-pixel height uncertainty = phase_noise_std * dheight_dphase (m); None = only report it
    # --- protocol step 7: adaptive WSE window around the histogram peak of the water
    WSE_WINDOW_ON=True,
    WSE_WINDOW_HALF_M=6.0,
    WSE_PEAK_BIN_M=0.25,
    # --- protocol step 10: bimodality / artifact-mode cut (on residuals from the along-river plane, so the slope cannot fake a second mode)
    ARTIFACT_MODE_CUT=True,
    ARTIFACT_KEEP="lower",
    STRICT_FLAGS=[],  # e.g. ["classification_qual", "geolocation_qual"]: keep only pixels where these == 0
    WSE_DATUM_OFFSET_M=0.0,
    ADD_GEOID_FOR_PROFILE_DATUM=True,  # wse_profile_datum_m = WSE + mean geoid (the master profile is on that datum, see PIXC check)
    # optional cleaning (OFF = slope comes straight from the qualified WSE points)
    APPLY_OUTLIER_CLIP=False,
    APPLY_BIMODAL_FILTER=False,
    CORE_M=100.0,
    WSE_GATE_M=3.0,
    CLIP_K=3.0,
    CLIP_ITERS=6,
    HIST_BIN_M=0.20,
    MODE_MIN_SEP_M=0.8,
    MODE_MIN_FRAC=0.10,
    MODE_MIN_PROM=0.10,
    BIMODAL_KEEP="dominant",
    NEAR_M=150.0,
    # regression
    BIN_M=50.0,
    MIN_PTS_PER_BIN=8,
    MIN_BINS=8,
    N_BOOT=300,
    MIN_POINTS_WINDOW=None,  # None = scales with window length and buffer (see window_cfg)
    MIN_S_SPAN_M=None,
    REL_MIN_POINTS=None,
    REL_MIN_SPAN_M=None,
    REL_MAX_CI_HALF=2.5e-4,
    REL_MAX_XTRACK_SHIFT=2.5e-4,
    REL_MAX_ABS_WSS=4e-3,
    DEDUPE_MINUTES=2,
    # audit (all optional)
    STAGE_CSV=None,  # gauge stage, daily (any vertical datum): columns date + stage. e.g. the manual-gauge daily mean
    STAGE_DATE_COL=None,
    STAGE_COL=None,
    STAGE_MATCH_DAYS=1,
    PLANET_WIDTH_CSV=None,  # date_width.csv from App 1 (date, width_m) -> SWOT performance vs river width
    PLANET_MATCH_DAYS=3,
    SEASONS={
        "monsoon (Jun-Sep)": [6, 7, 8, 9],
        "post-monsoon (Oct-Nov)": [10, 11],
        "dry (Dec-May)": [12, 1, 2, 3, 4, 5],
    },
    MIN_WATER_PIXELS_DETECT=15,  # fewer water pixels than this in the strip = SWOT 'does not see' the river that day
    SAVE_PLOTS=True,  # one QC figure per date (primary window)
    SAVE_POINTS=False,
)

FILL_ABS = 1e5
warnings.filterwarnings("ignore", category=FutureWarning)
CORRECTIONS = ["geoid", "solid_earth_tide", "load_tide_fes", "pole_tide"]
FUNNEL_STEPS = [
    "water_class",
    "bright_land",
    "layover",
    "valid_wse",
    "wse_window",
    "artifact_mode",
    "water_frac",
    "phase_noise",
    "dark_frac",
    "h_unc",
    "quality_flags",
]
FUNNEL_LABELS = {
    "water_class": "classification 3-6 (water)",
    "bright_land": "bright_land_flag = 0",
    "layover": "layover_impact < LAYOVER_MAX",
    "valid_wse": "valid height + 4 corrections (wse_true)",
    "wse_window": "adaptive WSE window (peak +- half-width)",
    "artifact_mode": "artifact (upper) mode cut",
    "water_frac": "water_frac (optional)",
    "phase_noise": "phase_noise_std (optional)",
    "dark_frac": "dark_frac (optional)",
    "h_unc": "height uncertainty (optional)",
    "quality_flags": "quality flags (optional)",
}


# 1-4. HELPERS (reading, centerline, WSE, filters, regression)
def read_pixc_in_aoi(nc_path, aoi_ll):
    ds = xr.open_dataset(nc_path, group="pixel_cloud")
    try:
        lat, lon = ds["latitude"].values, ds["longitude"].values
        pdim = ds["latitude"].dims[0]
        minx, miny, maxx, maxy = aoi_ll.bounds
        cand = np.where((lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy))[0]
        if cand.size == 0:
            return None
        idx = cand[shapely.contains_xy(aoi_ll, lon[cand], lat[cand])]
        if idx.size == 0:
            return None
        data, line_vars = {}, {}
        for name, var in ds.variables.items():
            dims = var.dims
            if dims == (pdim,):
                data[name] = var.isel({pdim: idx}).values
            elif len(dims) == 2 and dims[0] == pdim:
                v = var.isel({pdim: idx}).values
                for b in range(v.shape[1]):
                    data[f"{name}_{b + 1}"] = v[:, b]
            elif len(dims) == 1 and dims[0] != pdim:
                line_vars[name] = var.values
        if "azimuth_index" in data:
            az = np.asarray(data["azimuth_index"]).astype(int)
            for name, vals in line_vars.items():
                data[name] = vals[np.clip(az, 0, len(vals) - 1)]
        df = pd.DataFrame(data)
        for c in df.columns:
            if df[c].dtype.kind in ("S", "O"):
                df[c] = df[c].astype(str)
        return df
    finally:
        ds.close()


def unzip_all(nc_dir, out_dir):
    zdir = os.path.join(out_dir, "_unzipped")
    for z in glob.glob(os.path.join(nc_dir, "**", "*.zip"), recursive=True):
        target = os.path.join(zdir, os.path.splitext(os.path.basename(z))[0])
        if not os.path.isdir(target):
            os.makedirs(target, exist_ok=True)
            try:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(target)
            except zipfile.BadZipFile:
                print(f"  bad zip skipped: {z}")
    files = glob.glob(os.path.join(nc_dir, "**", "*.nc"), recursive=True)
    files += glob.glob(os.path.join(zdir, "**", "*.nc"), recursive=True)
    return sorted(set(files))


class Centerline:
    def __init__(self, xy):
        self.xy = xy
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        self.tree = cKDTree(xy)

    def project(self, pts):
        _, i = self.tree.query(pts)
        best_d = np.full(len(pts), np.inf)
        best_s = np.zeros(len(pts))
        best_n = np.zeros(len(pts))
        for j0 in (-1, 0):
            a = np.clip(i + j0, 0, len(self.xy) - 2)
            A, B = self.xy[a], self.xy[a + 1]
            AB = B - A
            L2 = (AB**2).sum(1)
            t = np.clip(((pts - A) * AB).sum(1) / L2, 0, 1)
            P = A + t[:, None] * AB
            dist = np.hypot(*(pts - P).T)
            cross = AB[:, 0] * (pts[:, 1] - A[:, 1]) - AB[:, 1] * (pts[:, 0] - A[:, 0])
            better = dist < best_d
            best_d = np.where(better, dist, best_d)
            best_s = np.where(better, self.s[a] + t * np.sqrt(L2), best_s)
            best_n = np.where(better, np.sign(cross) * dist, best_n)
        return best_s, best_n


def read_vector(path, crs):
    g = gpd.read_file(path)
    if g.crs is None:
        raise SystemExit(f"No CRS defined: {path}")
    g = g.to_crs(crs)
    g["geometry"] = shapely.force_2d(g.geometry.values)
    return g


def build_centerline(cfg):
    g = read_vector(cfg["CENTERLINE_SHP"], cfg["UTM_CRS"])
    geom = shapely.union_all(g.geometry.values)
    if geom.geom_type == "MultiLineString":
        geom = linemerge(geom)
    if geom.geom_type == "MultiLineString":
        geom = max(geom.geoms, key=lambda x: x.length)
        print("  WARNING: centerline has gaps; using its longest piece only.")
    if geom.geom_type != "LineString":
        raise SystemExit("Centerline must be a polyline.")
    if cfg["REVERSE_CENTERLINE"]:
        geom = shapely.reverse(geom)
    step = cfg["RESAMPLE_M"]
    d = np.arange(0, geom.length + step, step)
    xy = np.array([geom.interpolate(min(x, geom.length)).coords[0][:2] for x in d])
    k = max(1, int(cfg["SMOOTH_M"] / step))
    if k > 1:
        pad = np.pad(xy, ((k // 2, k // 2), (0, 0)), mode="edge")
        sm = np.column_stack(
            [np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(2)]
        )[: len(xy)]
        sm[0], sm[-1] = xy[0], xy[-1]
        xy = sm
    return geom, Centerline(xy)


def transect_s0(cfg, geom, cl):
    g = read_vector(cfg["TRANSECT_SHP"], cfg["UTM_CRS"])
    t = shapely.union_all(g.geometry.values)
    if t.geom_type in ("LineString", "MultiLineString"):
        inter = t.intersection(geom)
        p = inter.centroid if not inter.is_empty else shapely.ops.nearest_points(t, geom)[1]
    else:  # points (e.g. ADCP verticals): use their centre
        p = t.centroid
    s0, n0 = cl.project(np.array([[p.x, p.y]]))
    print(
        f"Transect at centerline chainage {s0[0]:.1f} m (offset {n0[0]:.1f} m from the centerline)"
    )
    return float(s0[0])


def col(df, name):
    return df[name].to_numpy() if name in df.columns else None


def true_wse(df, cfg):
    wse = col(df, "height").astype(float)
    ok = np.isfinite(wse) & (np.abs(wse) < FILL_ABS)
    used = []
    for name in CORRECTIONS:
        v = col(df, name)
        if v is None:
            continue
        v = v.astype(float)
        good = np.isfinite(v) & (np.abs(v) < FILL_ABS)
        ok &= good
        wse = wse - np.where(good, v, 0.0)
        used.append(name)
    return wse + cfg["WSE_DATUM_OFFSET_M"], ok, used


def design(s, n):
    return np.column_stack([np.ones_like(s), s, n])


def robust_clip(s, n, w, cfg):
    core = np.abs(s) <= cfg["CORE_M"]
    ref = np.median(w[core]) if core.sum() >= 30 else np.median(w)
    gate = np.abs(w - ref) <= cfg["WSE_GATE_M"]
    keep = gate.copy()
    for _ in range(cfg["CLIP_ITERS"]):
        if keep.sum() < 30:
            break
        beta, *_ = np.linalg.lstsq(design(s[keep], n[keep]), w[keep], rcond=None)
        res = w - design(s, n) @ beta
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new = gate & (np.abs(res - np.median(res[keep])) <= cfg["CLIP_K"] * max(mad, 0.05))
        if (new == keep).all():
            break
        keep = new
    return keep


def mode_filter(res, cfg):
    """Detect a bimodal histogram of residuals; keep the chosen mode (valley to valley)."""
    info = dict(bimodal=False, n_modes=1, mode_sep_m=np.nan, mode_ambiguous=False)
    if len(res) < 100:
        return np.ones(len(res), bool), info
    bw = cfg["HIST_BIN_M"]
    edges = np.arange(np.floor(res.min() / bw) * bw, np.ceil(res.max() / bw) * bw + 2 * bw, bw)
    h, _ = np.histogram(res, edges)
    hs = np.convolve(h, np.array([1, 2, 3, 2, 1]) / 9.0, mode="same")
    pk, _ = find_peaks(
        np.pad(hs, 1),
        prominence=cfg["MODE_MIN_PROM"] * hs.max(),
        distance=max(1, int(cfg["MODE_MIN_SEP_M"] / bw)),
    )
    pk = pk - 1
    pk = pk[(pk >= 0) & (pk < len(hs))]
    if len(pk) < 2:
        return np.ones(len(res), bool), info
    centers = 0.5 * (edges[:-1] + edges[1:])
    valleys = [p0 + int(np.argmin(hs[p0 : p1 + 1])) for p0, p1 in zip(pk[:-1], pk[1:])]
    bounds = [-np.inf] + [centers[v] for v in valleys] + [np.inf]
    seg = np.digitize(res, bounds[1:-1])
    mass = np.array([(seg == k).sum() for k in range(len(pk))], float)
    sig = np.where(mass >= cfg["MODE_MIN_FRAC"] * len(res))[0]
    if len(sig) < 2:
        return np.ones(len(res), bool), info
    pk_c = centers[pk]
    rule = cfg["BIMODAL_KEEP"]
    if rule == "lower":
        chosen = sig[np.argmin(pk_c[sig])]
    elif rule == "upper":
        chosen = sig[np.argmax(pk_c[sig])]
    else:
        chosen = sig[np.argmax(mass[sig])]
    order = np.sort(mass[sig])[::-1]
    info.update(
        bimodal=True,
        n_modes=len(sig),
        mode_sep_m=float(np.ptp(pk_c[sig])),
        mode_ambiguous=bool(order[1] >= 0.7 * order[0]),
    )
    return seg == chosen, info


def ts_slope(x, y):
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    ok = dx != 0
    return np.median((y[j] - y[i])[ok] / dx[ok])


def bin_profile(s, w, cfg):
    edges = np.arange(-cfg["UP_M"], cfg["DOWN_M"] + cfg["BIN_M"], cfg["BIN_M"])
    idx = np.digitize(s, edges) - 1
    rows = [
        (np.median(s[idx == b]), np.median(w[idx == b]), (idx == b).sum())
        for b in range(len(edges) - 1)
        if (idx == b).sum() >= cfg["MIN_PTS_PER_BIN"]
    ]
    return np.array(rows) if rows else np.empty((0, 3))


def block_boot_plane(s, n, w, cfg, rng):
    """95% CI of the point-level slope: resample 50 m blocks along s (pixels in a block are correlated)."""
    edges = np.arange(-cfg["UP_M"], cfg["DOWN_M"] + cfg["BIN_M"], cfg["BIN_M"])
    idx = np.digitize(s, edges) - 1
    blocks = [np.where(idx == b)[0] for b in range(len(edges) - 1)]
    blocks = [b for b in blocks if len(b) >= 5]
    if len(blocks) < 4:
        return np.nan, np.nan
    X = design(s, n)
    out = np.full(cfg["N_BOOT"], np.nan)
    for k in range(cfg["N_BOOT"]):
        pick = rng.integers(0, len(blocks), len(blocks))
        ii = np.concatenate([blocks[j] for j in pick])
        try:
            out[k] = np.linalg.lstsq(X[ii], w[ii], rcond=None)[0][1]
        except np.linalg.LinAlgError:
            pass
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return -hi, -lo


def fit_all(s, n, w, cfg, rng, ct=None):
    """
    Main result  wss_raw = -b  from  WSE = a + b*s + c*n  on ALL points (s along the curved centerline,
    n sideways offset, so bends are followed and the cross-channel tilt is separated from the slope).
    Signed and unfiltered: positive = WSE falls downstream, negative = WSE rises downstream.
    """
    r = {"n_bins": 0}
    bins = bin_profile(s, w, cfg)
    r["n_bins"] = len(bins)
    r["s_span_m"] = float(s.max() - s.min())
    if len(s) < cfg["MIN_POINTS_WINDOW"] or r["s_span_m"] < cfg["MIN_S_SPAN_M"]:
        return r, bins
    beta, *_ = np.linalg.lstsq(design(s, n), w, rcond=None)
    r.update(wss_raw=-beta[1], cross_channel_slope=beta[2], wse_at_transect=float(beta[0]))
    r["wss_raw_ci_lo"], r["wss_raw_ci_hi"] = block_boot_plane(s, n, w, cfg, rng)
    r["wss_s_only"] = -np.polyfit(s, w, 1)[0]
    bq, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(s), s, s**2, n]), w, rcond=None)
    r.update(wss_quadratic_at_transect=-bq[1], wss_curvature_per_km=-2 * bq[2] * 1000.0)
    if ct is not None and np.isfinite(ct).all() and np.std(ct) > 1.0:
        b4, *_ = np.linalg.lstsq(np.column_stack([design(s, n), ct - ct.mean()]), w, rcond=None)
        r.update(wss_raw_with_crosstrack=-b4[1], corr_s_crosstrack=float(np.corrcoef(s, ct)[0, 1]))
    if len(bins) >= cfg["MIN_BINS"]:
        bs, bw = bins[:, 0], bins[:, 1]
        r["wss_theilsen_bins"] = -ts_slope(bs, bw)
        for tag, m in (("upstream_half", bs < 0), ("downstream_half", bs > 0)):
            if m.sum() >= 4:
                r[f"wss_{tag}"] = -ts_slope(bs[m], bw[m])
        su, sd = r.get("wss_upstream_half"), r.get("wss_downstream_half")
        r["flag_nonuniform"] = bool(
            su is not None and sd is not None and abs(su - sd) > 0.5 * abs(r["wss_raw"])
        )
    r["wss_negative"] = bool(r["wss_raw"] < 0)
    near = np.abs(s) <= cfg["NEAR_M"]
    r["wse_median_near_transect"] = float(np.median(w[near])) if near.sum() >= 30 else np.nan
    return r, bins


def add_reliability(diag, cfg):
    """Label each date. wss_raw itself is never altered.
    reliable = enough points, enough river length, narrow bootstrap CI, small cross-track sensitivity,
    plausible magnitude, and not a duplicate of the same pass. wss_weight = 1/(CI half-width/1.96)^2.
    """
    d = diag.copy()
    for c in (
        "wss_raw",
        "wss_raw_ci_lo",
        "wss_raw_ci_hi",
        "wss_raw_with_crosstrack",
        "n_used",
        "s_span_m",
    ):
        if c not in d.columns:
            d[c] = np.nan
    half = (d["wss_raw_ci_hi"] - d["wss_raw_ci_lo"]) / 2
    shift = (d["wss_raw"] - d["wss_raw_with_crosstrack"]).abs()
    # same pass seen twice (overlapping granules / tiles): keep the file with the most used points
    d["duplicate_pass"] = False
    ok = d["wss_raw"].notna() & d["time_utc"].notna()
    if ok.any():
        grp = (
            d.loc[ok, "time_utc"].diff().dt.total_seconds().abs().gt(cfg["DEDUPE_MINUTES"] * 60)
        ).cumsum()
        for _, g in d.loc[ok].groupby(grp):
            if len(g) > 1:
                d.loc[g.index.difference([g["n_used"].idxmax()]), "duplicate_pass"] = True
    reasons = []
    for i in d.index:
        r = []
        if not np.isfinite(d.at[i, "wss_raw"]):
            r.append("no_slope")
        else:
            if d.at[i, "n_used"] < cfg["REL_MIN_POINTS"]:
                r.append("few_points")
            if d.at[i, "s_span_m"] < cfg["REL_MIN_SPAN_M"]:
                r.append("short_span")
            if not (half[i] <= cfg["REL_MAX_CI_HALF"]):
                r.append("wide_ci")
            if np.isfinite(shift[i]) and shift[i] > cfg["REL_MAX_XTRACK_SHIFT"]:
                r.append("crosstrack_sensitive")
            if abs(d.at[i, "wss_raw"]) > cfg["REL_MAX_ABS_WSS"]:
                r.append("implausible_magnitude")
            if d.at[i, "duplicate_pass"]:
                r.append("duplicate_pass")
        reasons.append(";".join(r))
    d["reliability_reasons"] = reasons
    d["reliable"] = [x == "" for x in reasons]
    d["wss_weight"] = np.where(half > 0, 1.0 / (half / 1.96) ** 2, np.nan)
    return d


def stamp_from_name(name):
    m = re.search(r"(\d{8})T(\d{6})", name)
    return pd.to_datetime(m.group(1) + m.group(2), format="%Y%m%d%H%M%S") if m else pd.NaT


def window_cfg(cfg, up, down):
    """copy of cfg for one window; window-dependent thresholds scale with the window length and the buffer width."""
    c = dict(cfg)
    c["UP_M"], c["DOWN_M"] = float(up), float(down)
    tot, fb = up + down, cfg["BUFFER_M"] / 300.0
    auto = {
        "MIN_S_SPAN_M": 0.3 * tot,
        "REL_MIN_SPAN_M": 0.7 * tot,
        "MIN_POINTS_WINDOW": 0.04 * tot * fb,
        "REL_MIN_POINTS": 0.10 * tot * fb,
    }
    for k, v in auto.items():
        if cfg.get(k) is None:
            c[k] = float(v)
    return c


# 5. ZONES, FILE PREPARATION (funnel), WINDOW FIT
def load_geom(path, crs):
    if not path:
        return None
    return shapely.union_all(read_vector(path, crs).geometry.values)


def zone_drop_mask(x, y, s, cfg, excl, keep_poly):
    drop = np.zeros(len(x), bool)
    if excl is not None:
        drop |= shapely.contains_xy(excl, x, y)
    for a, b in cfg["EXCLUDE_S_RANGES_M"]:
        drop |= (s >= min(a, b)) & (s <= max(a, b))
    if keep_poly is not None:
        drop |= ~shapely.contains_xy(keep_poly, x, y)
    return drop


def prepare_file(f, cfg, ctx):
    """Read one PIXC file, project to (s, n), apply the zone exclusion and the step-by-step quality funnel.
    Returns (row, pack). Every number of the funnel is stored in row."""
    name = os.path.splitext(os.path.basename(f))[0]
    row = dict(file=os.path.basename(f), time_utc=stamp_from_name(name))
    df = read_pixc_in_aoi(f, ctx["aoi_ll"])
    if df is None:
        row["status"] = "no_pixels_in_aoi"  # the swath did not cover the site
        return row, None
    row["n_aoi_all"] = len(df)
    if "classification" not in df.columns or "height" not in df.columns:
        row["status"] = "missing_height_or_classification"
        return row, None
    x, y = ctx["to_utm"].transform(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    s, n = ctx["cl"].project(np.column_stack([x, y]))
    s = s - ctx["s0"]
    m = (s >= -ctx["max_up"]) & (s <= ctx["max_down"]) & (np.abs(n) <= cfg["BUFFER_M"])
    x, y, s, n, df = x[m], y[m], s[m], n[m], df[m].reset_index(drop=True)
    row["n_strip_all"] = len(df)
    if len(df) == 0:
        row["status"] = "no_pixels_in_strip"
        return row, None
    cls = col(df, "classification")
    for k in range(8):
        row[f"cls{k}"] = int((cls == k).sum())
    row["n_water_class_strip"] = int(np.isin(cls, cfg["KEEP_CLASSES"]).sum())
    drop = zone_drop_mask(x, y, s, cfg, ctx["excl"], ctx["keep_poly"])
    row["n_excluded_zone"] = int(
        (drop & np.isin(cls, cfg["KEEP_CLASSES"])).sum()
    )  # water pixels lost to the tributary/zone exclusion
    x, y, s, n, df = x[~drop], y[~drop], s[~drop], n[~drop], df[~drop].reset_index(drop=True)
    xs_all, ys_all = x.copy(), y.copy()
    # ---------------- funnel (SWOT PixC WSE protocol), each step on what is left of the previous one
    keep = np.isin(col(df, "classification"), cfg["KEEP_CLASSES"])
    row["f_water_class"] = int(keep.sum())
    miss = []
    bl = col(df, "bright_land_flag")
    if cfg["REQUIRE_BRIGHT_LAND_ZERO"] and bl is not None:
        keep &= bl == 0
    row["f_bright_land"] = int(keep.sum())
    lo = col(df, "layover_impact")
    if lo is not None:
        lov = lo.astype(float)
        if cfg["LAYOVER_ABS"]:
            lov = np.abs(lov)
        keep &= np.isfinite(lov) & (lov < cfg["LAYOVER_MAX"])
    else:
        miss.append("layover_impact")
    row["f_layover"] = int(keep.sum())
    wse, okc, used = true_wse(df, cfg)
    keep &= okc
    row["f_valid_wse"] = int(keep.sum())
    row["corrections_used"] = ",".join(used)
    # step 7: adaptive WSE window around the histogram peak of the water
    row["wse_peak_m"] = np.nan
    if cfg["WSE_WINDOW_ON"] and keep.sum() >= 20:
        w0 = wse[keep]
        bw = cfg["WSE_PEAK_BIN_M"]
        edges = np.arange(np.floor(w0.min() / bw) * bw, np.ceil(w0.max() / bw) * bw + 2 * bw, bw)
        h, _ = np.histogram(w0, edges)
        hs = np.convolve(h, np.array([1, 2, 3, 2, 1]) / 9.0, mode="same")
        peak = 0.5 * (edges[:-1] + edges[1:])[int(np.argmax(hs))]
        row["wse_peak_m"] = float(peak)
        keep &= (wse >= peak - cfg["WSE_WINDOW_HALF_M"]) & (wse <= peak + cfg["WSE_WINDOW_HALF_M"])
    row["f_wse_window"] = int(keep.sum())
    # step 10: artifact-mode cut (cliff/bend pixels sit several metres above the water)
    row["artifact_bimodal"] = False
    if cfg["ARTIFACT_MODE_CUT"] and keep.sum() >= 100:
        idx = np.where(keep)[0]
        ss, nn, ww = s[idx], n[idx], wse[idx]
        inwin = (ss >= -ctx["max_up"]) & (ss <= ctx["max_down"])
        if inwin.sum() >= 100:
            b0, *_ = np.linalg.lstsq(design(ss[inwin], nn[inwin]), ww[inwin], rcond=None)
            rr = ww - design(ss, nn) @ b0
            sel, info = mode_filter(rr[inwin], dict(cfg, BIMODAL_KEEP=cfg["ARTIFACT_KEEP"]))
            if info["bimodal"]:
                drop_idx = idx[inwin][~sel]
                keep[drop_idx] = False
                row["artifact_bimodal"] = True
                row["artifact_mode_sep_m"] = info["mode_sep_m"]
    row["f_artifact_mode"] = int(keep.sum())
    # optional extras (off unless a threshold is set)
    for step, fname, key, op in (
        ("water_frac", "water_frac", "WATER_FRAC_MIN", "ge"),
        ("phase_noise", "phase_noise_std", "PHASE_NOISE_MAX", "le"),
        ("dark_frac", "dark_frac", "DARK_FRAC_MAX", "le"),
    ):
        v, thr = col(df, fname), cfg.get(key)
        if v is not None and thr is not None:
            v = v.astype(float)
            keep &= np.isfinite(v) & ((v >= thr) if op == "ge" else (v <= thr))
        elif v is None and thr is not None:
            miss.append(fname)
        row["f_" + step] = int(keep.sum())
    pn, dd = col(df, "phase_noise_std"), col(df, "dheight_dphase")
    if pn is not None and dd is not None:
        hu = np.abs(pn.astype(float) * dd.astype(float))
        if cfg["H_UNC_MAX"] is not None:
            keep &= np.isfinite(hu) & (hu <= cfg["H_UNC_MAX"])
        if keep.sum():
            row["h_unc_median_m"] = float(np.nanmedian(hu[keep]))
    row["f_h_unc"] = int(keep.sum())
    for flag in cfg["STRICT_FLAGS"]:
        v = col(df, flag)
        if v is not None:
            keep &= v == 0
    row["f_quality_flags"] = int(keep.sum())
    if miss:
        row["fields_missing"] = ";".join(sorted(set(miss)))
    gv = col(df, "geoid")
    if gv is not None and keep.sum():
        g = gv.astype(float)[keep]
        g = g[np.abs(g) < FILL_ABS]
        if g.size:
            row["geoid_mean_m"] = float(g.mean())
    if keep.sum() < 20:
        row["status"] = "too_few_water_pixels"
        return row, None
    ct = col(df, "cross_track")
    ct = ct.astype(float)[keep] if ct is not None else None
    pack = dict(
        x=x[keep],
        y=y[keep],
        s=s[keep],
        n=n[keep],
        wse=wse[keep],
        df=df[keep].reset_index(drop=True),
        ct=ct,
        strip_xy=(xs_all, ys_all),
    )
    return row, pack


def process_window(cw, base, pack, rng, out, name, ctx, tag, primary):
    """slope for ONE window from the already filtered points."""
    row = dict(base, window_up_m=cw["UP_M"], window_down_m=cw["DOWN_M"])
    s, n, wse, x, y = pack["s"], pack["n"], pack["wse"], pack["x"], pack["y"]
    df, ct = pack["df"], pack["ct"]
    try:
        m = (s >= -cw["UP_M"]) & (s <= cw["DOWN_M"])
        x, y, s, n, wse, df = x[m], y[m], s[m], n[m], wse[m], df[m].reset_index(drop=True)
        ct = ct[m] if ct is not None else None
        row["n_window"] = len(s)
        if len(s) < cw["MIN_POINTS_WINDOW"]:
            row["status"] = "too_few_in_window"
            return row
        k1 = robust_clip(s, n, wse, cw) if cw["APPLY_OUTLIER_CLIP"] else np.ones(len(s), bool)
        row["n_outliers_removed"] = int((~k1).sum())
        beta, *_ = np.linalg.lstsq(design(s[k1], n[k1]), wse[k1], rcond=None)
        res = wse[k1] - design(s[k1], n[k1]) @ beta
        sel, info = mode_filter(res, cw)
        row.update(
            flag_bimodal=info["bimodal"],
            mode_sep_m=info["mode_sep_m"],
            mode_ambiguous=info["mode_ambiguous"],
        )
        k2 = k1.copy()
        if cw["APPLY_BIMODAL_FILTER"] and info["bimodal"]:
            idx1 = np.where(k1)[0]
            k2 = np.zeros(len(s), bool)
            k2[idx1[sel]] = True
            if cw["APPLY_OUTLIER_CLIP"]:
                sub = np.where(k2)[0]
                k3 = robust_clip(s[sub], n[sub], wse[sub], cw)
                k2 = np.zeros(len(s), bool)
                k2[sub[k3]] = True
        x, y, s, n, wse, df = x[k2], y[k2], s[k2], n[k2], wse[k2], df[k2].reset_index(drop=True)
        ct = ct[k2] if ct is not None else None
        row["n_used"] = len(s)
        res_fit, bins = fit_all(s, n, wse, cw, rng, ct)
        row.update(res_fit)
        row["status"] = "ok" if "wss_raw" in res_fit else "too_few_points_or_short_span"
        if "wss_raw" in res_fit:
            bf, *_ = np.linalg.lstsq(design(s, n), wse, rcond=None)
            r = wse - design(s, n) @ bf
            row["resid_std_m"] = float(np.std(r))
            row["resid_mad_m"] = float(1.4826 * np.median(np.abs(r - np.median(r))))
            row["n_per_100m"] = float(len(s) / ((cw["UP_M"] + cw["DOWN_M"]) / 100.0))
            nn = n[np.abs(s) <= 100]
            row["n_extent_near_transect_m"] = (
                float(np.ptp(np.percentile(nn, [2, 98]))) if len(nn) >= 10 else np.nan
            )
        if cw["SAVE_POINTS"] and primary and len(s):
            gpd.GeoDataFrame(
                df.assign(wse_true=wse, s_m=s, n_m=n),
                geometry=gpd.points_from_xy(x, y),
                crs=cw["UTM_CRS"],
            ).to_file(os.path.join(out, "points", name + "_filtered.gpkg"), driver="GPKG")
        if cw["SAVE_PLOTS"] and primary and "wss_raw" in res_fit:
            plot_date(
                os.path.join(out, "plots", name + ".png"),
                s,
                n,
                wse,
                x,
                y,
                bins,
                res_fit,
                ctx,
                cw,
                name,
                pack["strip_xy"],
            )
    except Exception as e:
        row["status"] = f"error: {e}"
    return row


def plot_date(path, s, n, w, x, y, bins, r, ctx, cfg, title, strip_xy):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.8))
    ax[0].scatter(*strip_xy, s=2, c="lightgray", label="strip pixels (all classes)")
    sc = ax[0].scatter(x, y, c=w, s=4, cmap="viridis")
    cl = ctx["cl"].xy
    ax[0].plot(cl[:, 0], cl[:, 1], "r-", lw=1, label="main-channel centerline")
    for g, col_, lab in (
        (ctx["excl"], "k", "excluded zone"),
        (ctx["keep_poly"], "m", "keep polygon"),
    ):
        if g is not None:
            for p in getattr(g, "geoms", [g]):
                if p.geom_type == "Polygon":
                    ax[0].plot(*p.exterior.xy, col_ + "--", lw=1.2, label=lab)
                    lab = None
    ax[0].plot(*ctx["t_xy"], "k-", lw=3, label="transect")
    ax[0].set_aspect("equal")
    ax[0].legend(fontsize=7, loc="best")
    plt.colorbar(sc, ax=ax[0], label="true WSE (m)", shrink=0.8)
    ax[0].set_title(f"{len(w)} water pixels used (+-{cfg['BUFFER_M']:.0f} m buffer)")
    ax[1].scatter(s, w, c=n, s=3, cmap="coolwarm", alpha=0.5)
    if len(bins):
        ax[1].plot(bins[:, 0], bins[:, 1], "ko", ms=5)
    xs = np.array([-cfg["UP_M"], cfg["DOWN_M"]])
    ax[1].plot(
        xs, r["wse_at_transect"] - r["wss_raw"] * xs, "g-", lw=3, label=f"WSS = {r['wss_raw']:.5f}"
    )
    ax[1].set_xlabel("s along the river (m, + downstream)")
    ax[1].set_ylabel("WSE (m)")
    ax[1].set_title(title[-60:], fontsize=9)
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_main(diag):
    d = diag
    g = d.get("geoid_mean_m")
    main = pd.DataFrame(
        {
            "date_utc": d["time_utc"].dt.strftime("%Y-%m-%d"),
            "time_utc": d["time_utc"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "wss_m_per_m": d.get("wss_raw"),
            "wss_ci95_lo": d.get("wss_raw_ci_lo"),
            "wss_ci95_hi": d.get("wss_raw_ci_hi"),
            "wss_with_crosstrack": d.get("wss_raw_with_crosstrack"),
            "wss_theilsen_bins": d.get("wss_theilsen_bins"),
            "wss_negative": d.get("wss_negative"),
            "wse_at_transect_m": d.get("wse_at_transect"),
            "geoid_mean_m": g,
            "wse_profile_datum_m": (
                (d.get("wse_at_transect") + g)
                if g is not None and d.get("wse_at_transect") is not None
                else np.nan
            ),
            "resid_mad_m": d.get("resid_mad_m"),
            "n_points_used": d.get("n_used"),
            "n_per_100m": d.get("n_per_100m"),
            "reliable": d.get("reliable"),
            "reliability_reasons": d.get("reliability_reasons"),
            "wss_weight": d.get("wss_weight"),
            "duplicate_pass": d.get("duplicate_pass"),
            "flag_bimodal": d.get("flag_bimodal"),
            "mode_sep_m": d.get("mode_sep_m"),
            "corr_s_crosstrack": d.get("corr_s_crosstrack"),
            "window_up_m": d.get("window_up_m"),
            "window_down_m": d.get("window_down_m"),
            "status": d["status"],
            "file": d["file"],
        }
    )
    return main


# 6. AUDIT: what SWOT can and cannot do at this site
def parse_dates(col_):
    s = col_.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    out = pd.to_datetime(s, format="%Y%m%d", errors="coerce")
    rest = out.isna()
    if rest.any():
        a = pd.to_datetime(s[rest], format="%Y-%m-%d", errors="coerce")
        b = pd.to_datetime(s[rest], format="%m/%d/%Y", errors="coerce")
        c = pd.to_datetime(s[rest], errors="coerce")
        out[rest] = a.fillna(b).fillna(c)
    return out.dt.normalize()


def md_table(df, floatfmt="{:.3g}"):
    if df is None or len(df) == 0:
        return "_(no data)_\n"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def one_row_per_pass(diag, cfg):
    """several files (tiles) of the same overpass -> one row: the one with a slope (most points), else the most water pixels."""
    d = diag.sort_values("time_utc").reset_index(drop=True).copy()
    d["_g"] = (
        d["time_utc"].diff().dt.total_seconds().abs().gt(cfg["DEDUPE_MINUTES"] * 60)
        | d["time_utc"].diff().isna()
    ).cumsum()
    for c in ("n_used", "f_water_class", "n_aoi_all"):
        if c not in d.columns:
            d[c] = np.nan
    d["_prio"] = (
        d["wss_raw"].notna().astype(int) * 1e9
        + d["n_used"].fillna(0) * 1e3
        + d["f_water_class"].fillna(0) * 1e0
        + d["n_aoi_all"].fillna(0) * 1e-3
    )
    return (
        d.sort_values("_prio", ascending=False)
        .drop_duplicates("_g")
        .sort_values("time_utc")
        .drop(columns=["_g", "_prio"])
        .reset_index(drop=True)
    )


def audit(diag, comp, cfg, out):
    ad = os.path.join(out, "audit")
    os.makedirs(ad, exist_ok=True)
    P = one_row_per_pass(diag, cfg)
    P["month"] = P["time_utc"].dt.month
    mon2season = {m: k for k, v in cfg["SEASONS"].items() for m in v}
    P["season"] = P["month"].map(mon2season)
    P["swath_covered"] = P["n_aoi_all"].notna()
    P["river_seen"] = P["f_water_class"].fillna(0) >= cfg["MIN_WATER_PIXELS_DETECT"]
    P["slope_ok"] = P["wss_raw"].notna()
    P["slope_reliable"] = P["reliable"].eq(True)
    P.to_csv(os.path.join(ad, "passes_one_row_each.csv"), index=False)
    md = [
        "# SWOT PIXC at the Narayani transect - automatic audit",
        "",
        f"Primary window {cfg['UP_M']:.0f} m up + {cfg['DOWN_M']:.0f} m down, +-{cfg['BUFFER_M']:.0f} m main-channel buffer. "
        f"{len(diag)} PIXC files = {len(P)} distinct overpasses ({P['time_utc'].min():%Y-%m-%d} to {P['time_utc'].max():%Y-%m-%d}).",
        "",
    ]

    # ---- 1 coverage cascade
    def casc(g):
        n = len(g)
        return pd.Series(
            {
                "overpasses": n,
                "swath covers site": int(g["swath_covered"].sum()),
                "river seen (>= %d water px)"
                % cfg["MIN_WATER_PIXELS_DETECT"]: int(g["river_seen"].sum()),
                "slope computed": int(g["slope_ok"].sum()),
                "slope reliable": int(g["slope_reliable"].sum()),
            }
        )

    cov_s = P.groupby("season").apply(casc).reindex(list(cfg["SEASONS"].keys()))
    cov_s.loc["ALL"] = cov_s.sum()
    pct = cov_s.copy()
    for c in cov_s.columns[1:]:
        pct[c + " %"] = (100 * cov_s[c] / cov_s["overpasses"]).round(0)
    cov_s.to_csv(os.path.join(ad, "table1_coverage_by_season.csv"))
    pct.to_csv(os.path.join(ad, "table1_coverage_by_season_with_percent.csv"))
    md += [
        "## 1. Does SWOT see the river? (cascade by season)",
        "",
        md_table(pct.reset_index().rename(columns={"index": "season"}), "{:.0f}"),
        "'swath covers site' = the overpass has pixels inside the area; 'river seen' = at least %d water-class pixels in the strip; "
        "'slope reliable' = passes the reliability tests (points, span, CI, cross-track sensitivity, plausible magnitude)."
        % cfg["MIN_WATER_PIXELS_DETECT"],
        "",
    ]
    cm = P.groupby("month").apply(casc).reindex(range(1, 13)).fillna(0)
    cm.to_csv(os.path.join(ad, "table1b_coverage_by_month.csv"))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.16
    for i, c in enumerate(cm.columns):
        ax.bar(np.arange(1, 13) + (i - 2) * w, cm[c], w, label=c)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("month")
    ax.set_ylabel("overpasses")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("From overpass to reliable slope, by month")
    fig.tight_layout()
    fig.savefig(os.path.join(ad, "fig1_coverage_by_month.png"), dpi=130)
    plt.close(fig)

    # ---- 2 funnel
    steps = ["n_strip_all"] + ["f_" + s for s in FUNNEL_STEPS] + ["n_used"]
    Pf = P[P["swath_covered"] & P["n_strip_all"].notna()].copy()
    for c in steps:
        if c not in Pf.columns:
            Pf[c] = np.nan
    tot = Pf[steps].sum()
    labels = (
        ["pixels in strip (all classes)"]
        + [FUNNEL_LABELS[s] for s in FUNNEL_STEPS]
        + ["used in the window fit"]
    )
    fun = pd.DataFrame({"step": labels, "pixels (sum over all overpasses)": tot.values})
    fun["lost at this step"] = (-fun["pixels (sum over all overpasses)"].diff()).fillna(0).abs()
    fun["% of water-class pixels kept"] = (
        100 * fun["pixels (sum over all overpasses)"] / max(tot["f_water_class"], 1)
    )
    fun.loc[0, "% of water-class pixels kept"] = np.nan
    fun.to_csv(os.path.join(ad, "table2_funnel_all.csv"), index=False)
    fs = (
        Pf.groupby("season")[["f_water_class", "f_quality_flags", "n_used"]]
        .sum()
        .reindex(list(cfg["SEASONS"].keys()))
    )
    fs["% water-class pixels that reach the fit"] = (
        100 * fs["n_used"] / fs["f_water_class"].replace(0, np.nan)
    ).round(1)
    fs.to_csv(os.path.join(ad, "table2b_funnel_by_season.csv"))
    md += [
        "## 2. How many pixels does each filter remove? (all overpasses together)",
        "",
        md_table(fun, "{:,.0f}"),
        "By season:",
        "",
        md_table(fs.reset_index().rename(columns={"index": "season"}), "{:,.1f}"),
        "",
    ]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
    ax[0].barh(fun["step"][::-1], fun["pixels (sum over all overpasses)"][::-1], color="tab:blue")
    ax[0].set_xlabel("pixels")
    ax[0].set_title("Funnel, all overpasses")
    seas = list(cfg["SEASONS"].keys())
    for sname in seas:
        g = Pf[Pf["season"] == sname]
        ax[1].plot(
            range(len(steps) - 1),
            [100 * g[c].sum() / max(g["f_water_class"].sum(), 1) for c in steps[1:]],
            "o-",
            label=sname,
        )
    ax[1].set_xticks(range(len(steps) - 1))
    ax[1].set_xticklabels(
        [c.replace("f_", "") for c in steps[1:]], rotation=35, ha="right", fontsize=8
    )
    ax[1].set_ylabel("% of water-class pixels kept")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    ax[1].set_title("Retention by season")
    fig.tight_layout()
    fig.savefig(os.path.join(ad, "fig2_funnel.png"), dpi=130)
    plt.close(fig)

    # ---- 3 precision by season
    S = P[P["slope_ok"]].copy()
    S["ci_half"] = (S["wss_raw_ci_hi"] - S["wss_raw_ci_lo"]) / 2
    prec = (
        S.groupby("season")
        .agg(
            slopes=("wss_raw", "size"),
            median_points_used=("n_used", "median"),
            median_resid_MAD_m=("resid_mad_m", "median"),
            median_slope_CI_halfwidth=("ci_half", "median"),
            median_slope=("wss_raw", "median"),
            share_negative_pct=("wss_negative", lambda v: 100 * np.mean(v.astype(bool))),
        )
        .reindex(seas)
    )
    prec.to_csv(os.path.join(ad, "table3_precision_by_season.csv"))
    md += [
        "## 3. How precise is the WSE / slope when it works?",
        "",
        md_table(prec.reset_index().rename(columns={"index": "season"}), "{:.4g}"),
        "resid_MAD = robust scatter of the water pixels around the fitted water surface (m); CI = 95% block-bootstrap half-width of the slope (m/m).",
        "",
    ]
    rs = P[P["slope_ok"] & ~P["slope_reliable"]]["reliability_reasons"].str.split(";").explode()
    rs = rs[rs.ne("") & rs.notna()]
    if len(rs):
        rt = (
            pd.crosstab(
                pd.Series(P.loc[rs.index, "season"].to_numpy(), name="season"),
                pd.Series(rs.to_numpy(), name="reason"),
            )
            .reindex(seas)
            .fillna(0)
            .astype(int)
        )
        rt.to_csv(os.path.join(ad, "table4_unreliable_reasons.csv"))
        md += [
            "## 4. Why slopes are judged unreliable",
            "",
            md_table(rt.reset_index().rename(columns={"index": "season"}), "{:.0f}"),
            "",
        ]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, (c, lab) in zip(
        ax,
        (
            ("resid_mad_m", "residual scatter MAD (m)"),
            ("ci_half", "slope 95% CI half-width (m/m)"),
            ("n_used", "pixels used"),
        ),
    ):
        data = [S.loc[S["season"] == k, c].dropna().values for k in seas]
        a.boxplot(data, tick_labels=[k.split(" ")[0] for k in seas])
        a.set_ylabel(lab)
        a.grid(alpha=0.3)
        if c == "ci_half":
            a.set_yscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(ad, "fig3_precision_by_season.png"), dpi=130)
    plt.close(fig)

    # ---- 4 slope time series
    fig, ax = plt.subplots(figsize=(13, 4.2))
    if len(S):
        ax.errorbar(
            S["time_utc"],
            S["wss_raw"] * 1000,
            yerr=[
                (S["wss_raw"] - S["wss_raw_ci_lo"]) * 1000,
                (S["wss_raw_ci_hi"] - S["wss_raw"]) * 1000,
            ],
            fmt="none",
            ecolor="0.7",
            lw=0.8,
        )
        ax.scatter(
            S["time_utc"],
            S["wss_raw"] * 1000,
            c=np.where(S["slope_reliable"], "tab:green", "tab:red"),
            s=22,
            zorder=3,
        )
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("WSS (m/km)")
    ax.grid(alpha=0.3)
    ax.set_title("Slope per overpass (green = reliable)")
    fig.tight_layout()
    fig.savefig(os.path.join(ad, "fig4_slope_timeseries.png"), dpi=130)
    plt.close(fig)

    # ---- 5 window sensitivity
    if comp is not None and comp.shape[1] > 6:
        labs = sorted(
            {c.split("wss_m_per_m_")[1] for c in comp.columns if c.startswith("wss_m_per_m_")}
        )
        prim = [c for c in labs if c.startswith("primary")][0]
        rows = []
        for lab in labs:
            both = comp[[f"wss_m_per_m_{prim}", f"wss_m_per_m_{lab}"]].dropna()
            rows.append(
                dict(
                    window=lab,
                    n_slopes=int(comp[f"wss_m_per_m_{lab}"].notna().sum()),
                    n_reliable=int(comp[f"reliable_{lab}"].eq(True).sum()),
                    median_slope=comp[f"wss_m_per_m_{lab}"].median(),
                    corr_with_primary=both.corr().iloc[0, 1] if len(both) > 3 else np.nan,
                    median_abs_diff_vs_primary=(
                        float(np.median(np.abs(both.iloc[:, 0] - both.iloc[:, 1])))
                        if len(both)
                        else np.nan
                    ),
                )
            )
        ws = pd.DataFrame(rows)
        ws.to_csv(os.path.join(ad, "table5_window_sensitivity.csv"), index=False)
        md += ["## 5. Does the slope depend on the window?", "", md_table(ws, "{:.4g}"), ""]

    # ---- 6 gauge stage
    st = None
    if cfg["STAGE_CSV"] and os.path.exists(cfg["STAGE_CSV"]):
        try:
            g = (
                pd.read_excel(cfg["STAGE_CSV"])
                if cfg["STAGE_CSV"].lower().endswith((".xlsx", ".xls"))
                else pd.read_csv(cfg["STAGE_CSV"])
            )
            dc = cfg["STAGE_DATE_COL"] or next(
                (c for c in g.columns if any(k in c.lower() for k in ("date", "day", "time"))),
                g.columns[0],
            )
            sc_ = cfg["STAGE_COL"] or next(
                (c for c in g.columns if c != dc and pd.api.types.is_numeric_dtype(g[c])), None
            )
            g = (
                pd.DataFrame(
                    {"date": parse_dates(g[dc]), "stage": pd.to_numeric(g[sc_], errors="coerce")}
                )
                .dropna()
                .sort_values("date")
            )
            S2 = S.copy()
            S2["date"] = S2["time_utc"].dt.normalize()
            st = pd.merge_asof(
                S2.sort_values("date"),
                g,
                on="date",
                direction="nearest",
                tolerance=pd.Timedelta(days=cfg["STAGE_MATCH_DAYS"]),
            ).dropna(subset=["stage"])
        except Exception as e:
            md += [f"_(gauge stage not used: {e})_", ""]
    if st is not None and len(st) >= 5:
        rows = []
        for lab, g in [("ALL", st)] + [(k, st[st["season"] == k]) for k in seas]:
            if len(g) >= 4:
                b, a = np.polyfit(g["stage"], g["wse_at_transect"], 1)
                r = g["wse_at_transect"] - (a + b * g["stage"])
                rows.append(
                    dict(
                        season=lab,
                        n=len(g),
                        slope_SWOT_vs_gauge=b,
                        R2=np.corrcoef(g["stage"], g["wse_at_transect"])[0, 1] ** 2,
                        rmse_about_fit_m=float(np.sqrt(np.mean(r**2))),
                        stage_range_m=float(np.ptp(g["stage"])),
                    )
                )
        stt = pd.DataFrame(rows)
        stt.to_csv(os.path.join(ad, "table6_swot_wse_vs_gauge_stage.csv"), index=False)
        md += [
            "## 6. Does SWOT WSE follow the gauge stage? (datum-free: slope should be ~1, residual small)",
            "",
            md_table(stt, "{:.3g}"),
            "",
        ]
        fig, ax = plt.subplots(figsize=(5.8, 5))
        for k in seas:
            g = st[st["season"] == k]
            ax.scatter(g["stage"], g["wse_at_transect"], s=24, label=k)
        ax.set_xlabel("gauge stage (m)")
        ax.set_ylabel("SWOT WSE at transect (m)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(ad, "fig6_swot_vs_gauge_stage.png"), dpi=130)
        plt.close(fig)
    elif cfg["STAGE_CSV"]:
        md += ["_(gauge stage file given but fewer than 5 matched dates)_", ""]
    else:
        md += [
            "## 6. SWOT WSE vs gauge stage",
            "",
            "_Not run: set STAGE_CSV (daily gauge stage, any datum) to test whether SWOT follows the stage in every season._",
            "",
        ]

    # ---- 7 river width
    if cfg["PLANET_WIDTH_CSV"] and os.path.exists(cfg["PLANET_WIDTH_CSV"]):
        try:
            w = pd.read_csv(cfg["PLANET_WIDTH_CSV"])
            dc = next(c for c in w.columns if "date" in c.lower())
            wc = next(c for c in w.columns if "width" in c.lower())
            w = (
                pd.DataFrame(
                    {"date": parse_dates(w[dc]), "width": pd.to_numeric(w[wc], errors="coerce")}
                )
                .dropna()
                .sort_values("date")
            )
            P2 = P.copy()
            P2["date"] = P2["time_utc"].dt.normalize()
            W = pd.merge_asof(
                P2.sort_values("date"),
                w,
                on="date",
                direction="nearest",
                tolerance=pd.Timedelta(days=cfg["PLANET_MATCH_DAYS"]),
            ).dropna(subset=["width"])
            if len(W) >= 6:
                W["width_class"] = pd.cut(
                    W["width"], [0, 110, 150, 400], labels=["< 110 m", "110-150 m", "> 150 m"]
                )
                wt = W.groupby("width_class", observed=True).apply(
                    lambda g: pd.Series(
                        {
                            "overpasses": len(g),
                            "river seen %": 100 * g["river_seen"].mean(),
                            "slope computed %": 100 * g["slope_ok"].mean(),
                            "slope reliable %": 100 * g["slope_reliable"].mean(),
                            "median water px": g["f_water_class"].median(),
                        }
                    )
                )
                wt.to_csv(os.path.join(ad, "table7_by_river_width.csv"))
                md += [
                    "## 7. Does SWOT performance depend on river width? (PlanetScope width, matched within %d days)"
                    % cfg["PLANET_MATCH_DAYS"],
                    "",
                    md_table(wt.reset_index(), "{:.0f}"),
                    "",
                ]
        except Exception as e:
            md += [f"_(PlanetScope width not used: {e})_", ""]
    else:
        md += [
            "## 7. SWOT performance vs river width",
            "",
            "_Not run: set PLANET_WIDTH_CSV (date_width.csv from App 1)._",
            "",
        ]

    open(os.path.join(ad, "SWOT_findings_autosummary.md"), "w", encoding="utf-8").write(
        "\n".join(md)
    )
    print("\n" + "=" * 70 + "\nAUDIT (full text: audit/SWOT_findings_autosummary.md)\n" + "=" * 70)
    print(pct.round(0).to_string())
    print("\nFunnel:\n" + fun.round(1).to_string(index=False))
    print("\nPrecision:\n" + prec.round(5).to_string())


# 7. MAIN
def run(cfg=CONFIG):
    out = cfg["OUT_DIR"]
    os.makedirs(out, exist_ok=True)
    for sub in ("points", "plots", "audit"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    windows = [
        (cfg["UP_M"], cfg["DOWN_M"], f"primary_{int(cfg['UP_M'])}up_{int(cfg['DOWN_M'])}down")
    ]
    for up, dn in cfg["SENSITIVITY_WINDOWS"]:
        if (up, dn) != (cfg["UP_M"], cfg["DOWN_M"]):
            windows.append((up, dn, f"{int(up)}up_{int(dn)}down"))
    max_up, max_down = max(w[0] for w in windows), max(w[1] for w in windows)

    geom, cl = build_centerline(cfg)
    s0 = transect_s0(cfg, geom, cl)
    print(
        f"Centerline {cl.s[-1]:.0f} m long -> available {s0:.0f} m upstream / {cl.s[-1] - s0:.0f} m downstream of the transect "
        f"(requested {max_up:.0f} / {max_down:.0f} m)"
    )
    if s0 < max_up or cl.s[-1] - s0 < max_down:
        print(
            "  WARNING: the centerline is shorter than the requested window - extend it along the MAIN channel."
        )
    to_utm = Transformer.from_crs("EPSG:4326", cfg["UTM_CRS"], always_xy=True)
    back = Transformer.from_crs(cfg["UTM_CRS"], "EPSG:4326", always_xy=True)
    mm = (cl.s >= s0 - max_up - 50) & (cl.s <= s0 + max_down + 50)
    aoi_ll = shapely.ops.transform(
        back.transform, shapely.LineString(cl.xy[mm]).buffer(cfg["BUFFER_M"] + 50)
    )
    tr = read_vector(cfg["TRANSECT_SHP"], cfg["UTM_CRS"])
    tgeom = shapely.union_all(tr.geometry.values)
    t_xy = (
        tgeom.exterior.xy
        if tgeom.geom_type == "Polygon"
        else (
            np.array([p.x for p in getattr(tgeom, "geoms", [tgeom])])
            if tgeom.geom_type.startswith("Multi") and tgeom.geom_type == "MultiPoint"
            else (
                tgeom.xy
                if hasattr(tgeom, "xy")
                else (np.array([tgeom.centroid.x]), np.array([tgeom.centroid.y]))
            )
        )
    )
    if tgeom.geom_type in ("MultiPoint", "MultiLineString"):
        pts = np.array(
            [c for g in tgeom.geoms for c in (g.coords if g.geom_type != "Point" else [(g.x, g.y)])]
        )
        t_xy = (pts[:, 0], pts[:, 1])
    ctx = dict(
        cl=cl,
        s0=s0,
        aoi_ll=aoi_ll,
        to_utm=to_utm,
        max_up=max_up,
        max_down=max_down,
        t_xy=t_xy,
        excl=load_geom(cfg["EXCLUDE_POLYGON_SHP"], cfg["UTM_CRS"]),
        keep_poly=load_geom(cfg["KEEP_POLYGON_SHP"], cfg["UTM_CRS"]),
    )
    print(
        f"Tributary exclusion: polygon={'yes' if ctx['excl'] is not None else 'no'}, s-ranges={cfg['EXCLUDE_S_RANGES_M'] or 'none'}, "
        f"keep-polygon={'yes' if ctx['keep_poly'] is not None else 'no'}"
    )
    wcfgs = {tag: window_cfg(cfg, up, dn) for up, dn, tag in windows}
    for tag, cw in wcfgs.items():
        print(
            f"  window {tag}: needs >= {cw['MIN_POINTS_WINDOW']:.0f} pts to fit; reliable needs >= {cw['REL_MIN_POINTS']:.0f} pts and span >= {cw['REL_MIN_SPAN_M']:.0f} m"
        )

    files = unzip_all(cfg["NC_DIR"], out)
    print(f"\n{len(files)} PIXC files\n")
    rng = np.random.default_rng(0)
    rows = {tag: [] for _, _, tag in windows}
    primary_tag = windows[0][2]
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            base, pack = prepare_file(f, cfg, ctx)
        except Exception as e:
            base, pack = (
                dict(
                    file=os.path.basename(f), time_utc=stamp_from_name(name), status=f"error: {e}"
                ),
                None,
            )
        msg = ""
        for up, dn, tag in windows:
            if pack is None:
                r = dict(base, window_up_m=up, window_down_m=dn)
            else:
                r = process_window(
                    wcfgs[tag], base, pack, rng, out, name, ctx, tag, primary=(tag == primary_tag)
                )
            rows[tag].append(r)
            if tag == primary_tag:
                w = r.get("wss_raw", np.nan)
                msg = (
                    f"strip={base.get('n_strip_all', '-')} water={base.get('f_water_class', '-')} usable={base.get('f_quality_flags', '-')} "
                    f"fit={r.get('n_used', '-')} "
                    + (f"WSS={w:.5f}" if np.isfinite(w) else r.get("status", ""))
                )
        print(f"  {name[-52:]}: {msg}")

    mains, comp = {}, None
    for up, dn, tag in windows:
        diag = pd.DataFrame(rows[tag]).sort_values("time_utc").reset_index(drop=True)
        diag = add_reliability(diag, wcfgs[tag])
        mains[tag] = (diag, make_main(diag))
        m_ = mains[tag][1][
            [
                "file",
                "time_utc",
                "wss_m_per_m",
                "wss_ci95_lo",
                "wss_ci95_hi",
                "n_points_used",
                "reliable",
            ]
        ].copy()
        m_.columns = ["file", "time_utc"] + [f"{c}_{tag}" for c in m_.columns[2:]]
        comp = (
            m_ if comp is None else comp.merge(m_, on=["file", "time_utc"], how="outer")
        )  # key = file (several tiles can share one timestamp)
    diag0, main0 = mains[primary_tag]
    diag0.to_csv(os.path.join(out, "wss_diagnostics.csv"), index=False)
    main0.to_csv(os.path.join(out, "wss_by_date.csv"), index=False, float_format="%.8g")
    comp.to_csv(os.path.join(out, "wss_window_sensitivity.csv"), index=False, float_format="%.8g")
    fcols = (
        ["file", "time_utc", "status", "n_aoi_all", "n_strip_all"]
        + [f"cls{k}" for k in range(8)]
        + ["n_water_class_strip", "n_excluded_zone"]
        + ["f_" + s for s in FUNNEL_STEPS]
        + [
            "wse_peak_m",
            "artifact_bimodal",
            "artifact_mode_sep_m",
            "h_unc_median_m",
            "n_window",
            "n_used",
            "fields_missing",
        ]
    )
    diag0[[c for c in fcols if c in diag0.columns]].to_csv(
        os.path.join(out, "pixc_funnel_by_date.csv"), index=False
    )
    print("\nStatus (primary window):\n" + diag0["status"].value_counts().to_string())
    print(
        f"\nWSS for {int(main0['wss_m_per_m'].notna().sum())} of {len(main0)} files, {int(main0['reliable'].eq(True).sum())} reliable.\nMain CSV: {os.path.join(out, 'wss_by_date.csv')}"
    )
    audit(diag0, comp, cfg, out)
    return main0


if __name__ == "__main__":
    run()
