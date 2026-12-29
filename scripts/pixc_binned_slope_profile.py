"""
SWOT PIXC (.nc)  ->  BIN-MEDIAN water-surface profile and slope AT EACH DISTANCE, TIGHT vs LOOSE filtering, from 1 km upstream to the gauge
=============================================================================================================================================
Two things in one script:

 (1) BINS.  The river strip (UP_M upstream of the transect ... gauge downstream) is cut into 100 m and 200 m bins along the river (s).
     For every bin: median WSE (+ robust scatter, pixel count).  Then the slope AT EACH DISTANCE:
        * local slope = slope of the bin medians inside a sliding window (default 600 m) centred on each bin  (OLS + Theil-Sen, 95 % CI)
        * raw bin-to-bin slope = drop between two neighbouring bin medians (very noisy; shown so you can see the noise)
     and for whole sub-reaches (upstream of transect / transect->gauge / first km / rest to the gauge) the slope of the bin medians with a CI.

 (2) LOOSE vs TIGHT filtering of the SAME pixels (read once, so the comparison is fair):
        LOOSE   = water-class pixels only (classification in LOOSE_CLASSES) with a valid height + the 4 corrections  -> true WSE
        TIGHT   = LOOSE + the full protocol funnel of pixc_main_channel_slope.py:
                  bright_land_flag=0, layover_impact<LAYOVER_MAX, adaptive WSE window around the histogram peak, artifact-mode cut
        ADAPTIVE (optional, set CLIFF_ZONE_M) = TIGHT filtering inside the cliff zone near the transect, only a gross-outlier WSE window outside it
     The CLIFF near the transect is made visible: for every distance bin the script counts how many LOOSE pixels each tight step removes and how much the
     loose bin median differs from the tight one. Use that figure to decide where the cliff zone ends.

Outputs (OUT_DIR):
  profile_bins_by_pass.csv        every bin median (variant, bin size, distance, n pixels, WSE, MAD, raw bin-to-bin slope)
  local_slopes_by_bin.csv         slope at each distance (sliding window of bins)
  reach_slopes_by_pass.csv        slope of the bin medians for sub-reaches + pixel-plane slope for comparison, reliability flags
  filter_retention_by_distance.csv / filter_retention_by_pass_and_distance.csv   what each tight step removes, by distance
  reliable_counts.csv , loose_vs_tight_comparison.csv
  figs/ fig1..fig5 , plots/ one profile + slope-curve figure per pass

Needs: numpy pandas geopandas shapely>=2 scipy xarray netCDF4 pyproj matplotlib  and pixc_main_channel_slope.py in the same folder.
Run:   python pixc_binned_slope_profile.py
"""

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.stats import spearmanr

from pixc_main_channel_slope import (
    CONFIG as BASE_CONFIG,
    build_centerline,
    col,
    design,
    load_geom,
    mode_filter,
    read_pixc_in_aoi,
    stamp_from_name,
    transect_s0,
    true_wse,
    ts_slope,
    unzip_all,
    zone_drop_mask,
)

warnings.filterwarnings("ignore")

# 0. SETTINGS  (edit this block only)
CONFIG = dict(BASE_CONFIG)
DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

CONFIG.update(
    NC_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "zips"),
    TRANSECT_SHP=os.path.join(DATA_DIR, "psscenes_and_swot", "ADCP_shp", "verticals_transect.shp"),
    CENTERLINE_SHP=os.path.join(
        DATA_DIR, "psscenes_and_swot", "aoi", "Centreline_3km_utm.shp"
    ),  # main channel, 1 km above the transect ... gauge
    OUT_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "wss_binned_profile"),
    UTM_CRS="EPSG:32645",
    REVERSE_CENTERLINE=False,
    GAUGE_LONLAT=None,  # (lon, lat) of the gauge -> distance along the centerline; None = use GAUGE_DOWN_M
    GAUGE_DOWN_M=3000.0,
    UP_M=1000.0,  # upstream of the transect
    # bins
    BIN_SIZES=[
        100.0,
        200.0,
    ],  # both are computed; PRIMARY_BIN_M is used for the per-pass figures and the reach comparison tables
    PRIMARY_BIN_M=100.0,
    MIN_PIX_PER_BIN=5,
    LOCAL_WINDOW_M=600.0,  # slope at each distance = slope of the bin medians within +-LOCAL_WINDOW_M/2 of the bin
    MIN_BINS_LOCAL=3,
    N_BOOT=300,
    # filtering
    LOOSE_CLASSES=[
        3,
        4,
        5,
        6,
    ],  # LOOSE variant: only these classes (3 water near land, 4 open water, 5 dark water, 6 low-coherence water near land)
    CLIFF_ZONE_M=None,  # e.g. (-500.0, 700.0): adds the ADAPTIVE variant (tight inside this s-range, only a WSE window outside). None = off
    # (all other tight-filter settings - KEEP_CLASSES, LAYOVER_MAX, WSE_WINDOW_*, ARTIFACT_* - come from pixc_main_channel_slope.CONFIG)
    # sub-reaches: (name, metres from the transect (negative = upstream), "gauge" allowed)
    REACHES=[
        ("whole", -1000.0, "gauge"),
        ("upstream_of_transect", -1000.0, 0.0),
        ("transect_to_gauge", 0.0, "gauge"),
        ("first_km_down", 0.0, 1000.0),
        ("far_to_gauge", 1000.0, "gauge"),
    ],
    MIN_BIN_FRACTION=0.6,
    MIN_SPAN_FRACTION=0.7,  # reliable reach slope: enough filled bins and enough river length
    # output
    SAVE_PLOTS=True,  # one profile + slope-curve figure per pass
    SAVE_POINTS=False,  # write the LOOSE pixels with their loose/tight flags to points/*.gpkg
)

VARIANT_COLOR = {"loose": "tab:red", "tight": "tab:blue", "adaptive": "tab:green"}
STEP_LABELS = {
    1: "water class (tight list)",
    2: "bright_land_flag",
    3: "layover_impact",
    4: "WSE window",
    5: "artifact (upper) mode",
    6: "optional extras",
}
SEASON_COLORS = {
    "monsoon (Jun-Sep)": "tab:blue",
    "post-monsoon (Oct-Nov)": "tab:orange",
    "dry (Dec-May)": "tab:red",
}


# 1. FILTERING: LOOSE and TIGHT from the same pixels
def filter_variants(df, s, n, cfg, win):
    """LOOSE (water class + valid true WSE) and TIGHT (protocol funnel). `fail` = number of the first tight step that removes a loose pixel (0 = survives)."""
    N = len(df)
    cls = col(df, "classification")
    wse, okc, used = true_wse(df, cfg)
    loose = np.isin(cls, cfg["LOOSE_CLASSES"]) & okc
    fail = np.zeros(N, int)
    keep = loose.copy()

    def step(ok, code):
        nonlocal keep
        gone = keep & ~ok
        fail[gone] = code
        keep &= ok

    step(np.isin(cls, cfg["KEEP_CLASSES"]), 1)
    bl = col(df, "bright_land_flag")
    if cfg["REQUIRE_BRIGHT_LAND_ZERO"] and bl is not None:
        step(bl == 0, 2)
    lo = col(df, "layover_impact")
    if lo is not None:
        lov = lo.astype(float)
        lov = np.abs(lov) if cfg["LAYOVER_ABS"] else lov
        step(np.isfinite(lov) & (lov < cfg["LAYOVER_MAX"]), 3)
    window_ok = np.ones(N, bool)
    peak = np.nan
    if cfg["WSE_WINDOW_ON"] and keep.sum() >= 20:
        w0 = wse[keep]
        bw = cfg["WSE_PEAK_BIN_M"]
        edges = np.arange(np.floor(w0.min() / bw) * bw, np.ceil(w0.max() / bw) * bw + 2 * bw, bw)
        h, _ = np.histogram(w0, edges)
        hs = np.convolve(h, np.array([1, 2, 3, 2, 1]) / 9.0, mode="same")
        peak = 0.5 * (edges[:-1] + edges[1:])[int(np.argmax(hs))]
        window_ok = np.isfinite(wse) & (np.abs(wse - peak) <= cfg["WSE_WINDOW_HALF_M"])
        step(window_ok, 4)
    info = dict(bimodal=False, mode_sep_m=np.nan)
    if cfg["ARTIFACT_MODE_CUT"] and keep.sum() >= 100:
        idx = np.where(keep)[0]
        inwin = (s[idx] >= win[0]) & (s[idx] <= win[1])
        if inwin.sum() >= 100:
            b0, *_ = np.linalg.lstsq(
                design(s[idx][inwin], n[idx][inwin]), wse[idx][inwin], rcond=None
            )
            rr = wse[idx] - design(s[idx], n[idx]) @ b0
            sel, info = mode_filter(rr[inwin], dict(cfg, BIMODAL_KEEP=cfg["ARTIFACT_KEEP"]))
            if info["bimodal"]:
                drop = idx[inwin][~sel]
                fail[drop] = 5
                keep[drop] = False
    extras = np.ones(N, bool)
    for fname, key, op in (
        ("water_frac", "WATER_FRAC_MIN", "ge"),
        ("phase_noise_std", "PHASE_NOISE_MAX", "le"),
        ("dark_frac", "DARK_FRAC_MAX", "le"),
    ):
        v, thr = col(df, fname), cfg.get(key)
        if v is not None and thr is not None:
            v = v.astype(float)
            extras &= np.isfinite(v) & ((v >= thr) if op == "ge" else (v <= thr))
    pn, dd = col(df, "phase_noise_std"), col(df, "dheight_dphase")
    if pn is not None and dd is not None and cfg["H_UNC_MAX"] is not None:
        hu = np.abs(pn.astype(float) * dd.astype(float))
        extras &= np.isfinite(hu) & (hu <= cfg["H_UNC_MAX"])
    for flag in cfg["STRICT_FLAGS"]:
        v = col(df, flag)
        if v is not None:
            extras &= v == 0
    step(extras, 6)
    return dict(
        wse=wse,
        loose=loose,
        tight=keep,
        fail=fail,
        window_ok=window_ok,
        peak=peak,
        info=info,
        corrections=",".join(used),
    )


def prepare_pixels(f, cfg, ctx):
    """read one PIXC file -> (s, n, wse, loose/tight/adaptive masks, fail step)."""
    name = os.path.splitext(os.path.basename(f))[0]
    row = dict(file=os.path.basename(f), time_utc=stamp_from_name(name))
    df = read_pixc_in_aoi(f, ctx["aoi_ll"])
    if df is None:
        row["status"] = "no_pixels_in_aoi"
        return row, None
    if "classification" not in df.columns or "height" not in df.columns:
        row["status"] = "missing_height_or_classification"
        return row, None
    x, y = ctx["to_utm"].transform(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    s, n = ctx["cl"].project(np.column_stack([x, y]))
    s = s - ctx["s0"]
    m = (s >= -ctx["up"]) & (s <= ctx["down"]) & (np.abs(n) <= cfg["BUFFER_M"])
    x, y, s, n, df = x[m], y[m], s[m], n[m], df[m].reset_index(drop=True)
    row["n_strip_all"] = len(df)
    if len(df) == 0:
        row["status"] = "no_pixels_in_strip"
        return row, None
    drop = zone_drop_mask(x, y, s, cfg, ctx["excl"], ctx["keep_poly"])
    x, y, s, n, df = x[~drop], y[~drop], s[~drop], n[~drop], df[~drop].reset_index(drop=True)
    return row, build_pack(row, df, x, y, s, n, cfg, ctx)


def build_pack(row, df, x, y, s, n, cfg, ctx):
    res = filter_variants(df, s, n, cfg, (-ctx["up"], ctx["down"]))
    row["n_loose"], row["n_tight"] = int(res["loose"].sum()), int(res["tight"].sum())
    row["wse_peak_m"], row["artifact_bimodal"] = res["peak"], res["info"]["bimodal"]
    if row["n_loose"] < 20:
        row["status"] = "too_few_water_pixels"
        return None
    row["status"] = "ok"
    pack = dict(
        x=x, y=y, s=s, n=n, wse=res["wse"], loose=res["loose"], tight=res["tight"], fail=res["fail"]
    )
    if cfg["CLIFF_ZONE_M"] is not None:
        z0, z1 = cfg["CLIFF_ZONE_M"]
        in_zone = (s >= z0) & (s <= z1)
        pack["adaptive"] = res["loose"] & (res["tight"] | (~in_zone & res["window_ok"]))
    if cfg["SAVE_POINTS"]:
        pack["df"] = df
    return pack


# 2. BINS, LOCAL SLOPES, REACH SLOPES
def bin_stats(s, w, edges, min_pix):
    """rows: s_mid, s_med, wse_median, mad, n, bin_index"""
    idx = np.digitize(s, edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        k = int(m.sum())
        if k >= min_pix:
            wb = w[m]
            med = np.median(wb)
            rows.append(
                (
                    0.5 * (edges[b] + edges[b + 1]),
                    np.median(s[m]),
                    med,
                    1.4826 * np.median(np.abs(wb - med)),
                    k,
                    b,
                )
            )
    return np.array(rows) if rows else np.empty((0, 6)), idx


def local_slopes(s, w, edges, cfg, rng):
    """slope at each distance: OLS and Theil-Sen of the bin medians in a sliding window; 95 % CI (OLS) from resampling the pixels inside every bin."""
    bins, idx = bin_stats(s, w, edges, cfg["MIN_PIX_PER_BIN"])
    rows = []
    if len(bins) < cfg["MIN_BINS_LOCAL"]:
        return rows, bins
    nb, nboot = len(bins), cfg["N_BOOT"]
    BM = np.empty((nboot, nb))
    for j, b in enumerate(bins[:, 5].astype(int)):
        wb = w[idx == b]
        BM[:, j] = np.median(wb[rng.integers(0, len(wb), (nboot, len(wb)))], axis=1)
    half = cfg["LOCAL_WINDOW_M"] / 2 + 1e-6
    for j in range(nb):
        m = np.abs(bins[:, 0] - bins[j, 0]) <= half
        if m.sum() < cfg["MIN_BINS_LOCAL"]:
            continue
        x, y = bins[m, 1], bins[m, 2]
        xm = x - x.mean()
        den = float(xm @ xm)
        if den <= 0:
            continue
        b_ols = float(xm @ (y - y.mean()) / den)
        Y = BM[:, m]
        sl = ((Y - Y.mean(1, keepdims=True)) @ xm) / den
        lo_, hi_ = np.percentile(sl, [2.5, 97.5])
        row = dict(
            s_center_m=bins[j, 0],
            n_bins=int(m.sum()),
            n_pix_window=int(bins[m, 4].sum()),
            wse_median_m=bins[j, 2],
            wss_ols=-b_ols,
            wss_ts=-ts_slope(x, y),
            ci_lo=-hi_,
            ci_hi=-lo_,
        )
        row["ci_excludes_zero"] = bool((row["ci_lo"] > 0) or (row["ci_hi"] < 0))
        rows.append(row)
    return rows, bins


def raw_bin_to_bin(bins):
    """raw slope between neighbouring bin medians (nan if a bin is missing in between)"""
    out = np.full(len(bins), np.nan)
    for j in range(len(bins) - 1):
        if int(bins[j + 1, 5]) - int(bins[j, 5]) == 1:
            out[j] = -(bins[j + 1, 2] - bins[j, 2]) / (bins[j + 1, 1] - bins[j, 1])
    return out


def plane_fit_ci(s, n, w, lo, hi, nboot, rng, block=50.0):
    """pixel-level plane WSE = a + b*s + c*n, 95 % CI by resampling 50 m blocks (same idea as the earlier scripts), for a comparison with the bin-median slope"""
    m = (s >= lo) & (s <= hi)
    if m.sum() < 50 or np.ptp(s[m]) < 0.5 * (hi - lo):
        return np.nan, np.nan, np.nan
    s, n, w = s[m], n[m], w[m]
    mid = 0.5 * (lo + hi)
    X = np.column_stack([np.ones_like(s), s - mid, n])
    beta, *_ = np.linalg.lstsq(X, w, rcond=None)
    edges = np.arange(lo, hi + block, block)
    idx = np.digitize(s, edges) - 1
    xtx, xty = [], []
    for b in range(len(edges) - 1):
        k = idx == b
        if k.sum() >= 5:
            xtx.append(X[k].T @ X[k])
            xty.append(X[k].T @ w[k])
    if len(xtx) < 4:
        return -beta[1], np.nan, np.nan
    xtx, xty = np.array(xtx), np.array(xty)
    B = len(xtx)
    cnt = np.stack([np.bincount(rng.integers(0, B, B), minlength=B) for _ in range(nboot)]).astype(
        float
    )
    A = (cnt @ xtx.reshape(B, 9)).reshape(nboot, 3, 3)
    yv = cnt @ xty
    out = np.full(nboot, np.nan)
    for k in range(nboot):
        try:
            out[k] = np.linalg.solve(A[k], yv[k])[1]
        except np.linalg.LinAlgError:
            pass
    if np.isfinite(out).sum() < 10:
        return -beta[1], np.nan, np.nan
    a, b = np.nanpercentile(out, [2.5, 97.5])
    return -beta[1], -b, -a


def reach_slope(bins, lo, hi, bin_m, cfg, rng):
    """slope of the bin medians inside [lo, hi]; CI by resampling whole bins (bins are the blocks)."""
    m = (bins[:, 1] >= lo) & (bins[:, 1] <= hi) if len(bins) else np.zeros(0, bool)
    possible = max(1, int(round((hi - lo) / bin_m)))
    r = dict(n_bins=int(m.sum()), n_bins_possible=possible)
    if m.sum() < 4:
        r["status"] = "too_few_bins"
        return r
    x, y = bins[m, 1], bins[m, 2]
    xm = x - x.mean()
    b = float(xm @ (y - y.mean()) / (xm @ xm))
    r.update(
        wss_ols=-b,
        wss_ts=-ts_slope(x, y),
        span_m=float(np.ptp(x)),
        n_pix=int(bins[m, 4].sum()),
        wse_mean_m=float(y.mean()),
    )
    r["resid_rmse_m"] = float(np.sqrt(np.mean((y - (y.mean() + b * xm)) ** 2)))
    r["monotonic_fraction"] = float(np.mean(np.diff(y) < 0))
    idx = rng.integers(0, len(x), (cfg["N_BOOT"], len(x)))
    X, Y = x[idx], y[idx]
    Xc = X - X.mean(1, keepdims=True)
    den = (Xc**2).sum(1)
    ok = den > 0
    sl = (Xc * (Y - Y.mean(1, keepdims=True))).sum(1)[ok] / den[ok]
    if ok.sum() >= 10:
        lo_, hi_ = np.percentile(sl, [2.5, 97.5])
        r["ci_lo"], r["ci_hi"] = -hi_, -lo_
    r["status"] = "ok"
    return r


def label_reach(r, lo, hi, cfg):
    """reliable = enough bins, enough span, CI excludes zero and is narrow, plausible magnitude (same CI/size limits as the pixel-plane runs)"""
    reasons = []
    if r.get("status") != "ok" or not np.isfinite(r.get("ci_lo", np.nan)):
        reasons.append("no_slope")
    else:
        if r["n_bins"] < cfg["MIN_BIN_FRACTION"] * r["n_bins_possible"]:
            reasons.append("few_bins")
        if r["span_m"] < cfg["MIN_SPAN_FRACTION"] * (hi - lo):
            reasons.append("short_span")
        if not (r["ci_lo"] > 0 or r["ci_hi"] < 0):
            reasons.append("ci_includes_zero")
        if (r["ci_hi"] - r["ci_lo"]) / 2 > cfg["REL_MAX_CI_HALF"]:
            reasons.append("wide_ci")
        if abs(r["wss_ols"]) > cfg["REL_MAX_ABS_WSS"]:
            reasons.append("implausible_magnitude")
    r["ci_half_width"] = (
        (r["ci_hi"] - r["ci_lo"]) / 2
        if "ci_lo" in r and np.isfinite(r.get("ci_lo", np.nan))
        else np.nan
    )
    r["reliability_reasons"] = ";".join(reasons)
    r["reliable"] = len(reasons) == 0
    return r


# 3. ONE FILE
def analyze_pack(base, pack, cfg, edges_by_bin, reaches, rng):
    """returns profile rows, local-slope rows, reach rows, retention rows and the objects needed for the per-pass figure"""
    key = dict(file=base["file"], time_utc=base["time_utc"])
    variants = [v for v in ("loose", "tight", "adaptive") if v in pack]
    prof, loc, rea, ret = [], [], [], []
    store = {}
    for v in variants:
        m = pack[v]
        s, n, w = pack["s"][m], pack["n"][m], pack["wse"][m]
        for bm, edges in edges_by_bin.items():
            lrows, bins = local_slopes(s, w, edges, cfg, rng)
            fd = raw_bin_to_bin(bins) if len(bins) else np.array([])
            for r, f in zip(bins, fd):
                prof.append(
                    dict(
                        key,
                        variant=v,
                        bin_m=bm,
                        s_mid_m=r[0],
                        s_med_m=r[1],
                        wse_median_m=r[2],
                        mad_m=r[3],
                        n_pix=int(r[4]),
                        raw_slope_to_next_bin=f,
                    )
                )
            for r in lrows:
                loc.append(dict(key, variant=v, bin_m=bm, **r))
            for name, lo, hi in reaches:
                r = label_reach(reach_slope(bins, lo, hi, bm, cfg, rng), lo, hi, cfg)
                if bm == cfg["PRIMARY_BIN_M"]:
                    r["wss_plane"], r["plane_ci_lo"], r["plane_ci_hi"] = plane_fit_ci(
                        s, n, w, lo, hi, cfg["N_BOOT"], rng
                    )
                rea.append(dict(key, variant=v, bin_m=bm, reach=name, lo_m=lo, hi_m=hi, **r))
            store[(v, bm)] = (bins, lrows)
    # what does each tight step remove, and how far does the loose median sit from the tight one, by distance (primary bin)
    edges = edges_by_bin[cfg["PRIMARY_BIN_M"]]
    L, T = pack["loose"], pack["tight"]
    idx = np.digitize(pack["s"], edges) - 1
    for b in range(len(edges) - 1):
        k = (idx == b) & L
        if not k.any():
            continue
        kt = k & T
        row = dict(
            key,
            s_mid_m=0.5 * (edges[b] + edges[b + 1]),
            n_loose=int(k.sum()),
            n_tight=int(kt.sum()),
        )
        for code in STEP_LABELS:
            row[f"removed_step{code}"] = int((pack["fail"][k] == code).sum())
        row["wse_loose"] = (
            float(np.median(pack["wse"][k])) if k.sum() >= cfg["MIN_PIX_PER_BIN"] else np.nan
        )
        row["wse_tight"] = (
            float(np.median(pack["wse"][kt])) if kt.sum() >= cfg["MIN_PIX_PER_BIN"] else np.nan
        )
        ret.append(row)
    return prof, loc, rea, ret, store


# 4. TABLES
def add_pass_info(files_df, cfg):
    """one overpass can come as several tiles: keep the tile with most loose pixels as the representative file of the pass"""
    d = files_df.sort_values("time_utc").reset_index(drop=True).copy()
    gap = (
        d["time_utc"].diff().dt.total_seconds().abs().gt(cfg["DEDUPE_MINUTES"] * 60)
        | d["time_utc"].diff().isna()
    )
    d["pass_id"] = gap.cumsum()
    d["n_loose"] = d["n_loose"].fillna(0)
    best = d.sort_values("n_loose", ascending=False).drop_duplicates("pass_id")["file"]
    d["primary_file"] = d["file"].isin(set(best))
    return d


def season_of(ts, cfg):
    m2s = {m: k for k, v in cfg["SEASONS"].items() for m in v}
    return ts.dt.month.map(m2s)


def reliable_counts(reach_df, cfg):
    P = reach_df[reach_df["primary_file"]]
    rows = []
    for (v, bm, rc), g in P.groupby(["variant", "bin_m", "reach"], sort=False):
        for sname in list(cfg["SEASONS"].keys()) + ["ALL"]:
            q = g if sname == "ALL" else g[g["season"] == sname]
            rows.append(
                dict(
                    variant=v,
                    bin_m=bm,
                    reach=rc,
                    season=sname,
                    passes=len(q),
                    slope_computed=int(q["wss_ols"].notna().sum()),
                    reliable=int(q["reliable"].eq(True).sum()),
                    median_ci_half_width_m_per_km=(
                        1000 * float(q["ci_half_width"].median())
                        if q["ci_half_width"].notna().any()
                        else np.nan
                    ),
                )
            )
    return pd.DataFrame(rows)


def compare_variants(reach_df, cfg):
    """loose vs tight on the same passes, per reach and bin size"""
    P = reach_df[reach_df["primary_file"]]
    rows = []
    for (rc, bm), g in P.groupby(["reach", "bin_m"], sort=False):
        piv = g.pivot_table(index="file", columns="variant", values="wss_ols")
        rel = g.pivot_table(index="file", columns="variant", values="reliable", aggfunc="first")
        rmse = g.pivot_table(index="file", columns="variant", values="resid_rmse_m")
        half = g.pivot_table(index="file", columns="variant", values="ci_half_width")
        st = g.pivot_table(index="file", columns="variant", values="wse_mean_m")
        for v2 in [c for c in piv.columns if c != "tight"]:
            if "tight" not in piv.columns:
                continue
            both = piv[["tight", v2]].dropna()
            row = dict(reach=rc, bin_m=bm, compare=f"{v2} vs tight", n_both=len(both))
            if len(both) >= 5:
                d = both[v2] - both["tight"]
                row.update(
                    corr=float(both.corr().iloc[0, 1]),
                    bias_m_per_km=1000 * float(d.mean()),
                    mae_m_per_km=1000 * float(d.abs().mean()),
                    median_abs_diff_m_per_km=1000 * float(d.abs().median()),
                )
            for v in ("tight", v2):
                row[f"{v}_reliable"] = int(rel[v].eq(True).sum()) if v in rel else np.nan
                row[f"{v}_median_ci_half_m_per_km"] = (
                    1000 * float(half[v].median()) if v in half else np.nan
                )
                row[f"{v}_median_bin_resid_rmse_m"] = (
                    float(rmse[v].median()) if v in rmse else np.nan
                )
                if v in piv and v in st:
                    z = pd.concat([piv[v], st[v]], axis=1, keys=["s", "h"]).dropna()
                    row[f"{v}_spearman_slope_vs_stage"] = (
                        float(spearmanr(z["s"], z["h"])[0]) if len(z) >= 8 else np.nan
                    )
            rows.append(row)
    return pd.DataFrame(rows)


def retention_tables(ret_df, cfg):
    d = ret_df[ret_df["primary_file"]].copy()
    d["season"] = season_of(d["time_utc"], cfg)
    d["dwse_loose_minus_tight"] = d["wse_loose"] - d["wse_tight"]
    out = []
    steps = [f"removed_step{c}" for c in STEP_LABELS]
    for sname in list(cfg["SEASONS"].keys()) + ["ALL"]:
        g = d if sname == "ALL" else d[d["season"] == sname]
        if g.empty:
            continue
        a = (
            g.groupby("s_mid_m")
            .agg(
                n_loose=("n_loose", "sum"),
                n_tight=("n_tight", "sum"),
                n_passes=("file", "nunique"),
                median_dwse_loose_minus_tight_m=("dwse_loose_minus_tight", "median"),
                q25_dwse=("dwse_loose_minus_tight", lambda x: x.quantile(0.25)),
                q75_dwse=("dwse_loose_minus_tight", lambda x: x.quantile(0.75)),
                **{c: (c, "sum") for c in steps},
            )
            .reset_index()
        )
        a["pct_kept_by_tight"] = 100 * a["n_tight"] / a["n_loose"]
        for c in steps:
            a["pct_" + c] = 100 * a[c] / a["n_loose"]
        a.insert(0, "season", sname)
        out.append(a)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# 5. FIGURES
def _vlines(ax, gauge_s):
    ax.axvline(0, color="k", lw=1.5)
    ax.axvline(gauge_s, color="purple", lw=1.5)


def fig_retention(rt, gauge_s, path):
    a = rt[rt["season"] == "ALL"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].plot(
        a["s_mid_m"],
        a["n_loose"] / a["n_passes"],
        "-o",
        ms=3,
        color=VARIANT_COLOR["loose"],
        label="loose",
    )
    ax[0].plot(
        a["s_mid_m"],
        a["n_tight"] / a["n_passes"],
        "-o",
        ms=3,
        color=VARIANT_COLOR["tight"],
        label="tight",
    )
    ax[0].set_ylabel("pixels per bin per pass (mean)")
    ax[0].set_title("Pixels that reach the bin median")
    ax[0].legend()
    bottom = np.zeros(len(a))
    for c, lab in STEP_LABELS.items():
        v = a[f"pct_removed_step{c}"].to_numpy()
        if np.nansum(v) > 0:
            ax[1].bar(
                a["s_mid_m"],
                v,
                width=(a["s_mid_m"].diff().median() or 100) * 0.9,
                bottom=bottom,
                label=lab,
            )
            bottom += np.nan_to_num(v)
    ax[1].set_ylabel("% of loose pixels removed")
    ax[1].set_title("What the tight filter removes, by distance")
    ax[1].legend(fontsize=7)
    for sname, c in SEASON_COLORS.items():
        g = rt[rt["season"] == sname]
        if len(g):
            ax[2].plot(
                g["s_mid_m"], g["median_dwse_loose_minus_tight_m"], "-o", ms=3, color=c, label=sname
            )
    ax[2].axhline(0, color="gray", lw=0.8)
    ax[2].set_ylabel("median(loose bin) - median(tight bin)  (m)")
    ax[2].set_title("Bias of the loose profile (cliff pixels sit above the water)")
    ax[2].legend(fontsize=8)
    for x_ in ax:
        _vlines(x_, gauge_s)
        x_.set_xlabel("distance from transect (m, + downstream)")
        x_.grid(alpha=0.3)
    fig.suptitle("Where does the cliff matter? (transect = black, gauge = purple)", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_local_patterns(loc, files_df, gauge_s, cfg, path):
    bm = cfg["PRIMARY_BIN_M"]
    d = loc[(loc["bin_m"] == bm) & loc["primary_file"]].copy()
    d["season"] = season_of(d["time_utc"], cfg)
    seas = list(cfg["SEASONS"].keys())
    fig, ax = plt.subplots(1, len(seas), figsize=(5.4 * len(seas), 4.8), sharey=True)
    ax = np.atleast_1d(ax)
    for a, sname in zip(ax, seas):
        for v in [x for x in ("loose", "tight", "adaptive") if x in set(d["variant"])]:
            g = d[(d["season"] == sname) & (d["variant"] == v)]
            if g.empty:
                continue
            q = g.groupby("s_center_m")["wss_ols"].quantile([0.25, 0.5, 0.75]).unstack() * 1000
            a.plot(
                q.index,
                q[0.5],
                "-",
                lw=2,
                color=VARIANT_COLOR[v],
                label=f"{v} (median of {g['file'].nunique()} passes)",
            )
            a.fill_between(q.index, q[0.25], q[0.75], color=VARIANT_COLOR[v], alpha=0.15)
        a.axhline(0, color="gray", lw=0.8)
        _vlines(a, gauge_s)
        a.set_title(sname)
        a.set_xlabel("distance from transect (m)")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    ax[0].set_ylabel(f"local slope, {cfg['LOCAL_WINDOW_M']:.0f} m window of {bm:.0f} m bins (m/km)")
    fig.suptitle("Slope at each distance, all passes (band = inter-quartile range)", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_profiles(prof, gauge_s, cfg, path):
    bm = cfg["PRIMARY_BIN_M"]
    d = prof[(prof["bin_m"] == bm) & prof["primary_file"]].copy()
    d["season"] = season_of(d["time_utc"], cfg)
    vars_ = [x for x in ("loose", "tight", "adaptive") if x in set(d["variant"])]
    seas = list(cfg["SEASONS"].keys())
    fig, ax = plt.subplots(
        len(vars_),
        len(seas),
        figsize=(5.2 * len(seas), 3.8 * len(vars_)),
        sharey=True,
        sharex=True,
        squeeze=False,
    )
    for i, v in enumerate(vars_):
        for j, sname in enumerate(seas):
            a = ax[i, j]
            g = d[(d["variant"] == v) & (d["season"] == sname)]
            curves = []
            for f, p in g.groupby("file"):
                p = p.sort_values("s_mid_m")
                if len(p) < 8 or p["s_mid_m"].min() > -150 or p["s_mid_m"].max() < 150:
                    continue
                ref = np.interp(0.0, p["s_mid_m"], p["wse_median_m"])
                a.plot(
                    p["s_mid_m"],
                    p["wse_median_m"] - ref,
                    "-",
                    color=SEASON_COLORS[sname],
                    lw=0.8,
                    alpha=0.5,
                )
                curves.append((p["s_mid_m"].to_numpy(), p["wse_median_m"].to_numpy() - ref))
            if curves:
                grid = np.arange(-cfg["UP_M"], gauge_s + 1, bm)
                st = np.array([np.interp(grid, x, y, left=np.nan, right=np.nan) for x, y in curves])
                a.plot(grid, np.nanmedian(st, axis=0), "k-", lw=3)
            _vlines(a, gauge_s)
            a.grid(alpha=0.3)
            a.set_title(f"{v} - {sname} ({len(curves)} passes)", fontsize=9)
            if i == len(vars_) - 1:
                a.set_xlabel("distance from transect (m)")
        ax[i, 0].set_ylabel("bin-median WSE minus WSE at the transect (m)")
    fig.suptitle(f"Water-surface profile from {bm:.0f} m bin medians (black = median curve)", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_loose_vs_tight(reach_df, cfg, path):
    P = reach_df[reach_df["primary_file"] & (reach_df["bin_m"] == cfg["PRIMARY_BIN_M"])].copy()
    P["season"] = season_of(P["time_utc"], cfg)
    reaches = list(dict.fromkeys(P["reach"]))
    nc = min(3, len(reaches))
    nr = int(np.ceil(len(reaches) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(5.2 * nc, 5 * nr), squeeze=False)
    for a, rc in zip(ax.ravel(), reaches):
        g = P[P["reach"] == rc]
        piv = g.pivot_table(index="file", columns="variant", values="wss_ols")
        if not {"tight", "loose"} <= set(piv.columns):
            continue
        sea = g.drop_duplicates("file").set_index("file")["season"]
        z = piv[["tight", "loose"]].dropna()
        for sname, c in SEASON_COLORS.items():
            q = z[sea.reindex(z.index) == sname]
            a.plot(1000 * q["tight"], 1000 * q["loose"], "o", ms=4, color=c, alpha=0.7, label=sname)
        if len(z):
            lim = [1000 * min(z.min().min(), 0), 1000 * z.max().max()]
            a.plot(lim, lim, "k--", lw=1)
            a.set_title(f"{rc}: r = {z.corr().iloc[0, 1]:.2f}, n = {len(z)}", fontsize=10)
        a.set_xlabel("tight slope (m/km)")
        a.set_ylabel("loose slope (m/km)")
        a.grid(alpha=0.3)
    ax.ravel()[0].legend(fontsize=7)
    for a in ax.ravel()[len(reaches) :]:
        a.axis("off")
    fig.suptitle("Slope of the bin medians: loosely vs tightly filtered pixels, same passes", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_reliable(rc_df, cfg, path):
    d = rc_df[(rc_df["season"] == "ALL") & (rc_df["bin_m"] == cfg["PRIMARY_BIN_M"])]
    reaches = list(dict.fromkeys(d["reach"]))
    vars_ = list(dict.fromkeys(d["variant"]))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    w = 0.8 / len(vars_)
    for i, v in enumerate(vars_):
        g = d[d["variant"] == v].set_index("reach").reindex(reaches)
        ax.bar(
            np.arange(len(reaches)) + (i - (len(vars_) - 1) / 2) * w,
            g["reliable"],
            w,
            color=VARIANT_COLOR[v],
            label=v,
        )
    ax.set_xticks(range(len(reaches)))
    ax.set_xticklabels(reaches, rotation=15, fontsize=8)
    ax.set_ylabel("reliable passes")
    ax.set_title("Reliable bin-median slopes (CI excludes zero, enough bins, narrow CI)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_pass(path, pack, base, store, reach_rows, gauge_s, cfg):
    bm = cfg["PRIMARY_BIN_M"]
    fig, ax = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1])
    )
    L, T = pack["loose"], pack["tight"]
    ax[0].scatter(
        pack["s"][L & ~T],
        pack["wse"][L & ~T],
        s=3,
        c="lightgray",
        label="removed by the tight filter",
    )
    ax[0].scatter(
        pack["s"][T], pack["wse"][T], s=3, c="lightsteelblue", label="kept by the tight filter"
    )
    for v in [x for x in ("loose", "tight", "adaptive") if (x, bm) in store]:
        bins, lrows = store[(v, bm)]
        if len(bins):
            ax[0].plot(
                bins[:, 1],
                bins[:, 2],
                "o-",
                color=VARIANT_COLOR[v],
                ms=4,
                lw=1,
                label=f"{v}: {bm:.0f} m bin medians",
            )
        if lrows:
            ld = pd.DataFrame(lrows)
            ax[1].plot(
                ld["s_center_m"], 1000 * ld["wss_ols"], "-o", color=VARIANT_COLOR[v], ms=3, label=v
            )
            ax[1].fill_between(
                ld["s_center_m"],
                1000 * ld["ci_lo"],
                1000 * ld["ci_hi"],
                color=VARIANT_COLOR[v],
                alpha=0.15,
            )
    for r in reach_rows:
        if (
            r["reach"] == "transect_to_gauge"
            and r["bin_m"] == bm
            and np.isfinite(r.get("wss_ols", np.nan))
        ):
            ax[1].hlines(
                1000 * r["wss_ols"],
                r["lo_m"],
                r["hi_m"],
                color=VARIANT_COLOR[r["variant"]],
                ls="--",
                lw=2,
            )
    lo_, hi_ = np.percentile(pack["wse"][L], [1, 99])
    ax[0].set_ylim(lo_ - 1, hi_ + 1)
    ax[0].set_ylabel("true WSE (m)")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title(os.path.splitext(base["file"])[0][-70:], fontsize=9)
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].set_ylabel(
        f"local slope (m/km), {cfg['LOCAL_WINDOW_M']:.0f} m window\n(dashed = transect to gauge)"
    )
    ax[1].legend(fontsize=8)
    ax[1].set_xlabel("distance from transect (m, + downstream)")
    for a in ax:
        _vlines(a, gauge_s)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# 6. MAIN
def resolve_reaches(cfg, gauge_s):
    out = []
    for name, lo, hi in cfg["REACHES"]:
        hi_ = gauge_s if hi == "gauge" else float(hi)
        lo_ = gauge_s if lo == "gauge" else float(lo)
        hi_ = min(hi_, gauge_s)
        if hi_ - lo_ >= 400:
            out.append((name, lo_, hi_))
        else:
            print(f"  reach {name} skipped (shorter than 400 m)")
    return out


def run(cfg=CONFIG):
    out = cfg["OUT_DIR"]
    for sub in ("plots", "figs", "points"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    geom, cl = build_centerline(cfg)
    s0 = transect_s0(cfg, geom, cl)
    to_utm = Transformer.from_crs("EPSG:4326", cfg["UTM_CRS"], always_xy=True)
    back = Transformer.from_crs(cfg["UTM_CRS"], "EPSG:4326", always_xy=True)
    if cfg["GAUGE_LONLAT"] is not None:
        gx, gy = to_utm.transform(*cfg["GAUGE_LONLAT"])
        sg, ng = cl.project(np.array([[gx, gy]]))
        gauge_s = float(sg[0] - s0)
        print(
            f"Gauge projected on the centerline: {gauge_s:.0f} m downstream of the transect ({abs(ng[0]):.0f} m off the line)"
        )
    else:
        gauge_s = float(cfg["GAUGE_DOWN_M"])
        print(f"Gauge assumed {gauge_s:.0f} m downstream of the transect")
    print(
        f"Centerline: {s0:.0f} m upstream / {cl.s[-1] - s0:.0f} m downstream of the transect available"
    )
    if cl.s[-1] - s0 < gauge_s:
        print(
            f"  WARNING: the centerline stops {gauge_s - (cl.s[-1] - s0):.0f} m short of the gauge - extend it; the analysis is cut there."
        )
        gauge_s = float(cl.s[-1] - s0)
    up = float(cfg["UP_M"])
    mm = (cl.s >= s0 - up - 50) & (cl.s <= s0 + gauge_s + 50)
    aoi_ll = shapely.ops.transform(
        back.transform, shapely.LineString(cl.xy[mm]).buffer(cfg["BUFFER_M"] + 50)
    )
    ctx = dict(
        cl=cl,
        s0=s0,
        aoi_ll=aoi_ll,
        to_utm=to_utm,
        up=up,
        down=gauge_s,
        excl=load_geom(cfg["EXCLUDE_POLYGON_SHP"], cfg["UTM_CRS"]),
        keep_poly=load_geom(cfg["KEEP_POLYGON_SHP"], cfg["UTM_CRS"]),
    )
    edges_by_bin = {bm: np.arange(-up, gauge_s + bm, bm) for bm in cfg["BIN_SIZES"]}
    reaches = resolve_reaches(cfg, gauge_s)
    print(
        "Variants: loose (water class only), tight (protocol funnel)"
        + (f", adaptive (tight inside s in {cfg['CLIFF_ZONE_M']})" if cfg["CLIFF_ZONE_M"] else "")
    )

    files = unzip_all(cfg["NC_DIR"], out)
    print(f"\n{len(files)} PIXC files\n")
    rng = np.random.default_rng(0)
    frows, prof, loc, rea, ret = [], [], [], [], []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            base, pack = prepare_pixels(f, cfg, ctx)
        except Exception as e:
            base, pack = (
                dict(
                    file=os.path.basename(f), time_utc=stamp_from_name(name), status=f"error: {e}"
                ),
                None,
            )
        frows.append(base)
        if pack is None:
            print(f"  {name[-52:]}: {base.get('status')}")
            continue
        p, l, r, t, store = analyze_pack(base, pack, cfg, edges_by_bin, reaches, rng)
        prof += p
        loc += l
        rea += r
        ret += t
        if cfg["SAVE_POINTS"]:
            gpd.GeoDataFrame(
                pack["df"].assign(
                    wse_true=pack["wse"],
                    s_m=pack["s"],
                    n_m=pack["n"],
                    is_loose=pack["loose"],
                    is_tight=pack["tight"],
                    tight_fail_step=pack["fail"],
                )[pack["loose"]],
                geometry=gpd.points_from_xy(pack["x"][pack["loose"]], pack["y"][pack["loose"]]),
                crs=cfg["UTM_CRS"],
            ).to_file(os.path.join(out, "points", name + "_loose.gpkg"), driver="GPKG")
        if cfg["SAVE_PLOTS"]:
            plot_pass(
                os.path.join(out, "plots", name + ".png"),
                pack,
                base,
                store,
                [x for x in r if x["bin_m"] == cfg["PRIMARY_BIN_M"]],
                gauge_s,
                cfg,
            )
        g = {
            (x["variant"], x["reach"]): x.get("wss_ols", np.nan)
            for x in r
            if x["bin_m"] == cfg["PRIMARY_BIN_M"]
        }
        fm = lambda v: (f"{1000 * v:.3f}" if np.isfinite(v) else "-")
        print(
            f"  {name[-52:]}: loose px={base['n_loose']} tight px={base['n_tight']}  transect->gauge slope (m/km) loose={fm(g.get(('loose', 'transect_to_gauge'), np.nan))} tight={fm(g.get(('tight', 'transect_to_gauge'), np.nan))}"
        )

    files_df = add_pass_info(pd.DataFrame(frows), cfg)
    files_df.to_csv(os.path.join(out, "files_status.csv"), index=False)
    if not rea:
        print("No file produced any bins - check the centerline / window.")
        return
    pf = files_df.set_index("file")["primary_file"]
    prof_df, loc_df, rea_df, ret_df = (
        pd.DataFrame(prof),
        pd.DataFrame(loc),
        pd.DataFrame(rea),
        pd.DataFrame(ret),
    )
    for d in (prof_df, loc_df, rea_df, ret_df):
        d["primary_file"] = d["file"].map(pf)
    rea_df["season"] = season_of(rea_df["time_utc"], cfg)
    prof_df.to_csv(os.path.join(out, "profile_bins_by_pass.csv"), index=False, float_format="%.8g")
    loc_df.to_csv(os.path.join(out, "local_slopes_by_bin.csv"), index=False, float_format="%.8g")
    rea_df.to_csv(os.path.join(out, "reach_slopes_by_pass.csv"), index=False, float_format="%.8g")
    ret_df.to_csv(
        os.path.join(out, "filter_retention_by_pass_and_distance.csv"),
        index=False,
        float_format="%.8g",
    )
    rt = retention_tables(ret_df, cfg)
    rt.to_csv(
        os.path.join(out, "filter_retention_by_distance.csv"), index=False, float_format="%.6g"
    )
    rc = reliable_counts(rea_df, cfg)
    rc.to_csv(os.path.join(out, "reliable_counts.csv"), index=False)
    cmp_ = compare_variants(rea_df, cfg)
    cmp_.to_csv(
        os.path.join(out, "loose_vs_tight_comparison.csv"), index=False, float_format="%.4g"
    )

    fd = os.path.join(out, "figs")
    fig_retention(rt, gauge_s, os.path.join(fd, "fig1_filter_retention_and_cliff_bias.png"))
    fig_local_patterns(
        loc_df, files_df, gauge_s, cfg, os.path.join(fd, "fig2_local_slope_vs_distance.png")
    )
    fig_profiles(prof_df, gauge_s, cfg, os.path.join(fd, "fig3_profiles_by_season.png"))
    fig_loose_vs_tight(rea_df, cfg, os.path.join(fd, "fig4_loose_vs_tight_reach_slope.png"))
    fig_reliable(rc, cfg, os.path.join(fd, "fig5_reliable_counts.png"))

    pd.set_option("display.width", 200)
    print(
        "\n"
        + "=" * 90
        + "\nLOOSE vs TIGHT (primary bin, representative file of each pass)\n"
        + "=" * 90
    )
    show = rc[(rc["season"] == "ALL") & (rc["bin_m"] == cfg["PRIMARY_BIN_M"])][
        [
            "variant",
            "reach",
            "passes",
            "slope_computed",
            "reliable",
            "median_ci_half_width_m_per_km",
        ]
    ]
    print(show.to_string(index=False))
    print("\n" + cmp_[cmp_["bin_m"] == cfg["PRIMARY_BIN_M"]].round(3).to_string(index=False))
    print(f"\nAll tables and figures: {out}")


if __name__ == "__main__":
    run()
