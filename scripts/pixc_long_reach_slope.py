"""
SWOT PIXC (.nc)  ->  water-surface slope over a LONG reach:  1 km upstream of the transect  ...  ~3 km downstream, down to the gauge
==================================================================================================================================
Why: the 1 km + 1 km window gives only 43 reliable slopes out of 200 passes. A longer lever arm (up to ~4 km) lowers the slope
uncertainty, so more passes should become usable, and the reach now ends at the gauge, so the same reach can be used for the
energy / mass balance and for a seasonal Manning n.

What this script does (it REUSES pixc_main_channel_slope.py - keep both files in the same folder):
  1. reads every PIXC file ONCE and applies exactly the same pixel funnel as before (water class, bright land, layover, 4 corrections,
     WSE window, artifact mode ...), but over the whole strip  UP_M upstream ... gauge downstream
  2. fits the plane  WSE = a + b*s + c*n  (s along the river, n across) for SEVERAL nested windows from the SAME pixels:
        A_1up_1down          the window you already used (baseline, for a like-for-like comparison)
        B_1up_2down          1 km up, 2 km down
        C_1up_gauge          1 km up ... gauge   <- main long-reach slope
        D_transect_to_gauge  transect ... gauge  (energy slope between the two stations)
        E_below_2km_to_gauge the stretch downstream of the old window only (independent of it)
  3. 95 % CI by block bootstrap (50 m blocks), same reliability rules as before, plus a STRICT rule: the CI must exclude zero
  4. LOCAL slopes: the same fit in sliding 1 km segments (step 500 m) from 1 km upstream to the gauge  ->  "slope curve" along the river,
     and a check whether the slope is uniform between transect and gauge
  5. WSE profile (50 m bin medians) for every pass, the WSE drop transect -> gauge, curvature of the profile
  6. figures: reliable dates by window and season, one slope-curve figure per pass, overlays of all profiles by season,
     local slope vs distance by season, baseline vs long-reach slope

Outputs (OUT_DIR):
  slope_for_manning.csv            one row per pass: the main long-reach slope (+CI, reliable flags), WSE at transect and at gauge, drop, baseline 2 km slope
  slope_all_windows_by_file.csv    one row per file and window (everything)
  reliable_gain_by_window_season.csv   how many passes are reliable with each window (the key table)
  local_slopes_by_pass.csv         sliding-segment slopes (the slope curve)
  profile_bins_by_pass.csv         50 m bin medians of WSE vs s for every pass
  points/<file>_filtered.gpkg      filtered pixels (needed later for the bin / linear-quadratic-log profile tests)
  figs/ , plots/

Needs: numpy pandas geopandas shapely>=2 scipy xarray netCDF4 pyproj matplotlib
Run:   python pixc_long_reach_slope.py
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

# re-use the proven pieces of the 2 km script (same filters, same reliability rules)
from pixc_main_channel_slope import (
    CONFIG as BASE_CONFIG,
    add_reliability,
    build_centerline,
    load_geom,
    one_row_per_pass,
    prepare_file,
    stamp_from_name,
    transect_s0,
    ts_slope,
    unzip_all,
    window_cfg,
)

warnings.filterwarnings("ignore")

# 0. SETTINGS  (edit this block only)
CONFIG = dict(BASE_CONFIG)
DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

CONFIG.update(
    # inputs (same files as before, except the centerline: it must now reach the gauge)
    NC_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "zips"),
    TRANSECT_SHP=os.path.join(DATA_DIR, "psscenes_and_swot", "ADCP_shp", "verticals_transect.shp"),
    CENTERLINE_SHP=os.path.join(
        DATA_DIR, "psscenes_and_swot", "aoi", "Centreline_3km_utm.shp"
    ),  # MAIN channel: >= 1 km above the transect AND down to the gauge (+ 100 m)
    OUT_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "wss_long_reach"),
    UTM_CRS="EPSG:32645",
    REVERSE_CENTERLINE=False,  # True if the line is drawn upstream (s must increase downstream)
    # where is the gauge?
    GAUGE_LONLAT=None,  # (lon, lat) of the gauge, e.g. (84.40, 27.70). It is projected on the centerline -> distance downstream.
    GAUGE_DOWN_M=3000.0,  # used when GAUGE_LONLAT is None: distance from the transect to the gauge along the river (m)
    # ---- windows: (tag, metres upstream of the transect, metres downstream; "gauge" = down to the gauge). up < 0 = start downstream of the transect
    WINDOWS=[
        ("A_1up_1down", 1000.0, 1000.0),
        ("B_1up_2down", 1000.0, 2000.0),
        ("C_1up_gauge", 1000.0, "gauge"),
        ("D_transect_to_gauge", 0.0, "gauge"),
        ("E_below_2km_to_gauge", -1000.0, "gauge"),
    ],
    MAIN_WINDOW="C_1up_gauge",  # the one written to slope_for_manning.csv
    BASELINE_WINDOW="A_1up_1down",
    # sliding segments = the slope curve along the river
    SEG_LEN_M=1000.0,
    SEG_STEP_M=500.0,
    N_BOOT_SEG=150,
    # reliability
    STRICT_CI_EXCLUDES_ZERO=True,  # 'reliable_strict' = reliable AND the 95 % CI does not include zero
    # tributary / confluence between transect and gauge? drop it here (see pixc_main_channel_slope.py)
    EXCLUDE_POLYGON_SHP=None,
    EXCLUDE_S_RANGES_M=[],
    KEEP_POLYGON_SHP=None,
    # output
    SAVE_POINTS=True,  # keep the filtered pixels (needed for the bin-median / profile-shape tests)
    SAVE_PLOTS=True,  # one slope-curve figure per pass
    OVERLAY_ONLY_RELIABLE=True,  # overlay figures show only reliable passes (the rest are faint)
)

SEASON_COLORS = {
    "monsoon (Jun-Sep)": "tab:blue",
    "post-monsoon (Oct-Nov)": "tab:orange",
    "dry (Dec-May)": "tab:red",
}


# 1. FITTING (plane fit + fast block bootstrap), generalised to any window [lo, hi] along s
def _design(sc, n):
    return np.column_stack([np.ones_like(sc), sc, n])


def boot_slope_ci(sc, n, w, lo, hi, bin_m, nboot, rng):
    """95 % CI of the plane-fit slope. Pixels in one 50 m block are correlated, so whole blocks are resampled.
    Uses per-block sufficient statistics (X'X, X'y), so 300 resamples cost milliseconds."""
    mid = 0.5 * (lo + hi)
    edges = np.arange(lo, hi + bin_m, bin_m)
    idx = np.digitize(sc + mid, edges) - 1
    X = _design(sc, n)
    xtx, xty = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() >= 5:
            xtx.append(X[m].T @ X[m])
            xty.append(X[m].T @ w[m])
    if len(xtx) < 4:
        return np.nan, np.nan
    xtx, xty = np.array(xtx), np.array(xty)
    B = len(xtx)
    counts = np.stack(
        [np.bincount(rng.integers(0, B, B), minlength=B) for _ in range(nboot)]
    ).astype(float)
    A = (counts @ xtx.reshape(B, 9)).reshape(nboot, 3, 3)
    y = counts @ xty
    out = np.full(nboot, np.nan)
    for k in range(nboot):
        try:
            out[k] = np.linalg.solve(A[k], y[k])[1]
        except np.linalg.LinAlgError:
            pass
    if np.isfinite(out).sum() < 10:
        return np.nan, np.nan
    lo_b, hi_b = np.nanpercentile(out, [2.5, 97.5])
    return -hi_b, -lo_b  # wss = -b


def bin_medians(s, w, lo, hi, bin_m, min_pts):
    edges = np.arange(lo, hi + bin_m, bin_m)
    idx = np.digitize(s, edges) - 1
    rows = [
        (np.median(s[idx == b]), np.median(w[idx == b]), int((idx == b).sum()))
        for b in range(len(edges) - 1)
        if (idx == b).sum() >= min_pts
    ]
    return np.array(rows) if rows else np.empty((0, 3))


def fit_window(pack, lo, hi, gauge_s, cw, rng, nboot):
    """Slope and diagnostics for the pixels with lo <= s <= hi. s is measured from the transect (+ downstream)."""
    s, n, w, ct = pack["s"], pack["n"], pack["wse"], pack["ct"]
    m = (s >= lo) & (s <= hi)
    r = dict(n_used=int(m.sum()))
    if m.sum() < cw["MIN_POINTS_WINDOW"]:
        r["status"] = "too_few_in_window"
        return r
    s, n, w = s[m], n[m], w[m]
    ct = ct[m] if ct is not None else None
    r["s_span_m"] = float(s.max() - s.min())
    if r["s_span_m"] < cw["MIN_S_SPAN_M"]:
        r["status"] = "too_few_points_or_short_span"
        return r
    mid = 0.5 * (lo + hi)
    sc = s - mid
    beta, *_ = np.linalg.lstsq(_design(sc, n), w, rcond=None)
    b = beta[1]
    r.update(
        wss_raw=-b,
        cross_channel_slope=beta[2],
        wse_at_transect=float(beta[0] - b * mid),
        wse_at_gauge=float(beta[0] + b * (gauge_s - mid)),
    )
    r["wss_raw_ci_lo"], r["wss_raw_ci_hi"] = boot_slope_ci(
        sc, n, w, lo, hi, cw["BIN_M"], nboot, rng
    )
    res = w - _design(sc, n) @ beta
    r["resid_std_m"] = float(np.std(res))
    r["resid_mad_m"] = float(1.4826 * np.median(np.abs(res - np.median(res))))
    r["n_per_100m"] = float(len(s) / ((hi - lo) / 100.0))
    bq, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(sc), sc, sc**2, n]), w, rcond=None)
    r["wss_quadratic_at_mid"] = -bq[1]
    r["wss_curvature_per_km"] = (
        -2 * bq[2] * 1000.0
    )  # change of slope (m/m) per km along the river; + = slope grows downstream
    if ct is not None and np.isfinite(ct).all() and np.std(ct) > 1.0:
        b4, *_ = np.linalg.lstsq(np.column_stack([_design(sc, n), ct - ct.mean()]), w, rcond=None)
        r["wss_raw_with_crosstrack"] = -b4[1]
        r["corr_s_crosstrack"] = float(np.corrcoef(s, ct)[0, 1])
    bins = bin_medians(s, w, lo, hi, cw["BIN_M"], cw["MIN_PTS_PER_BIN"])
    r["n_bins"] = len(bins)
    if len(bins) >= cw["MIN_BINS"]:
        r["wss_theilsen_bins"] = -ts_slope(bins[:, 0], bins[:, 1])
        for tag, mm in (("upper_half", bins[:, 0] < mid), ("lower_half", bins[:, 0] >= mid)):
            if mm.sum() >= 4:
                r[f"wss_{tag}"] = -ts_slope(bins[mm, 0], bins[mm, 1])
        su, sd = r.get("wss_upper_half"), r.get("wss_lower_half")
        r["flag_nonuniform"] = bool(
            su is not None and sd is not None and abs(su - sd) > 0.5 * abs(r["wss_raw"])
        )
    r["wss_negative"] = bool(r["wss_raw"] < 0)
    r["status"] = "ok"
    return r


def local_slopes(pack, lo_all, hi_all, seg_len, seg_step, cw, rng, nboot):
    """Slope in sliding segments = the slope curve along the river."""
    rows = []
    s, n, w = pack["s"], pack["n"], pack["wse"]
    a = lo_all
    while a + seg_len <= hi_all + 1e-6:
        b_ = a + seg_len
        m = (s >= a) & (s <= b_)
        if (
            m.sum() >= max(20, 0.04 * seg_len * cw["BUFFER_M"] / 300.0)
            and np.ptp(s[m]) >= 0.5 * seg_len
        ):
            mid = 0.5 * (a + b_)
            sc = s[m] - mid
            beta, *_ = np.linalg.lstsq(_design(sc, n[m]), w[m], rcond=None)
            clo, chi = boot_slope_ci(sc, n[m], w[m], a, b_, cw["BIN_M"], nboot, rng)
            rows.append(
                dict(
                    seg_lo_m=a,
                    seg_hi_m=b_,
                    seg_mid_m=mid,
                    n_pts=int(m.sum()),
                    wss=-beta[1],
                    ci_lo=clo,
                    ci_hi=chi,
                )
            )
        a += seg_step
    return rows


# 2. ONE FILE
BASE_KEEP = [
    "file",
    "time_utc",
    "status",
    "n_aoi_all",
    "n_strip_all",
    "f_water_class",
    "f_quality_flags",
    "geoid_mean_m",
    "wse_peak_m",
    "artifact_bimodal",
]


def analyze_pack(base, pack, windows, wcfgs, gauge_s, seg_range, cfg, rng, point_dir=None):
    """Returns (window rows, local-slope rows, profile rows) for one file."""
    b0 = {k: base.get(k) for k in BASE_KEEP if k in base}
    win_rows, seg_rows, prof_rows = [], [], []
    for tag, lo, hi in windows:
        if pack is None:
            win_rows.append(dict(b0, window=tag, lo_m=lo, hi_m=hi))
            continue
        r = fit_window(pack, lo, hi, gauge_s, wcfgs[tag], rng, cfg["N_BOOT"])
        win_rows.append(dict(b0, window=tag, lo_m=lo, hi_m=hi, **r))
    if pack is not None:
        cwm = wcfgs[cfg["MAIN_WINDOW"]]
        for r in local_slopes(
            pack,
            seg_range[0],
            seg_range[1],
            cfg["SEG_LEN_M"],
            cfg["SEG_STEP_M"],
            cwm,
            rng,
            cfg["N_BOOT_SEG"],
        ):
            seg_rows.append(dict(file=b0["file"], time_utc=b0["time_utc"], **r))
        lo_all, hi_all = seg_range
        bins = bin_medians(
            pack["s"], pack["wse"], lo_all, hi_all, cwm["BIN_M"], cwm["MIN_PTS_PER_BIN"]
        )
        for sb, wb, nb in bins:
            prof_rows.append(
                dict(file=b0["file"], time_utc=b0["time_utc"], s_m=sb, wse_median_m=wb, n_pix=nb)
            )
        if cfg["SAVE_POINTS"] and point_dir:
            name = os.path.splitext(b0["file"])[0]
            df = pack["df"].copy()
            gpd.GeoDataFrame(
                df.assign(wse_true=pack["wse"], s_m=pack["s"], n_m=pack["n"]),
                geometry=gpd.points_from_xy(pack["x"], pack["y"]),
                crs=cfg["UTM_CRS"],
            ).to_file(os.path.join(point_dir, name + "_filtered.gpkg"), driver="GPKG")
    return win_rows, seg_rows, prof_rows


# 3. TABLES
def season_of(ts, cfg):
    m2s = {m: k for k, v in cfg["SEASONS"].items() for m in v}
    return ts.dt.month.map(m2s)


def finalize_tables(win_df, wcfgs, cfg):
    """add_reliability per window (same rules as the 2 km script) + the strict rule."""
    parts = []
    for tag, g in win_df.groupby("window", sort=False):
        g = g.sort_values("time_utc").reset_index(drop=True)
        g = add_reliability(g, wcfgs[tag])
        lo, hi = g["wss_raw_ci_lo"], g["wss_raw_ci_hi"]
        g["ci_excludes_zero"] = ((lo > 0) | (hi < 0)).fillna(False)
        g["reliable_strict"] = g["reliable"].eq(True) & g["ci_excludes_zero"]
        g["ci_half_width"] = (hi - lo) / 2
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["season"] = season_of(out["time_utc"], cfg)
    return out


def reliable_gain_table(allw, cfg):
    """per window: distinct passes, slope computed, reliable, strict-reliable - by season and total."""
    rows = []
    for tag, g in allw.groupby("window", sort=False):
        P = one_row_per_pass(g, cfg)
        P["season"] = season_of(P["time_utc"], cfg)
        for sname in list(cfg["SEASONS"].keys()) + ["ALL"]:
            q = P if sname == "ALL" else P[P["season"] == sname]
            rows.append(
                dict(
                    window=tag,
                    season=sname,
                    passes=len(q),
                    slope_computed=int(q["wss_raw"].notna().sum()),
                    reliable=int(q["reliable"].eq(True).sum()),
                    reliable_strict=int(q["reliable_strict"].eq(True).sum()),
                    median_ci_half_width_m_per_km=(
                        1000 * float(q["ci_half_width"].median())
                        if q["ci_half_width"].notna().any()
                        else np.nan
                    ),
                )
            )
    return pd.DataFrame(rows)


def build_manning_table(allw, cfg):
    """One row per pass: the main long-reach slope next to the 2 km baseline. This is the file for the discharge / n step."""
    main = one_row_per_pass(allw[allw["window"] == cfg["MAIN_WINDOW"]], cfg)
    base = one_row_per_pass(allw[allw["window"] == cfg["BASELINE_WINDOW"]], cfg)
    d = pd.DataFrame(
        {
            "date_utc": main["time_utc"].dt.strftime("%Y-%m-%d"),
            "time_utc": main["time_utc"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "season": main["season"],
            "wss_long_m_per_m": main["wss_raw"],
            "wss_long_ci_lo": main["wss_raw_ci_lo"],
            "wss_long_ci_hi": main["wss_raw_ci_hi"],
            "wss_long_reliable": main["reliable"],
            "wss_long_reliable_strict": main["reliable_strict"],
            "wss_long_reasons": main["reliability_reasons"],
            "wss_long_weight": main["wss_weight"],
            "n_points_long": main["n_used"],
            "s_span_long_m": main["s_span_m"],
            "wss_theilsen_bins": main.get("wss_theilsen_bins"),
            "wss_upper_half": main.get("wss_upper_half"),
            "wss_lower_half": main.get("wss_lower_half"),
            "flag_nonuniform": main.get("flag_nonuniform"),
            "wss_curvature_per_km": main.get("wss_curvature_per_km"),
            "wse_at_transect_m": main["wse_at_transect"],
            "wse_at_gauge_m": main["wse_at_gauge"],
            "wse_drop_transect_to_gauge_m": main["wse_at_transect"] - main["wse_at_gauge"],
            "geoid_mean_m": main["geoid_mean_m"],
            "wse_profile_datum_at_transect_m": main["wse_at_transect"] + main["geoid_mean_m"],
            "wse_profile_datum_at_gauge_m": main["wse_at_gauge"] + main["geoid_mean_m"],
            "resid_mad_m": main["resid_mad_m"],
            "file": main["file"],
        }
    )
    b = base.set_index("file")
    d["wss_2km_m_per_m"] = d["file"].map(b["wss_raw"])
    d["wss_2km_reliable"] = d["file"].map(b["reliable"])
    d["wss_2km_ci_lo"] = d["file"].map(b["wss_raw_ci_lo"])
    d["wss_2km_ci_hi"] = d["file"].map(b["wss_raw_ci_hi"])
    return d


# 4. FIGURES
def fig_gain(gain, cfg, path):
    seas = list(cfg["SEASONS"].keys()) + ["ALL"]
    tags = list(dict.fromkeys(gain["window"]))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), sharey=False)
    w = 0.8 / len(tags)
    for k, (col, ttl) in enumerate(
        (
            ("reliable", "reliable (same rules as the 2 km run)"),
            ("reliable_strict", "strict: reliable AND CI excludes zero"),
        )
    ):
        for i, t in enumerate(tags):
            g = gain[gain["window"] == t].set_index("season").reindex(seas)
            ax[k].bar(np.arange(len(seas)) + (i - (len(tags) - 1) / 2) * w, g[col], w, label=t)
        ax[k].set_xticks(range(len(seas)))
        ax[k].set_xticklabels([s.split(" (")[0] if s != "ALL" else "ALL" for s in seas])
        ax[k].set_ylabel("passes")
        ax[k].set_title(ttl)
        ax[k].grid(alpha=0.3, axis="y")
    ax[0].legend(fontsize=7)
    fig.suptitle("Does a longer reach give more usable slopes?", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_pass(path, pack_like, mrow, seg, bins, gauge_s, cfg):
    """the 'slope curve' of the sketch for ONE pass: WSE vs distance with transect, gauge, fit, bins, + local slopes below."""
    s, n, w = pack_like["s"], pack_like["n"], pack_like["wse"]
    fig, ax = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1])
    )
    sc = ax[0].scatter(s, w, c=n, s=3, cmap="coolwarm", alpha=0.45)
    plt.colorbar(sc, ax=ax[0], label="across-river offset n (m)", shrink=0.8, pad=0.01)
    if len(bins):
        ax[0].plot(bins[:, 0], bins[:, 1], "ko-", ms=4, lw=0.8, label="50 m bin medians")
    if np.isfinite(mrow.get("wss_raw", np.nan)):
        xs = np.array([mrow["lo_m"], mrow["hi_m"]])
        ax[0].plot(
            xs,
            mrow["wse_at_transect"] - mrow["wss_raw"] * xs,
            "g-",
            lw=3,
            label=f"long-reach fit  S = {1000 * mrow['wss_raw']:.3f} m/km  [{1000 * mrow['wss_raw_ci_lo']:.3f}, {1000 * mrow['wss_raw_ci_hi']:.3f}]",
        )
    ax[0].axvline(0, color="k", lw=2)
    ax[0].text(0, ax[0].get_ylim()[1], " transect", va="top", fontsize=9)
    ax[0].axvline(gauge_s, color="purple", lw=2)
    ax[0].text(
        gauge_s, ax[0].get_ylim()[1], " gauge", va="top", ha="right", fontsize=9, color="purple"
    )
    ax[0].set_ylabel("true WSE (m)")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title(
        f"{os.path.basename(str(mrow.get('file', '')))[-60:]}   reliable={mrow.get('reliable')}  strict={mrow.get('reliable_strict')}",
        fontsize=9,
    )
    if len(seg):
        mid = seg["seg_mid_m"].to_numpy()
        ax[1].errorbar(
            mid,
            1000 * seg["wss"],
            yerr=[1000 * (seg["wss"] - seg["ci_lo"]), 1000 * (seg["ci_hi"] - seg["wss"])],
            fmt="o",
            color="tab:blue",
            capsize=3,
            label=f"{cfg['SEG_LEN_M']:.0f} m segments",
        )
        if np.isfinite(mrow.get("wss_raw", np.nan)):
            ax[1].axhline(1000 * mrow["wss_raw"], color="g", lw=2, label="long-reach mean")
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].axvline(0, color="k", lw=2)
    ax[1].axvline(gauge_s, color="purple", lw=2)
    ax[1].set_xlabel("s along the river (m, + downstream of the transect)")
    ax[1].set_ylabel("local slope (m/km)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_overlay(prof, manning, gauge_s, cfg, path):
    """all profiles, relative to the WSE at the transect, one panel per season (the multi-curve sketch)."""
    seas = list(cfg["SEASONS"].keys())
    fig, ax = plt.subplots(1, len(seas), figsize=(5.2 * len(seas), 4.8), sharey=True)
    ax = np.atleast_1d(ax)
    m = manning.set_index("file")
    for a, sname in zip(ax, seas):
        files = m.index[m["season"] == sname]
        curves = []
        for f in files:
            p = prof[prof["file"] == f].sort_values("s_m")
            if len(p) < 8 or not np.isfinite(m.at[f, "wse_at_transect_m"]):
                continue
            rel = p["wse_median_m"].to_numpy() - m.at[f, "wse_at_transect_m"]
            ok = (
                bool(m.at[f, "wss_long_reliable"])
                if not isinstance(m.at[f, "wss_long_reliable"], float)
                else False
            )
            if cfg["OVERLAY_ONLY_RELIABLE"] and not ok:
                a.plot(p["s_m"], rel, "-", color="lightgray", lw=0.7, zorder=1)
                continue
            a.plot(
                p["s_m"], rel, "-", color=SEASON_COLORS.get(sname, "k"), lw=1, alpha=0.7, zorder=2
            )
            curves.append((p["s_m"].to_numpy(), rel))
        if curves:
            grid = np.arange(-cfg["UP_M"], gauge_s + 1, 100.0)
            stack = np.array([np.interp(grid, x, y, left=np.nan, right=np.nan) for x, y in curves])
            a.plot(
                grid,
                np.nanmedian(stack, axis=0),
                "k-",
                lw=3,
                label=f"median of {len(curves)} reliable passes",
                zorder=3,
            )
            a.legend(fontsize=8)
        a.axvline(0, color="k", lw=1.5)
        a.axvline(gauge_s, color="purple", lw=1.5)
        a.set_title(sname)
        a.set_xlabel("s (m, + downstream)")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("WSE relative to the fitted WSE at the transect (m)")
    fig.suptitle(
        "Water-surface profiles from the transect (black line) to the gauge (purple); grey = not reliable",
        y=1.0,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_local_by_season(seg, manning, gauge_s, cfg, path):
    seas = list(cfg["SEASONS"].keys())
    m = manning.set_index("file")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for sname in seas:
        files = m.index[(m["season"] == sname) & (m["wss_long_reliable"].eq(True))]
        g = seg[seg["file"].isin(files)]
        if g.empty:
            continue
        q = g.groupby("seg_mid_m")["wss"].quantile([0.25, 0.5, 0.75]).unstack() * 1000
        ax.plot(
            q.index,
            q[0.5],
            "-o",
            color=SEASON_COLORS.get(sname, "k"),
            label=f"{sname}: median of {len(files)} reliable passes",
        )
        ax.fill_between(q.index, q[0.25], q[0.75], color=SEASON_COLORS.get(sname, "k"), alpha=0.18)
    ax.axvline(0, color="k", lw=1.5)
    ax.axvline(gauge_s, color="purple", lw=1.5)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("segment centre s (m, + downstream of the transect)")
    ax.set_ylabel(f"local slope in {cfg['SEG_LEN_M']:.0f} m segments (m/km)")
    ax.set_title(
        "Is the slope uniform between the transect and the gauge? (band = inter-quartile range)"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_base_vs_long(manning, cfg, path):
    d = manning.dropna(subset=["wss_2km_m_per_m", "wss_long_m_per_m"])
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    for sname, c in SEASON_COLORS.items():
        g = d[d["season"] == sname]
        ax.errorbar(
            1000 * g["wss_2km_m_per_m"],
            1000 * g["wss_long_m_per_m"],
            yerr=[
                1000 * (g["wss_long_m_per_m"] - g["wss_long_ci_lo"]).clip(lower=0),
                1000 * (g["wss_long_ci_hi"] - g["wss_long_m_per_m"]).clip(lower=0),
            ],
            fmt="o",
            ms=4,
            lw=0.6,
            color=c,
            alpha=0.7,
            label=sname,
        )
    lim = [
        min(0, 1000 * d[["wss_2km_m_per_m", "wss_long_m_per_m"]].min().min()),
        1000 * d[["wss_2km_m_per_m", "wss_long_m_per_m"]].max().max(),
    ]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("baseline 1+1 km slope (m/km)")
    ax.set_ylabel("long-reach slope (m/km)")
    ax.set_title("Same passes, two windows")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# 5. MAIN
def resolve_windows(cfg, gauge_down):
    out = []
    for tag, up, down in cfg["WINDOWS"]:
        dn = gauge_down if down == "gauge" else float(down)
        lo, hi = -float(up), min(dn, gauge_down)
        if hi - lo >= 500:
            out.append((tag, lo, hi))
        else:
            print(
                f"  window {tag} skipped (shorter than 500 m with the gauge at {gauge_down:.0f} m)"
            )
    return out


def run(cfg=CONFIG):
    out = cfg["OUT_DIR"]
    for sub in ("points", "plots", "figs"):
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
            f"Gauge projected on the centerline: {gauge_s:.0f} m downstream of the transect (gauge is {abs(ng[0]):.0f} m off the line)"
        )
        if abs(ng[0]) > 200:
            print(
                "  WARNING: the gauge is >200 m from the centerline - check GAUGE_LONLAT / the centerline."
            )
    else:
        gauge_s = float(cfg["GAUGE_DOWN_M"])
        print(f"Gauge assumed {gauge_s:.0f} m downstream of the transect (GAUGE_DOWN_M)")
    avail_up, avail_dn = s0, cl.s[-1] - s0
    print(
        f"Centerline: {avail_up:.0f} m upstream / {avail_dn:.0f} m downstream of the transect available"
    )
    if avail_dn < gauge_s:
        print(
            f"  WARNING: the centerline stops {gauge_s - avail_dn:.0f} m short of the gauge - extend it along the MAIN channel; the long windows are cut there."
        )
        gauge_eff = float(avail_dn)
    else:
        gauge_eff = gauge_s
    windows = resolve_windows(cfg, gauge_eff)
    max_up = max(-lo for _, lo, _ in windows)
    max_up = max(max_up, cfg["SEG_LEN_M"])
    max_down = max(hi for _, _, hi in windows)
    seg_range = (-min(max_up, 1000.0), max_down)
    wcfgs = {tag: window_cfg(cfg, -lo, hi) for tag, lo, hi in windows}
    for tag, lo, hi in windows:
        c = wcfgs[tag]
        print(
            f"  {tag:<22s} s in [{lo:+.0f}, {hi:+.0f}] m: fit needs >= {c['MIN_POINTS_WINDOW']:.0f} px; reliable needs >= {c['REL_MIN_POINTS']:.0f} px and span >= {c['REL_MIN_SPAN_M']:.0f} m"
        )

    mm = (cl.s >= s0 - max_up - 50) & (cl.s <= s0 + max_down + 50)
    aoi_ll = shapely.ops.transform(
        back.transform, shapely.LineString(cl.xy[mm]).buffer(cfg["BUFFER_M"] + 50)
    )
    ctx = dict(
        cl=cl,
        s0=s0,
        aoi_ll=aoi_ll,
        to_utm=to_utm,
        max_up=max_up,
        max_down=max_down,
        t_xy=(np.array([]), np.array([])),
        excl=load_geom(cfg["EXCLUDE_POLYGON_SHP"], cfg["UTM_CRS"]),
        keep_poly=load_geom(cfg["KEEP_POLYGON_SHP"], cfg["UTM_CRS"]),
    )

    files = unzip_all(cfg["NC_DIR"], out)
    print(f"\n{len(files)} PIXC files\n")
    rng = np.random.default_rng(0)
    win_rows, seg_rows, prof_rows, keep_packs = [], [], [], {}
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
        base["file"] = os.path.basename(f)
        wr, sr, pr = analyze_pack(
            base, pack, windows, wcfgs, gauge_eff, seg_range, cfg, rng, os.path.join(out, "points")
        )
        win_rows += wr
        seg_rows += sr
        prof_rows += pr
        if pack is not None and cfg["SAVE_PLOTS"]:
            keep_packs[base["file"]] = dict(s=pack["s"], n=pack["n"], wse=pack["wse"])
        mw = next((r for r in wr if r["window"] == cfg["MAIN_WINDOW"]), {})
        bw = next((r for r in wr if r["window"] == cfg["BASELINE_WINDOW"]), {})
        f_ = lambda r: (
            f"{1000 * r['wss_raw']:.3f}" if np.isfinite(r.get("wss_raw", np.nan)) else "-"
        )
        print(
            f"  {name[-52:]}: water={base.get('f_water_class', '-')} usable={base.get('f_quality_flags', '-')}  2km={f_(bw)} m/km  long={f_(mw)} m/km"
        )

    win_df = pd.DataFrame(win_rows)
    allw = finalize_tables(win_df, wcfgs, cfg)
    allw.to_csv(
        os.path.join(out, "slope_all_windows_by_file.csv"), index=False, float_format="%.8g"
    )
    gain = reliable_gain_table(allw, cfg)
    gain.to_csv(os.path.join(out, "reliable_gain_by_window_season.csv"), index=False)
    manning = build_manning_table(allw, cfg)
    manning.to_csv(os.path.join(out, "slope_for_manning.csv"), index=False, float_format="%.8g")
    seg = pd.DataFrame(seg_rows)
    prof = pd.DataFrame(prof_rows)
    seg.to_csv(os.path.join(out, "local_slopes_by_pass.csv"), index=False, float_format="%.8g")
    prof.to_csv(os.path.join(out, "profile_bins_by_pass.csv"), index=False, float_format="%.8g")

    fd = os.path.join(out, "figs")
    fig_gain(gain, cfg, os.path.join(fd, "fig1_reliable_by_window.png"))
    if len(prof):
        fig_overlay(prof, manning, gauge_eff, cfg, os.path.join(fd, "fig2_profiles_by_season.png"))
    if len(seg):
        fig_local_by_season(
            seg, manning, gauge_eff, cfg, os.path.join(fd, "fig3_local_slope_by_season.png")
        )
    fig_base_vs_long(manning, cfg, os.path.join(fd, "fig4_baseline_vs_long.png"))
    if cfg["SAVE_PLOTS"]:
        mw_rows = allw[allw["window"] == cfg["MAIN_WINDOW"]]
        for _, r in mw_rows.iterrows():
            f = r["file"]
            if f in keep_packs and np.isfinite(r.get("wss_raw", np.nan)):
                p = prof[prof["file"] == f].sort_values("s_m")
                fig_pass(
                    os.path.join(out, "plots", os.path.splitext(f)[0] + ".png"),
                    keep_packs[f],
                    r.to_dict(),
                    seg[seg["file"] == f] if len(seg) else seg,
                    p[["s_m", "wse_median_m"]].to_numpy(),
                    gauge_eff,
                    cfg,
                )

    print("\n" + "=" * 78 + "\nRELIABLE PASSES BY WINDOW (ALL seasons)\n" + "=" * 78)
    print(
        gain[gain["season"] == "ALL"][
            [
                "window",
                "passes",
                "slope_computed",
                "reliable",
                "reliable_strict",
                "median_ci_half_width_m_per_km",
            ]
        ].to_string(index=False)
    )
    print(f"\nMain table for the discharge / n step: {os.path.join(out, 'slope_for_manning.csv')}")
    return manning, gain


if __name__ == "__main__":
    run()
