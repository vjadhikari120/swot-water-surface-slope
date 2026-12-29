"""
PIXC point cloud ALREADY EXTRACTED AS SHAPEFILES  ->  filter water + reliable-WSE points  ->  width on the ADCP transect
=====================================================================================================================
Reads every .shp (point layer) under SHP_DIR. A file may hold ONE overpass or SEVERAL (it is split by a date/time field
if it has one; otherwise the date comes from the file name, e.g. ..._20240909T043012_... or ..._20240909.shp).

Shapefile field names are cut to 10 characters (classification -> classifica, phase_noise_std -> phase_nois ...);
the script matches them automatically.

Two point sets per overpass (both are written, so you can see what the strict filter costs):
  ALL-WATER set : water pixels only        = classification in KEEP_CLASSES, bright_land_flag == 0,
                                             |layover_impact| <= LAYOVER_MAX, water_frac >= WATER_FRAC_MIN
  RELIABLE set  : ALL-WATER + reliable WSE = phase_noise_std <= PHASE_NOISE_MAX, dark_frac <= DARK_FRAC_MAX,
                                             optional quality flags == 0, valid height/corrections, and gross WSE outliers removed
Width is measured exactly as in the PlanetScope/PIXC-nc scripts: points are projected on the transect, binned every
BIN_M, occupied stretches = wetted width (short gaps bridged).
    width_m          from the set chosen by WIDTH_FROM ("reliable" or "allwater")
    width_reliable_m, width_allwater_m   both, always
    wse_m / wse_profile_m  from the RELIABLE set (median of true WSE points inside the transect strip)
The strict set drops edge pixels (noisy phase, partly dark) -> width can be too small. Compare the two widths.

Needs: numpy pandas geopandas shapely>=2 pyproj matplotlib
Run:   python pixc_shapefile_transect_width.py
"""

import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

CONFIG = dict(
    SHP_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "pixc_shpfiles_extracted"),
    SHP_PATTERN="*.shp",
    TRANSECT_SHP=os.path.join(
        DATA_DIR, "psscenes_and_swot", "ADCP_shp", "adcp_transect_line_pnts.shp"
    ),
    OUT_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "width_out_shp"),
    UTM_CRS="EPSG:32645",
    WIDTH_FROM="reliable",  # which set gives 'width_m': "reliable" (strict) or "allwater"
    DATE_FIELD=None,  # e.g. "time_str"; None = auto-detect (time_str/time/datetime/date), else the file name
    WSE_FIELD=None,  # e.g. "wse" if the shapefile already holds true WSE; None = height - geoid - tides
    HALF_BAND_M=75.0,
    EXTEND_M=40.0,
    CLIP_TO_TRANSECT=True,
    BIN_M=5.0,
    MIN_PTS_BIN=1,
    GAP_FILL_M=15.0,
    MIN_SEG_M=10.0,
    MIN_PTS_TOTAL=15,
    # ---- water pixels
    KEEP_CLASSES=[3, 4, 5, 6],
    REQUIRE_BRIGHT_LAND_ZERO=True,
    LAYOVER_MAX=0.2,
    WATER_FRAC_MIN=0.5,
    # ---- reliable-WSE pixels
    PHASE_NOISE_MAX=0.2,
    DARK_FRAC_MAX=0.8,
    STRICT_FLAGS=[],  # e.g. ["classification_qual", "geolocation_qual"] -> keep only == 0
    WSE_GATE_M=3.0,  # drop points more than this from the median WSE of the strip
    CLIP_K=3.0,  # then MAD clip (k * 1.4826 * MAD)
    WSE_DATUM_OFFSET_M=0.0,
    SAVE_PLOTS=True,
)
FILL_ABS = 1e5
CORRECTIONS = ["geoid", "solid_earth_tide", "load_tide_fes", "pole_tide"]


# ------------------------------------------------------------------ helpers
def getcol(df, full):
    """column by full name, or by its 10-character shapefile truncation (case-insensitive)."""
    low = {c.lower(): c for c in df.columns}
    k = full.lower()
    if k in low:
        return df[low[k]].to_numpy()
    if k[:10] in low:
        return df[low[k[:10]]].to_numpy()
    cands = [c for lc, c in low.items() if len(lc) >= 8 and k.startswith(lc)]
    return df[cands[0]].to_numpy() if len(cands) == 1 else None


def load_transect(cfg):
    g = gpd.read_file(cfg["TRANSECT_SHP"]).to_crs(cfg["UTM_CRS"])
    pts = []
    for gm in g.geometry.values:
        gm = shapely.force_2d(gm)
        if gm.geom_type == "LineString":
            pts += list(gm.coords)
        elif gm.geom_type == "MultiLineString":
            for p in gm.geoms:
                pts += list(p.coords)
        elif gm.geom_type == "Point":
            pts.append((gm.x, gm.y))
        elif gm.geom_type == "MultiPoint":
            pts += [(p.x, p.y) for p in gm.geoms]
    pts = np.array(pts)[:, :2]
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    a, b = pts[i], pts[j]
    L = float(np.hypot(*(b - a)))
    return a, (b - a) / L, L


def occupied_segments(x, x0, x1, bin_m, min_pts, gap_fill, min_seg):
    edges = np.arange(x0, x1 + bin_m, bin_m)
    occ = np.histogram(x, bins=edges)[0] >= min_pts
    segs, i, n = [], 0, len(occ)
    while i < n:
        if occ[i]:
            j = i
            while j + 1 < n and occ[j + 1]:
                j += 1
            segs.append([edges[i], edges[j + 1]])
            i = j + 1
        else:
            i += 1
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= gap_fill + 1e-9:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(a, b) for a, b in merged if b - a >= min_seg]


def width_stats(x, L, cfg):
    ext = cfg["EXTEND_M"]
    run = lambda mp, gap: occupied_segments(
        x, -ext, L + ext, cfg["BIN_M"], mp, gap, cfg["MIN_SEG_M"]
    )
    base = run(cfg["MIN_PTS_BIN"], cfg["GAP_FILL_M"])
    strict = run(max(cfg["MIN_PTS_BIN"] + 2, 3), 0.0)
    loose = run(1, cfg["GAP_FILL_M"] * 2)

    def total(segs):
        if cfg["CLIP_TO_TRANSECT"]:
            segs = [(max(a, 0.0), min(b, L)) for a, b in segs]
        return float(sum(max(b - a, 0) for a, b in segs))

    return base, total(base), total(strict), total(loose)


def true_wse(df, cfg):
    if cfg["WSE_FIELD"]:
        w = df[cfg["WSE_FIELD"]].to_numpy().astype(float)
        return w + cfg["WSE_DATUM_OFFSET_M"], np.isfinite(w) & (np.abs(w) < FILL_ABS)
    h = getcol(df, "height")
    if h is None:
        return None, None
    w = h.astype(float)
    ok = np.isfinite(w) & (np.abs(w) < FILL_ABS)
    for name in CORRECTIONS:
        v = getcol(df, name)
        if v is None:
            continue
        v = v.astype(float)
        good = np.isfinite(v) & (np.abs(v) < FILL_ABS)
        ok &= good
        w = w - np.where(good, v, 0.0)
    return w + cfg["WSE_DATUM_OFFSET_M"], ok


def mad_clip(w, gate, k):
    keep = np.ones(len(w), bool)
    if len(w) < 5:
        return keep
    keep &= np.abs(w - np.median(w)) <= gate
    for _ in range(5):
        if keep.sum() < 5:
            break
        med = np.median(w[keep])
        mad = 1.4826 * np.median(np.abs(w[keep] - med)) + 1e-6
        new = keep & (np.abs(w - med) <= max(k * mad, 0.3))
        if new.sum() == keep.sum():
            break
        keep = new
    return keep


def file_stamp(name):
    m = re.search(r"(\d{8})T(\d{6})", name)
    if m:
        return pd.to_datetime(m.group(1) + m.group(2), format="%Y%m%d%H%M%S") + pd.Timedelta(
            hours=5, minutes=45
        )
    m = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", name)
    return pd.to_datetime("".join(m.groups()), format="%Y%m%d") if m else pd.NaT


def split_by_date(gdf, name, cfg):
    """yield (date string, sub-frame, how)."""
    cand = [cfg["DATE_FIELD"]] if cfg["DATE_FIELD"] else []
    low = {c.lower(): c for c in gdf.columns}
    cand += [low[k] for k in ("time_str", "datetime", "date", "time_utc", "time") if k in low]
    for c in cand:
        if c is None or c not in gdf.columns:
            continue
        t = pd.to_datetime(gdf[c].astype(str).str.replace("Z", "", regex=False), errors="coerce")
        if t.notna().mean() > 0.9 and t.dt.year.between(2022, 2030).mean() > 0.9:
            d = t.dt.strftime("%Y-%m-%d")
            for k, sub in gdf.groupby(d):
                yield k, sub, f"field '{c}'"
            return
    st = file_stamp(name)
    yield (st.strftime("%Y-%m-%d") if pd.notna(st) else name), gdf, "file name"


# ------------------------------------------------------------------ main
def run(cfg=CONFIG):
    out = cfg["OUT_DIR"]
    os.makedirs(out, exist_ok=True)
    pdir = os.path.join(out, "plots")
    if cfg["SAVE_PLOTS"]:
        os.makedirs(pdir, exist_ok=True)
    a, u, L = load_transect(cfg)
    nrm = np.array([-u[1], u[0]])
    files = sorted(
        glob.glob(os.path.join(cfg["SHP_DIR"], "**", cfg["SHP_PATTERN"]), recursive=True)
    )
    print(f"Transect {L:.1f} m | {len(files)} shapefiles in {cfg['SHP_DIR']}")
    if not files:
        raise SystemExit("No shapefiles found - check SHP_DIR / SHP_PATTERN")
    rows, first = [], True
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            gdf = gpd.read_file(f)
        except Exception as e:
            rows.append(dict(file=name, status=f"unreadable: {e}"))
            continue
        if first:
            print("\nFields in the first shapefile:", list(gdf.columns), "\n")
            first = False
        if gdf.crs is None:
            rows.append(dict(file=name, status="no_crs"))
            continue
        gdf = gdf.to_crs(cfg["UTM_CRS"])
        g = gdf.geometry
        gdf = gdf[g.notna() & ~g.is_empty].copy()
        xy = np.column_stack([gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy()])
        rel = xy - a
        gdf["_x"], gdf["_y"] = rel @ u, rel @ nrm
        gdf = gdf[
            (gdf["_y"].abs() <= cfg["HALF_BAND_M"])
            & (gdf["_x"] >= -cfg["EXTEND_M"])
            & (gdf["_x"] <= L + cfg["EXTEND_M"])
        ]
        for date, sub, how in split_by_date(gdf, name, cfg):
            row = dict(date=date, file=name, date_from=how, n_in_strip=len(sub), status="ok")
            sub = sub.reset_index(drop=True)
            if len(sub) == 0:
                row["status"] = "no_points_near_transect"
                rows.append(row)
                continue
            # ---------- ALL-WATER set
            keep = np.ones(len(sub), bool)
            miss = []
            cls = getcol(sub, "classification")
            if cls is not None:
                keep &= np.isin(cls, cfg["KEEP_CLASSES"])
            else:
                miss.append("classification")
            row["n_class"] = int(keep.sum())
            bl = getcol(sub, "bright_land_flag")
            if cfg["REQUIRE_BRIGHT_LAND_ZERO"] and bl is not None:
                keep &= bl == 0
            row["n_bright"] = int(keep.sum())
            lo = getcol(sub, "layover_impact")
            if cfg["LAYOVER_MAX"] is not None:
                if lo is not None:
                    keep &= np.isfinite(lo.astype(float)) & (
                        np.abs(lo.astype(float)) <= cfg["LAYOVER_MAX"]
                    )
                else:
                    miss.append("layover_impact")
            row["n_layover"] = int(keep.sum())
            wf = getcol(sub, "water_frac")
            if cfg["WATER_FRAC_MIN"] is not None:
                if wf is not None:
                    keep &= np.isfinite(wf.astype(float)) & (
                        wf.astype(float) >= cfg["WATER_FRAC_MIN"]
                    )
                else:
                    miss.append("water_frac")
            allw = keep.copy()
            row["n_allwater"] = int(allw.sum())
            # ---------- RELIABLE set
            rel_ = allw.copy()
            for fld, key, op in (
                ("phase_noise_std", "PHASE_NOISE_MAX", "le"),
                ("dark_frac", "DARK_FRAC_MAX", "le"),
            ):
                v, thr = getcol(sub, fld), cfg[key]
                if thr is None:
                    continue
                if v is None:
                    miss.append(fld)
                    continue
                v = v.astype(float)
                rel_ &= np.isfinite(v) & (v <= thr)
                row["n_after_" + fld] = int(rel_.sum())
            for fl in cfg["STRICT_FLAGS"]:
                v = getcol(sub, fl)
                if v is not None:
                    rel_ &= v == 0
            wse, okw = true_wse(sub, cfg)
            if wse is None:
                miss.append("height")
                wse = np.full(len(sub), np.nan)
                okw = np.zeros(len(sub), bool)
            rel_ &= okw
            row["n_valid_wse"] = int(rel_.sum())
            inside = rel_ & (sub["_x"].to_numpy() >= 0) & (sub["_x"].to_numpy() <= L)
            if inside.sum() >= 5:
                kk = mad_clip(wse[inside], cfg["WSE_GATE_M"], cfg["CLIP_K"])
                drop = np.where(inside)[0][~kk]
                rel_[drop] = False
            row["n_reliable"] = int(rel_.sum())
            if miss:
                row["fields_missing"] = ";".join(sorted(set(miss)))
            x_all, x_rel = sub["_x"].to_numpy()[allw], sub["_x"].to_numpy()[rel_]
            packs = {}
            for tag, xs in (("allwater", x_all), ("reliable", x_rel)):
                if len(xs) < cfg["MIN_PTS_TOTAL"]:
                    row[f"width_{tag}_m"] = np.nan
                    continue
                segs, w, ws, wl = width_stats(xs, L, cfg)
                row[f"width_{tag}_m"] = w
                row[f"segments_{tag}_m"] = ";".join(f"{p:.0f}-{q:.0f}" for p, q in segs)
                packs[tag] = (segs, ws, wl)
            sel = cfg["WIDTH_FROM"]
            if sel in packs:
                segs, ws, wl = packs[sel]
                w = row[f"width_{sel}_m"]
                row.update(
                    width_m=w,
                    width_lo_m=min(ws, w),
                    width_hi_m=max(wl, w),
                    n_segments=len(segs),
                    outer_extent_m=(
                        (min(max(segs[-1][1], 0), L) - min(max(segs[0][0], 0), L)) if segs else 0.0
                    ),
                )
                if not segs:
                    row["status"] = "no_water_on_transect"
                elif (
                    segs[0][0] <= -cfg["EXTEND_M"] + cfg["BIN_M"]
                    or segs[-1][1] >= L + cfg["EXTEND_M"] - cfg["BIN_M"]
                ):
                    row["status"] = "water_continues_past_extension"
            else:
                row["status"] = f"few_{sel}_points"
            ins = rel_ & (sub["_x"].to_numpy() >= 0) & (sub["_x"].to_numpy() <= L)
            if ins.sum() >= 5:
                row["wse_m"] = float(np.median(wse[ins]))
                row["wse_std_m"] = float(np.std(wse[ins]))
                gv = getcol(sub, "geoid")
                if gv is not None:
                    g_ = gv.astype(float)[ins]
                    g_ = g_[np.abs(g_) < FILL_ABS]
                    if g_.size:
                        row["geoid_m"] = float(g_.mean())
                        row["wse_profile_m"] = row["wse_m"] + row["geoid_m"]
            rows.append(row)
            if cfg["SAVE_PLOTS"] and packs:
                try:
                    fig, ax = plt.subplots(
                        2, 1, figsize=(10, 5.8), sharex=True, gridspec_kw=dict(height_ratios=[2, 1])
                    )
                    xa, ya = sub["_x"].to_numpy(), sub["_y"].to_numpy()
                    ax[0].scatter(
                        xa[~allw], ya[~allw], s=5, c="lightgray", label="rejected (not water)"
                    )
                    ax[0].scatter(
                        xa[allw & ~rel_],
                        ya[allw & ~rel_],
                        s=9,
                        c="tab:orange",
                        label="water, not reliable",
                    )
                    ax[0].scatter(xa[rel_], ya[rel_], s=9, c="tab:blue", label="water + reliable")
                    ax[0].axvline(0, color="r")
                    ax[0].axvline(L, color="r")
                    ax[0].legend(fontsize=7, loc="upper right")
                    ax[0].set_ylabel("along flow (m)")
                    bins = np.arange(
                        -cfg["EXTEND_M"], L + cfg["EXTEND_M"] + cfg["BIN_M"], cfg["BIN_M"]
                    )
                    ax[1].hist(
                        [x_all, x_rel],
                        bins=bins,
                        color=["tab:orange", "tab:blue"],
                        label=["all water", "reliable"],
                    )
                    for p, q in packs.get(sel, ([], 0, 0))[0]:
                        ax[1].axvspan(p, q, color="tab:blue", alpha=0.15)
                    ax[1].set_xlabel("distance along transect (m)")
                    ax[1].set_ylabel("pixels / bin")
                    ax[1].legend(fontsize=7)
                    ax[0].set_title(
                        f"{date}  width: reliable {row.get('width_reliable_m', np.nan):.0f} m | all-water {row.get('width_allwater_m', np.nan):.0f} m  [{row['status']}]",
                        fontsize=9,
                    )
                    fig.tight_layout()
                    fig.savefig(os.path.join(pdir, f"{date}_{name[-30:]}.png"), dpi=100)
                    plt.close(fig)
                except OSError:
                    pass
            print(
                f"{date}  strip={len(sub):5d} water={int(allw.sum()):5d} reliable={int(rel_.sum()):5d}  "
                f"W_rel={row.get('width_reliable_m', float('nan')):6.1f}  W_all={row.get('width_allwater_m', float('nan')):6.1f}  {row['status']}"
            )
    df = pd.DataFrame(rows)
    if "date" in df:
        df = df.sort_values(["date", "n_reliable"], ascending=[True, False])
        dup = df.duplicated("date", keep="first")
        if dup.any():
            print(
                f"\n{int(dup.sum())} extra file(s) for an already-listed date were dropped (kept the one with most reliable points)."
            )
        df = df[~dup]
    first_cols = [
        "date",
        "width_m",
        "width_lo_m",
        "width_hi_m",
        "width_reliable_m",
        "width_allwater_m",
        "outer_extent_m",
        "n_segments",
        "n_in_strip",
        "n_allwater",
        "n_reliable",
        "wse_m",
        "wse_std_m",
        "geoid_m",
        "wse_profile_m",
        "status",
        "fields_missing",
        "date_from",
        "file",
        "segments_reliable_m",
        "segments_allwater_m",
    ]
    df = df[
        [c for c in first_cols if c in df.columns] + [c for c in df.columns if c not in first_cols]
    ]
    target = os.path.join(out, "pixc_shp_width_by_date.csv")
    try:
        df.to_csv(target, index=False, float_format="%.3f")
    except PermissionError:
        target = target.replace(".csv", f"_{pd.Timestamp.now():%H%M%S}.csv")
        df.to_csv(target, index=False, float_format="%.3f")
    print("\n" + df["status"].value_counts().to_string())
    if "fields_missing" in df and df["fields_missing"].notna().any():
        print(
            "\nWARNING - some filters could not be applied because the field is missing:",
            df["fields_missing"].dropna().unique(),
        )
    ok = df[df["width_m"].notna()] if "width_m" in df else df.iloc[0:0]
    if len(ok):
        print(
            f"\nDates with a width: {len(ok)} | median {ok['width_m'].median():.0f} m, range {ok['width_m'].min():.0f}-{ok['width_m'].max():.0f} m"
        )
        if "width_allwater_m" in ok:
            print(
                f"Reliable vs all-water width: median difference {(ok['width_allwater_m'] - ok['width_reliable_m']).median():.1f} m"
            )
    print("Saved ->", target)


if __name__ == "__main__":
    run()
