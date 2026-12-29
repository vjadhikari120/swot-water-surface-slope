"""
SWOT RiverSP REACH (already extracted)  ->  one CSV:  date, slope, wse, width   (reach 45243600411)

No download, no login: it only reads the shapefiles that are already in EXTRACT_DIR.
Output (OUT_DIR):
    swot_reach_date_slope_wse_width.csv   <- the file for the Streamlit app (one row per date)
    swot_reach_ALL_observations.csv       <- every overpass with pass/fail for each quality filter

Columns of the main CSV
    date           Nepal-local calendar date of the overpass (UTC + 5:45)
    slope          m/m   (field SLOPE_FIELD, default 'slope')
    wse            m     reach WSE exactly as in the product (orthometric, EGM2008, ~180 m here)
    width          m     reach width as in the product
    geoid_hgt      m     geoid height of the reach (from the product)
    wse_profile    m     wse + geoid_hgt  = ellipsoidal height; CHECK it lands near the profile (~120-135 m).
                         If it does not, use the 'Subtract from SWOT WSE' box in the app instead.
    + slope2, uncertainties, quality fields, source file.

pip install geopandas pandas numpy tqdm
Run:  python riversp_reach_width_slope_wse.py
"""

import glob
import os
import re
import warnings

import geopandas as gpd
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ SETTINGS
REACH_ID = "45243600411"
DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

EXTRACT_DIR = os.path.join(DATA_DIR, "psscenes_and_swot", "swot_riverSP_reach", "extracted")
OUT_DIR = os.path.join(DATA_DIR, "psscenes_and_swot", "swot_riverSP_reach", "results_slope")
SEARCH_BBOX = (84.15, 27.50, 84.70, 27.95)  # only used to speed up reading; None = read everything

SLOPE_FIELD = "slope"  # "slope" or "slope2"
APPLY_FILTERS = True  # False = keep every overpass that has a slope, wse and width

REACH_Q_MAX = 2
XOVR_CAL_Q_MAX = 1
DARK_FRAC_MAX = 0.30
N_GOOD_NOD_MIN = 5
OBS_FRAC_N_MIN = 0.50
WSE_R_U_MAX = 0.50
SLOPE_MIN, SLOPE_MAX = 1e-5, 1e-2
NPT_OFFSET = pd.Timedelta(hours=5, minutes=45)
FILL = -1e8  # SWOT fill value is -999999999999

FNAME_RE = re.compile(
    r"RiverSP_Reach_(\d{3})_(\d{3})_([A-Z]+)_(\d{8}T\d{6})_(\d{8}T\d{6})_(P[A-Z]([A-Z])\d)_(\d{2})"
)


def num(s):
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s > FILL)


def parse_name(f):
    m = FNAME_RE.search(f)
    if not m:
        return None
    return dict(
        cycle=m.group(1),
        pass_id=m.group(2),
        tile=m.group(3),
        file_start_utc=pd.to_datetime(m.group(4), format="%Y%m%dT%H%M%S", utc=True),
        crid=m.group(6),
        version=m.group(7),
    )


def collect():
    shps = sorted(
        {
            p
            for p in glob.glob(os.path.join(EXTRACT_DIR, "**", "*.shp"), recursive=True)
            if "reach" in os.path.basename(p).lower() and "node" not in os.path.basename(p).lower()
        }
    )
    print(f"Reach shapefiles found: {len(shps)}")
    if not shps:
        raise SystemExit(f"No reach shapefiles under {EXTRACT_DIR}")
    rows, seen = [], {}
    for p in tqdm(shps, desc="Reading"):
        meta = parse_name(os.path.basename(p))
        if meta is None:
            continue
        try:
            gdf = gpd.read_file(p, bbox=SEARCH_BBOX) if SEARCH_BBOX else gpd.read_file(p)
        except Exception as e:
            print("  unreadable:", os.path.basename(p), e)
            continue
        if gdf.empty or "reach_id" not in gdf.columns:
            continue
        ids = gdf["reach_id"].astype(str).str.strip()
        for rid in ids.unique():
            seen[rid] = seen.get(rid, 0) + 1
        hit = gdf[ids == REACH_ID]
        if hit.empty:
            continue
        hit = pd.DataFrame(hit.drop(columns="geometry"))
        for k, v in meta.items():
            hit[k] = v
        hit["source_file"] = os.path.basename(p)
        rows.append(hit)
    if not rows:
        print(f"Reach {REACH_ID} not found. Reach ids inside the box (count of files):")
        for k, v in sorted(seen.items())[:30]:
            print("  ", k, v)
        raise SystemExit(
            "Check REACH_ID / SEARCH_BBOX (SWORD ids can differ between product versions)."
        )
    return pd.concat(rows, ignore_index=True)


def process(obs):
    for c in [
        "wse",
        "wse_u",
        "wse_r_u",
        "width",
        "width_u",
        "slope",
        "slope_u",
        "slope_r_u",
        "slope2",
        "slope2_r_u",
        "reach_q",
        "dark_frac",
        "xovr_cal_q",
        "n_good_nod",
        "obs_frac_n",
        "reach_len",
        "geoid_hgt",
    ]:
        if c in obs.columns:
            obs[c] = num(obs[c])
    t = (
        pd.to_datetime(obs["time_str"], errors="coerce", utc=True)
        if "time_str" in obs.columns
        else pd.Series(pd.NaT, index=obs.index)
    )
    obs["time_utc"] = t.fillna(obs["file_start_utc"])
    obs["date"] = (obs["time_utc"] + NPT_OFFSET).dt.strftime("%Y-%m-%d")
    # same granule in Version C and D -> keep the newest version
    obs["granule_key"] = (
        obs["cycle"]
        + "_"
        + obs["pass_id"]
        + "_"
        + obs["tile"]
        + "_"
        + obs["file_start_utc"].dt.strftime("%Y%m%d")
    )
    obs = (
        obs.sort_values(["version", "crid"], ascending=False).drop_duplicates("granule_key").copy()
    )
    obs["slope_sel"] = obs[SLOPE_FIELD]

    checks = {
        "has_slope": obs["slope_sel"].between(SLOPE_MIN, SLOPE_MAX),
        "has_wse": obs["wse"].notna() if "wse" in obs else pd.Series(False, index=obs.index),
        "has_width": (obs["width"] > 0) if "width" in obs else pd.Series(False, index=obs.index),
    }
    for name, col, fn in [
        ("reach_q", "reach_q", lambda s: s <= REACH_Q_MAX),
        ("xovr_cal_q", "xovr_cal_q", lambda s: s <= XOVR_CAL_Q_MAX),
        ("dark_frac", "dark_frac", lambda s: s <= DARK_FRAC_MAX),
        ("n_good_nod", "n_good_nod", lambda s: s >= N_GOOD_NOD_MIN),
        ("obs_frac_n", "obs_frac_n", lambda s: s >= OBS_FRAC_N_MIN),
        ("wse_r_u", "wse_r_u", lambda s: s <= WSE_R_U_MAX),
    ]:
        if col in obs.columns:
            checks[name] = fn(obs[col])
    keep = pd.Series(True, index=obs.index)
    print("\nQuality filters (each on its own / still alive):")
    for k, ok in checks.items():
        ok = ok.fillna(False)
        obs["pass_" + k] = ok
        if APPLY_FILTERS or k.startswith("has_"):
            keep &= ok
        print(f"  {k:12s} fails {int((~ok).sum()):4d} | alive {int(keep.sum())}")
    obs["usable"] = keep
    return obs


def per_date(obs):
    u = obs[obs["usable"]].copy()
    if u.empty:
        raise SystemExit("Nothing survived the filters - set APPLY_FILTERS=False or loosen them.")
    u["_q"] = u["reach_q"] if "reach_q" in u.columns else 0
    u["_n"] = u["n_good_nod"] if "n_good_nod" in u.columns else 0
    u = u.sort_values(["date", "_q", "_n"], ascending=[True, True, False])
    cnt = u.groupby("date").size().rename("n_obs_that_day")
    b = u.drop_duplicates("date").merge(cnt, on="date")
    out = pd.DataFrame(
        {"date": b["date"], "slope": b["slope_sel"], "wse": b["wse"], "width": b["width"]}
    )
    if "geoid_hgt" in b.columns:
        out["geoid_hgt"] = b["geoid_hgt"].values
        out["wse_profile"] = (b["wse"] + b["geoid_hgt"]).values
    for c in [
        "slope2",
        "slope_r_u",
        "wse_r_u",
        "width_u",
        "reach_len",
        "reach_q",
        "dark_frac",
        "xovr_cal_q",
        "n_good_nod",
        "obs_frac_n",
    ]:
        if c in b.columns:
            out[c] = b[c].values
    out["n_obs_that_day"] = b["n_obs_that_day"].values
    out["time_utc"] = b["time_utc"].dt.strftime("%Y-%m-%d %H:%M:%S").values
    out["product_version"] = b["version"].values
    out["source_file"] = b["source_file"].values
    return out.sort_values("date").reset_index(drop=True)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    obs = process(collect())
    out = per_date(obs)
    obs.to_csv(os.path.join(OUT_DIR, "swot_reach_ALL_observations.csv"), index=False)
    main = os.path.join(OUT_DIR, "swot_reach_date_slope_wse_width.csv")
    try:
        out.to_csv(main, index=False, float_format="%.6f")
    except PermissionError:
        main = main.replace(".csv", f"_{pd.Timestamp.now():%H%M%S}.csv")
        out.to_csv(main, index=False, float_format="%.6f")
        print("(old file open in Excel; wrote a new name)")
    print(f"\nOverpasses {len(obs)} | usable dates {len(out)}")
    print(
        out[["slope", "wse", "width"] + (["wse_profile"] if "wse_profile" in out else [])]
        .describe()
        .round(5)
        .to_string()
    )
    if "wse_profile" in out:
        print(
            f"\nwse_profile median {out['wse_profile'].median():.2f} m  (the profile is ~120-135 m; if far off, ignore this column)"
        )
    print("Saved ->", main)
