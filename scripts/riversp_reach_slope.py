"""SWOT RiverSP REACH -> one water-surface slope per date
Reach: 45243600411 (Narayani, Devghat)   Period: 2023-08-01 .. 2026-07-31

Steps
  1. Search NASA Earthdata for the reach product (Version D AND Version C)
  2. Download only the zips you do not already have
  3. Extract (skips folders that are already extracted)
  4. Read each shapefile, keep ONLY the reach_id
  5. Remove fill values, apply quality filters, report what each filter removed
  6. Same granule in both versions -> keep Version D
  7. One row per calendar date (Nepal time), plus a time-series outlier check
  8. Write CSVs + a quick plot

Outputs (RESULTS_DIR)
  reach_slope_per_date.csv            <- the file you want: date, slope (m/m), extras
  reach_slope_ALL_observations.csv    <- every observation + pass/fail for each filter
  reach_slope_timeseries.png
"""

import glob
import os
import re
import warnings
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

# 0. SETTINGS  (edit this block only)
REACH_ID = "45243600411"

START_DATE = "2023-08-01"
END_DATE_EXCLUSIVE = "2026-08-01"  # search end is exclusive -> includes 31 Jul 2026

# lon_min, lat_min, lon_max, lat_max : generous box around the reach
SEARCH_BBOX = (84.15, 27.50, 84.70, 27.95)

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

BASE_DIR = os.path.join(DATA_DIR, "psscenes_and_swot", "swot_riverSP_reach")
ZIP_DIR = os.path.join(BASE_DIR, "zips")  # same folders as the earlier run,
EXTRACT_DIR = os.path.join(BASE_DIR, "extracted")  # so existing downloads are reused
RESULTS_DIR = os.path.join(BASE_DIR, "results_slope")

DO_DOWNLOAD = True
DO_EXTRACT = True
DO_PROCESS = True

# which slope field becomes the "slope" column
# The product carries both "slope" and "slope2" (the release notes call slope2
# the "enhanced slope"). Both are exported; this only picks the headline one.
SLOPE_FIELD = "slope"  # "slope" or "slope2"

# quality filters
# NOTE: in Version C almost every reach has reach_q > 0, so reach_q <= 1 would
# throw away nearly everything. 2 (= suspect/degraded allowed) is the usual compromise.
REACH_Q_MAX = 2
XOVR_CAL_Q_MAX = 1
DARK_FRAC_MAX = 0.30
N_GOOD_NOD_MIN = 5
OBS_FRAC_N_MIN = 0.50  # skipped automatically if the column does not exist
WSE_R_U_MAX = 0.50  # m, random WSE uncertainty
SLOPE_MIN, SLOPE_MAX = 1e-5, 1e-2  # m/m physical sanity window
SLOPE_REL_UNC_MAX = None  # e.g. 0.5 -> drop if slope_r_u / slope > 0.5 ; None = off

# time-series outlier screen (on log10 slope, modified z-score)
MAD_Z_MAX = 3.5
DROP_MAD_OUTLIERS = True

NPT_OFFSET = pd.Timedelta(hours=5, minutes=45)  # SWOT times are UTC; gauges are Nepal time
FILL_THRESHOLD = -1e8  # SWOT fill is -999999999999

os.makedirs(RESULTS_DIR, exist_ok=True)
for d in (ZIP_DIR, EXTRACT_DIR):
    os.makedirs(d, exist_ok=True)


# 1-2. SEARCH + DOWNLOAD (only what is missing)
def search_and_download():
    import earthaccess

    earthaccess.login()

    results = []
    for short_name in ("SWOT_L2_HR_RiverSP_reach_D", "SWOT_L2_HR_RiverSP_reach_2.0"):
        r = earthaccess.search_data(
            short_name=short_name,
            temporal=(START_DATE, END_DATE_EXCLUSIVE),
            bounding_box=SEARCH_BBOX,
        )
        print(f"{short_name}: {len(r)} granules")
        results += r

    existing = set(os.listdir(ZIP_DIR))
    todo = []
    for g in results:
        for link in g.data_links(access="external"):
            if link.lower().endswith(".zip") and os.path.basename(link) not in existing:
                todo.append(link)
    todo = sorted(set(todo))
    print(f"Already on disk: {len(set(os.listdir(ZIP_DIR)))} zips | to download now: {len(todo)}")
    if todo:
        earthaccess.download(todo, ZIP_DIR)


# 3. EXTRACT (skip folders already extracted)
def extract_all():
    zips = sorted(glob.glob(os.path.join(ZIP_DIR, "*.zip")))
    bad = []
    for z in tqdm(zips, desc="Extracting"):
        out = os.path.join(EXTRACT_DIR, os.path.splitext(os.path.basename(z))[0])
        if os.path.isdir(out) and any(f.lower().endswith(".shp") for f in os.listdir(out)):
            continue
        os.makedirs(out, exist_ok=True)
        try:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out)
        except zipfile.BadZipFile:
            bad.append(z)
    if bad:
        print(f"{len(bad)} corrupt zip(s) - delete and re-run to re-download:")
        for b in bad:
            print("  ", b)


# 4. FILENAME PARSING
FNAME_RE = re.compile(
    r"RiverSP_Reach_(\d{3})_(\d{3})_([A-Z]+)_(\d{8}T\d{6})_(\d{8}T\d{6})_(P[A-Z]([A-Z])\d)_(\d{2})"
)


def parse_name(fname):
    m = FNAME_RE.search(fname)
    if not m:
        return None
    return {
        "cycle": m.group(1),
        "pass_id": m.group(2),
        "tile": m.group(3),
        "file_start_utc": pd.to_datetime(m.group(4), format="%Y%m%dT%H%M%S", utc=True),
        "crid": m.group(6),
        "version": m.group(7),
    }


def to_num(s):
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s > FILL_THRESHOLD)


# 5. READ SHAPEFILES, KEEP ONLY the REACH
def collect_reach_rows():
    shps = [
        p
        for p in glob.glob(os.path.join(EXTRACT_DIR, "**", "*.shp"), recursive=True)
        if "reach" in os.path.basename(p).lower() and "node" not in os.path.basename(p).lower()
    ]
    shps = sorted(set(shps))
    print(f"Reach shapefiles found: {len(shps)}")
    if not shps:
        raise SystemExit(
            "No reach shapefiles found - check EXTRACT_DIR / run the download+extract steps."
        )

    rows, seen_ids = [], {}
    n_unparsed = 0
    for p in tqdm(shps, desc="Scanning shapefiles"):
        meta = parse_name(os.path.basename(p))
        if meta is None:
            n_unparsed += 1
            continue
        try:
            gdf = gpd.read_file(p, bbox=SEARCH_BBOX)
        except Exception as e:
            print(f"  unreadable: {os.path.basename(p)} -> {e}")
            continue
        if gdf.empty or "reach_id" not in gdf.columns:
            continue

        ids = gdf["reach_id"].astype(str).str.strip()
        for rid, nm in zip(
            ids, gdf["river_name"] if "river_name" in gdf.columns else [""] * len(gdf)
        ):
            seen_ids.setdefault(meta["version"], {})[rid] = nm
        hit = gdf[ids == str(REACH_ID)]
        if hit.empty:
            continue
        hit = pd.DataFrame(hit.drop(columns="geometry"))
        for k, v in meta.items():
            hit[k] = v
        hit["source_file"] = os.path.basename(p)
        rows.append(hit)

    if n_unparsed:
        print(
            f"  ({n_unparsed} shapefiles had names that did not match the expected pattern and were skipped)"
        )

    if not rows:
        print("\nNo observation of reach_id", REACH_ID, "found.")
        print(
            "Reach IDs that DO exist inside the search box (SWORD version can change IDs between product versions):"
        )
        for ver, d in seen_ids.items():
            print(f"  Version {ver}:")
            for rid, nm in list(d.items())[:25]:
                print(f"     {rid}  {nm}")
        raise SystemExit("Fix REACH_ID or SEARCH_BBOX and re-run.")

    obs = pd.concat(rows, ignore_index=True)
    print(
        f"\nObservations of reach {REACH_ID}: {len(obs)}  "
        f"(by version: {obs['version'].value_counts().to_dict()})"
    )
    return obs


# 6. CLEAN, FILTER, DEDUPLICATE
def clean_and_filter(obs):
    # numeric columns: remove fill values
    num_cols = [
        "wse",
        "wse_u",
        "wse_r_u",
        "width",
        "width_u",
        "slope",
        "slope_u",
        "slope_r_u",
        "slope2",
        "slope2_u",
        "slope2_r_u",
        "reach_q",
        "dark_frac",
        "xovr_cal_q",
        "n_good_nod",
        "obs_frac_n",
        "reach_len",
        "p_length",
    ]
    for c in num_cols:
        if c in obs.columns:
            obs[c] = to_num(obs[c])

    # observation time -> Nepal-local calendar date
    t = (
        pd.to_datetime(obs["time_str"], errors="coerce", utc=True)
        if "time_str" in obs.columns
        else pd.Series(pd.NaT, index=obs.index)
    )
    obs["time_utc"] = t.fillna(obs["file_start_utc"])
    obs["date_utc"] = obs["time_utc"].dt.strftime("%Y-%m-%d")
    obs["date"] = (obs["time_utc"] + NPT_OFFSET).dt.strftime("%Y-%m-%d")

    # same granule in several versions -> keep the newest version only
    # key = cycle + pass + tile + the file's start date, so two different overpasses can
    # never be merged by accident; only the same granule reprocessed in another version is.
    obs["granule_key"] = (
        obs["cycle"]
        + "_"
        + obs["pass_id"]
        + "_"
        + obs["tile"]
        + "_"
        + obs["file_start_utc"].dt.strftime("%Y%m%d")
    )
    obs = obs.sort_values(["version", "crid"], ascending=False)
    n0 = len(obs)
    obs = obs.drop_duplicates(subset=["granule_key"], keep="first")
    print(f"Version de-duplication: {n0} -> {len(obs)} observations (Version D preferred over C)")

    # date window
    obs = obs[(obs["date"] >= START_DATE) & (obs["date"] < END_DATE_EXCLUSIVE)].copy()

    if SLOPE_FIELD not in obs.columns:
        raise SystemExit(f"SLOPE_FIELD '{SLOPE_FIELD}' not in data. Columns: {list(obs.columns)}")
    obs["slope_sel"] = obs[SLOPE_FIELD]

    # quality checks (each True = passes). Missing columns are skipped, loudly.
    checks, skipped = {}, []

    def add(name, col, fn):
        if col in obs.columns:
            checks[name] = fn(obs[col]).fillna(False)
        else:
            skipped.append(f"{name} (no '{col}' column)")

    add("slope_valid", "slope_sel", lambda s: (s >= SLOPE_MIN) & (s <= SLOPE_MAX))
    add("reach_q", "reach_q", lambda s: s <= REACH_Q_MAX)
    add("xovr_cal_q", "xovr_cal_q", lambda s: s <= XOVR_CAL_Q_MAX)
    add("dark_frac", "dark_frac", lambda s: s <= DARK_FRAC_MAX)
    add("n_good_nod", "n_good_nod", lambda s: s >= N_GOOD_NOD_MIN)
    add("obs_frac_n", "obs_frac_n", lambda s: s >= OBS_FRAC_N_MIN)
    add("wse_r_u", "wse_r_u", lambda s: s <= WSE_R_U_MAX)

    unc_col = "slope_r_u" if SLOPE_FIELD == "slope" else "slope2_r_u"
    if SLOPE_REL_UNC_MAX is not None:
        if unc_col in obs.columns:
            checks["slope_rel_unc"] = (
                (obs[unc_col].abs() / obs["slope_sel"]) <= SLOPE_REL_UNC_MAX
            ).fillna(False)
        else:
            skipped.append(f"slope_rel_unc (no '{unc_col}' column)")

    print("\n--- Quality-filter report (observations failing each check on its own) ---")
    keep = pd.Series(True, index=obs.index)
    for name, ok in checks.items():
        obs[f"pass_{name}"] = ok
        keep &= ok
        print(
            f"  {name:14s} fails: {(~ok).sum():4d}   | still alive after this check: {int(keep.sum())}"
        )
    if skipped:
        print("  SKIPPED (column missing):", "; ".join(skipped))
    obs["passes_filters"] = keep

    # time-series outlier screen on the survivors
    obs["mad_outlier"] = False
    s = np.log10(obs.loc[keep, "slope_sel"])
    if len(s) >= 8:
        med = s.median()
        mad = (s - med).abs().median()
        if mad > 0:
            z = 0.6745 * (s - med) / mad
            obs.loc[z.index, "mad_outlier"] = z.abs() > MAD_Z_MAX
    n_out = int(obs["mad_outlier"].sum())
    print(f"  mad_outlier    flagged: {n_out}  (dropped: {DROP_MAD_OUTLIERS})")

    obs["usable"] = obs["passes_filters"] & (~obs["mad_outlier"] if DROP_MAD_OUTLIERS else True)
    return obs


def one_row_per_date(obs):
    use = obs[obs["usable"]].copy()
    if use.empty:
        raise SystemExit(
            "No observation survived the filters - loosen them (see the filter report above)."
        )
    use["_q"] = use["reach_q"] if "reach_q" in use.columns else 0
    use["_n"] = use["n_good_nod"] if "n_good_nod" in use.columns else 0
    use = use.sort_values(["date", "_q", "_n"], ascending=[True, True, False])
    counts = use.groupby("date").size().rename("n_obs_that_day")
    best = use.drop_duplicates("date", keep="first").merge(counts, on="date")

    out = pd.DataFrame(
        {
            "date": best["date"],
            "slope": best["slope_sel"],  # m/m  <- this is what the Streamlit app reads
            "slope_m_per_km": best["slope_sel"] * 1000,
        }
    )
    for c in (
        "slope",
        "slope2",
        "slope_r_u",
        "slope2_r_u",
        "wse",
        "wse_r_u",
        "width",
        "reach_len",
        "reach_q",
        "dark_frac",
        "xovr_cal_q",
        "n_good_nod",
        "obs_frac_n",
    ):
        if c in best.columns:
            out["swot_" + c if c in ("slope", "slope2") else c] = best[c].values
    out["n_obs_that_day"] = best["n_obs_that_day"].values
    out["time_utc"] = best["time_utc"].dt.strftime("%Y-%m-%d %H:%M:%S").values
    out["product_version"] = best["version"].values
    out["source_file"] = best["source_file"].values
    return out.sort_values("date").reset_index(drop=True)


# 7. PLOT
def plot_timeseries(obs, per_date):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(11, 4.5))
    rej = obs[~obs["usable"]]
    ax.scatter(
        pd.to_datetime(rej["date"]), rej["slope_sel"] * 1000, s=14, c="lightgray", label="rejected"
    )
    ax.scatter(
        pd.to_datetime(per_date["date"]),
        per_date["slope_m_per_km"],
        s=22,
        c="C0",
        label="usable (1 per date)",
    )
    ax.axhline(0.645, color="red", ls="--", lw=1, label="SWORD 0.645 m/km")
    ax.axhline(per_date["slope_m_per_km"].median(), color="C0", ls=":", lw=1, label="SWOT median")
    ax.set_ylabel("Reach slope (m/km)")
    ax.set_title(f"SWOT RiverSP reach {REACH_ID} - slope per overpass")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "reach_slope_timeseries.png"), dpi=200)
    plt.close(fig)


# MAIN
if __name__ == "__main__":
    if DO_DOWNLOAD:
        search_and_download()
    if DO_EXTRACT:
        extract_all()
    if DO_PROCESS:
        obs = collect_reach_rows()
        if "river_name" in obs.columns:
            print("river_name:", obs["river_name"].iloc[0])
        if "reach_len" in obs.columns:
            print("reach length (median, m):", float(to_num(obs["reach_len"]).median()))
        obs = clean_and_filter(obs)
        per_date = one_row_per_date(obs)

        obs.to_csv(os.path.join(RESULTS_DIR, "reach_slope_ALL_observations.csv"), index=False)
        per_date.to_csv(os.path.join(RESULTS_DIR, "reach_slope_per_date.csv"), index=False)
        plot_timeseries(obs, per_date)

        s = per_date["slope"]
        print("\n==================== SUMMARY ====================")
        print(f"Observations of the reach           : {len(obs)}")
        print(f"Usable dates (one row per date)     : {len(per_date)}")
        print(f"Slope  median / mean (m/m)          : {s.median():.6f} / {s.mean():.6f}")
        print(
            f"Slope  5th-95th percentile (m/m)    : {s.quantile(.05):.6f} - {s.quantile(.95):.6f}"
        )
        print(f"Coefficient of variation            : {s.std() / s.mean():.2f}")
        print(f"SWORD reference slope               : 0.000645")
        if "swot_slope" in per_date.columns and "swot_slope2" in per_date.columns:
            both = per_date[["swot_slope", "swot_slope2"]].dropna()
            if len(both) > 3:
                print(
                    f"slope vs slope2: correlation {both.corr().iloc[0, 1]:.2f}, "
                    f"median ratio slope2/slope {(both['swot_slope2'] / both['swot_slope']).median():.2f}"
                )
        print(f"\nSaved -> {os.path.join(RESULTS_DIR, 'reach_slope_per_date.csv')}")
