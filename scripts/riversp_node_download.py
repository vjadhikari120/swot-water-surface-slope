"""SWOT RiverSP NODE — Full Pipeline
Download (Version C + D) -> Extract -> Clip to AOI -> Combine
"""

import glob
import os
import zipfile

import earthaccess
import geopandas as gpd
import pandas as pd
from tqdm import tqdm

# 0. SETTINGS
DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

AOI_SHP_PATH = os.path.join(DATA_DIR, "psscenes_and_swot", "aoi", "new_aoi.shp")

CENTER_LAT, CENTER_LON = 27.71, 84.42  # rough center for the search bbox
SEARCH_BUFFER = 0.3  # degrees — generous, for the NASA search only

BASE_DIR = os.path.join(DATA_DIR, "psscenes_and_swot", "swot_riverSP_node")
ZIP_DIR = os.path.join(BASE_DIR, "zips")
EXTRACT_DIR = os.path.join(BASE_DIR, "extracted")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

for d in [BASE_DIR, ZIP_DIR, EXTRACT_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

search_bbox = (
    CENTER_LON - SEARCH_BUFFER,
    CENTER_LAT - SEARCH_BUFFER,
    CENTER_LON + SEARCH_BUFFER,
    CENTER_LAT + SEARCH_BUFFER,
)

# 1. LOAD AOI (used for the real clip, not just the search)
aoi_gdf = gpd.read_file(AOI_SHP_PATH)
if aoi_gdf.crs is None:
    raise SystemExit(f"AOI file has no CRS defined: {AOI_SHP_PATH}")
aoi_gdf_4326 = aoi_gdf.to_crs("EPSG:4326")
aoi_union_4326 = aoi_gdf_4326.geometry.union_all()
print(f"AOI loaded. Bounds (lon/lat): {aoi_gdf_4326.total_bounds}")

# 2. AUTHENTICATE
auth = earthaccess.login()

# 3. SEARCH — Version C (through ~May 5, 2025) + Version D (May 6, 2025 onward)
results_C = earthaccess.search_data(
    short_name="SWOT_L2_HR_RiverSP_node_2.0",
    temporal=("2023-01-01", "2025-05-05"),
    bounding_box=search_bbox,
)

results_D = earthaccess.search_data(
    short_name="SWOT_L2_HR_RiverSP_node_D",
    temporal=("2025-05-06", "2026-08-11"),
    bounding_box=search_bbox,
)

print(f"Version C granules: {len(results_C)}")
print(f"Version D granules: {len(results_D)}")

all_results = results_C + results_D
print(f"Total node granules found: {len(all_results)}")

if len(all_results) == 0:
    raise SystemExit("0 granules found — check bbox/date range before proceeding.")

# 4. DOWNLOAD
files = earthaccess.download(all_results, local_path=ZIP_DIR)
print(f"Downloaded {len(files)} files to {ZIP_DIR}")

# 5. EXTRACT (zip -> per-granule subfolder)
zip_files = glob.glob(os.path.join(ZIP_DIR, "*.zip"))
nc_or_direct = glob.glob(os.path.join(ZIP_DIR, "*.shp"))  # in case any came unzipped
print(f"\nFound {len(zip_files)} zip files to extract")

failed_zips = []
for z in tqdm(zip_files, desc="Extracting"):
    name = os.path.splitext(os.path.basename(z))[0]
    out_subdir = os.path.join(EXTRACT_DIR, name)
    os.makedirs(out_subdir, exist_ok=True)
    try:
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(out_subdir)
    except zipfile.BadZipFile:
        failed_zips.append(z)

if failed_zips:
    print(f"{len(failed_zips)} zip(s) failed to extract:")
    for f in failed_zips:
        print(" ", f)

# 6. LOAD ALL NODE SHAPEFILES, CLIP TO AOI, COMBINE
shp_files = glob.glob(os.path.join(EXTRACT_DIR, "**", "*node*.shp"), recursive=True)
shp_files = sorted(set(shp_files))
print(f"\nFound {len(shp_files)} node shapefiles to process")

records = []
skipped = 0

for shp_path in tqdm(shp_files, desc="Clipping to AOI"):
    try:
        gdf = gpd.read_file(shp_path)
    except Exception as e:
        print(f"  Skipped (unreadable): {os.path.basename(shp_path)} -> {e}")
        skipped += 1
        continue

    if gdf.empty:
        skipped += 1
        continue

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_string() != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")

    # precise AOI polygon clip
    clipped = gdf[gdf.geometry.within(aoi_union_4326)]

    if clipped.empty:
        skipped += 1
        continue

    clipped = clipped.copy()
    clipped["source_file"] = os.path.basename(shp_path)
    records.append(clipped)

print(f"\n{len(records)} granules had nodes inside the AOI")
print(f"{skipped} granules skipped (empty / unreadable / no nodes in AOI)")

if not records:
    raise SystemExit(
        "No node points found within the AOI across any granule. "
        "Check AOI location/size and the search bbox/date range."
    )

# 7. COMBINE AND EXPORT
combined = pd.concat(records, ignore_index=True)
combined_gdf = gpd.GeoDataFrame(combined, geometry="geometry", crs="EPSG:4326")

time_col = "time_str" if "time_str" in combined_gdf.columns else "time"
if time_col in combined_gdf.columns:
    combined_gdf[time_col] = pd.to_datetime(combined_gdf[time_col], errors="coerce")
    combined_gdf = combined_gdf.sort_values(time_col).reset_index(drop=True)

print(f"\nTotal node observations within AOI, all dates combined: {len(combined_gdf)}")

# Export: GeoPackage (recommended primary output)
gpkg_out = os.path.join(RESULTS_DIR, "narayani_node_points_AOI_all_dates.gpkg")
combined_gdf.to_file(gpkg_out, driver="GPKG", layer="node_points")
print(f"Saved GeoPackage -> {gpkg_out}")


# Export: Shapefile (field-name-safe)
def make_shp_safe_columns(gdf_in):
    rename_map = {}
    seen = set()
    for col in gdf_in.columns:
        if col == "geometry":
            continue
        base = col[:10]
        name = base
        i = 1
        while name in seen:
            suffix = f"_{i}"
            name = base[: 10 - len(suffix)] + suffix
            i += 1
        seen.add(name)
        rename_map[col] = name
    return gdf_in.rename(columns=rename_map), rename_map


gdf_shp, field_map = make_shp_safe_columns(combined_gdf)
shp_out = os.path.join(RESULTS_DIR, "narayani_node_points_AOI_all_dates.shp")
try:
    gdf_shp.to_file(shp_out, driver="ESRI Shapefile")
    pd.DataFrame(
        [{"original_field": k, "shapefile_field": v} for k, v in field_map.items()]
    ).to_csv(os.path.join(RESULTS_DIR, "_shapefile_field_name_map.csv"), index=False)
    print(f"Saved Shapefile -> {shp_out}")
except Exception as e:
    print(f"Shapefile export failed (likely too large or field issue): {e}")

# Export: CSV (full field names, no geometry)
csv_out = os.path.join(RESULTS_DIR, "narayani_node_points_AOI_all_dates.csv")
combined_gdf.drop(columns="geometry").to_csv(csv_out, index=False)
print(f"Saved CSV -> {csv_out}")

print(
    f"\nDone. {len(combined_gdf)} node observations within AOI across "
    f"{combined_gdf[time_col].dt.date.nunique() if time_col in combined_gdf.columns else 'N/A'} unique dates."
)
