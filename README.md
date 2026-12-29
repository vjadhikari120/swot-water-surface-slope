# SWOT water surface slope

Water-surface slope at the Devghat virtual station from SWOT, estimated three ways: the RiverSP reach product, pixel-cloud plane fits over a 1 km up / 1 km down window, and longer windows or binned profiles from 1 km upstream to the gauge. The scripts also audit coverage, filter losses and slope precision by season.

Part of the M.S. thesis on a SWOT-based virtual river gauging station on the Narayani (Gandaki) River at Devghat, Nepal.

## Scripts

| Script | What it does | Main outputs |
|---|---|---|
| `riversp_reach_slope.py` | Downloads RiverSP reach data (versions C and D), keeps the study reach, applies quality filters and writes one slope per date. | `reach_slope_per_date.csv`, all-observation table, time-series plot |
| `riversp_reach_slope_filter.py` | Selects the robust localized-slope overpasses (R2 >= 0.3, confidence interval not crossing zero) and prints summary statistics. | console summary |
| `riversp_reach_width_slope_wse.py` | Reads extracted RiverSP reach files and writes one row per date with slope, WSE and width. | `swot_reach_date_slope_wse_width.csv` |
| `riversp_node_download.py` | Downloads RiverSP node data, clips to the area of interest and combines all dates. | node points (CSV/GPKG/SHP) |
| `pixc_shapefile_transect_width.py` | Early approach: filters water and reliable-WSE pixels from PIXC point shapefiles and measures width and WSE on the ADCP transect. | `pixc_shp_width_by_date.csv` |
| `pixc_main_channel_slope.py` | Reads PIXC `.nc` directly, applies the pixel funnel, fits the plane WSE = a + b s + c n along the main channel (1 km up + 1 km down), tests window sensitivity and audits SWOT coverage and precision. | `wss_by_date.csv`, window sensitivity, funnel counts, audit tables and figures |
| `pixc_long_reach_slope.py` | Re-fits the plane over nested windows A to E (up to the gauge) from the same pixels, with block-bootstrap confidence intervals and sliding local slopes. | `slope_for_manning.csv`, reliable-gain table, local slopes, figures |
| `pixc_binned_slope_profile.py` | Bin-median WSE profile and slope at each distance, comparing loose and tight filtering of the same pixels. | bin profiles, local slopes, loose-vs-tight tables and figures |

## Data

Inputs live under `THESIS_DATA_DIR/psscenes_and_swot/`: PIXC granules (`swot_PIXC/zips`), the ADCP transect shapefile (`ADCP_shp`), the main-channel centreline (`aoi`) and RiverSP reach or node files. Downloads need an Earthdata login.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Python 3.10 or newer. Set `THESIS_DATA_DIR` to the folder that holds the input data
(default `./data`) and `THESIS_OUTPUT_DIR` where results are written (default `./outputs`).

## Usage

```bash
cd scripts
python pixc_main_channel_slope.py      # 1 km + 1 km window
python pixc_long_reach_slope.py        # long windows (imports pixc_main_channel_slope)
python pixc_binned_slope_profile.py    # binned profiles (imports pixc_main_channel_slope)
```
`pixc_long_reach_slope.py` and `pixc_binned_slope_profile.py` import `pixc_main_channel_slope.py`, so keep the three files in the same folder. Windows, filter thresholds and paths are in the `CONFIG` block at the top of each script.

## Author

Bijaya Adhikari, M.S. Geography and Anthropology, Louisiana State University.
