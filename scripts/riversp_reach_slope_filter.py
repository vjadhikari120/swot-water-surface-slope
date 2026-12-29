"""Keep the robust localized-slope overpasses (R2 >= 0.3 and a confidence interval that does not cross zero) and print summary statistics."""

import os

import pandas as pd

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

df = pd.read_csv(os.path.join(DATA_DIR, "psscenes_and_swot", "localized_slope_results.csv"))

# Robust subset: reasonable fit quality AND confidence interval doesn't straddle zero
robust = df[
    (df["r2"] >= 0.3)
    & (
        ((df["slope_ci_low"] > 0) & (df["slope_ci_high"] > 0))
        | ((df["slope_ci_low"] < 0) & (df["slope_ci_high"] < 0))
    )
].copy()

print(f"Robust overpasses: {len(robust)} / {len(df)}")
print(robust[["source_file", "slope", "r2"]].sort_values("source_file"))

print("\n--- Summary statistics (robust subset only) ---")
print(f"Median slope: {robust['slope'].median():.5f}")
print(f"Mean slope:   {robust['slope'].mean():.5f}")
print(f"Std dev:      {robust['slope'].std():.5f}")
print(f"N positive:   {(robust['slope'] > 0).sum()}")
print(f"N negative:   {(robust['slope'] < 0).sum()}")
