# scripts/experiments/preprocess_holdout.py
# Turns the raw 10-minute holdout files (2026-07-01 to 2026-11-08) into hourly files
# using the SAME functions as src/data/preprocessor.py, then writes combined files.
# Your original files in data/processed are NOT modified.
# RUN: python scripts\experiments\preprocess_holdout.py

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd
from src.data import preprocessor as P

RAW_WL = os.path.join('data', 'raw', 'holdout_2026', 'water_level_holdout.csv')
RAW_RF = os.path.join('data', 'raw', 'holdout_2026', 'rainfall_holdout.csv')
OLD_WL = os.path.join('data', 'processed', 'water_level_hourly.csv')
OLD_RF = os.path.join('data', 'processed', 'rainfall_hourly.csv')
HOLD_DIR = os.path.join('data', 'processed', 'holdout')
COMB_DIR = os.path.join('data', 'processed', 'combined')
RENAME = {'Sto.Nino(2nd)': 'Sto Nino'}
EXPECTED_HOURS = 131 * 24  # 3144 per station


def main():
    os.makedirs(HOLD_DIR, exist_ok=True)
    os.makedirs(COMB_DIR, exist_ok=True)
    old_wl = pd.read_csv(OLD_WL, parse_dates=['datetime'])
    old_rf = pd.read_csv(OLD_RF, parse_dates=['datetime'])

    # ---- water level: same steps as run_preprocessing() ----
    wl_raw = P.load_water_level(RAW_WL)
    wl_raw['station_name'] = wl_raw['station_name'].replace(RENAME)
    unknown = set(wl_raw['station_name']) - set(P.THRESHOLDS)
    if unknown:
        raise SystemExit(f"STOP: unknown water-level station names: {unknown}")
    wl_raw['water_level'] = wl_raw['water_level'].replace(0.0, np.nan)

    rf_raw = P.load_rainfall(RAW_RF)
    unknown_rf = set(rf_raw['station_name']) - set(old_rf['station_name'])
    if unknown_rf:
        raise SystemExit(f"STOP: unknown rainfall station names: {unknown_rf}")

    wl_h = P.resample_water_level(wl_raw)
    rf_h = P.resample_rainfall(rf_raw)
    wl_h = P.interpolate_gaps(wl_h, 'water_level', max_gap_hours=3)
    rf_h = P.interpolate_gaps(rf_h, 'rainfall_mm', max_gap_hours=3)
    wl_h = wl_h.dropna(subset=['water_level'])
    rf_h = rf_h.dropna(subset=['rainfall_mm'])
    wl_h = P.add_risk_labels(wl_h)
    wl_h = wl_h.sort_values(['station_name', 'datetime']).reset_index(drop=True)
    rf_h = rf_h.sort_values(['station_name', 'datetime']).reset_index(drop=True)

    wl_h.to_csv(os.path.join(HOLD_DIR, 'water_level_hourly_holdout.csv'), index=False)
    rf_h.to_csv(os.path.join(HOLD_DIR, 'rainfall_hourly_holdout.csv'), index=False)

    # ---- combined = old + holdout (no duplicates) ----
    wl_c = pd.concat([old_wl, wl_h[old_wl.columns]], ignore_index=True)
    rf_c = pd.concat([old_rf, rf_h[old_rf.columns]], ignore_index=True)
    wl_c = wl_c.drop_duplicates(['station_name', 'datetime']).sort_values(
        ['station_name', 'datetime']).reset_index(drop=True)
    rf_c = rf_c.drop_duplicates(['station_name', 'datetime']).sort_values(
        ['station_name', 'datetime']).reset_index(drop=True)
    wl_c.to_csv(os.path.join(COMB_DIR, 'water_level_hourly.csv'), index=False)
    rf_c.to_csv(os.path.join(COMB_DIR, 'rainfall_hourly.csv'), index=False)

    print("\n" + "=" * 70)
    print("HOLDOUT HOURLY WATER LEVEL (expected up to", EXPECTED_HOURS, "hours per station)")
    for st, g in wl_h.groupby('station_name'):
        print(f"  {st:<14} hours={len(g):>5}  missing={EXPECTED_HOURS - len(g):>5}  "
              f"{g['datetime'].min():%Y-%m-%d %H:%M} -> {g['datetime'].max():%Y-%m-%d %H:%M}")
    print("\nHOLDOUT HOURLY RAINFALL")
    for st, g in rf_h.groupby('station_name'):
        print(f"  {st:<22} hours={len(g):>5}  missing={EXPECTED_HOURS - len(g):>5}")
    print("\nOLD DATA ENDS (per station) vs HOLDOUT STARTS:")
    for st in sorted(old_wl['station_name'].unique()):
        a = old_wl[old_wl['station_name'] == st]['datetime'].max()
        b = wl_h[wl_h['station_name'] == st]['datetime'].min()
        print(f"  {st:<14} old ends {a:%Y-%m-%d %H:%M} | holdout starts {b:%Y-%m-%d %H:%M}")
    print("\nCombined files written to", COMB_DIR)
    print("Combined water level rows:", len(wl_c), "| rainfall rows:", len(rf_c))
    print("=" * 70)


if __name__ == "__main__":
    main()