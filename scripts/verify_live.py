# scripts/verify_live.py
# Tests the LIVE cleaning path on a PAST period where you already have stored hourly data.
# It asks PAGASA for 2026-11-06 to 2026-11-08 (3 windows of 24 h per station), cleans the
# readings with the live code, and compares the hourly values with
# data\processed\combined (the data the study used). They should be identical.
# It does not change any of your files (it writes only to data\live\_verify).
#
# RUN (project root, venv active):
#   python scripts\verify_live.py
# Takes about 1 minute (42 requests with a 1.5 s delay).

import os
import sys
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd

from src.data import live_source as L

STORED_WL = os.path.join('data', 'processed', 'combined', 'water_level_hourly.csv')
STORED_RF = os.path.join('data', 'processed', 'combined', 'rainfall_hourly.csv')
END = datetime(2026, 11, 8, 23, 50)
N_QUERIES = 3
# Ignore the first and last 6 hours: the edges of a short window have no neighbours to interpolate from
EDGE = pd.Timedelta(hours=6)


def main():
    print(f"Asking PAGASA for {N_QUERIES} windows ending {END:%Y-%m-%d %H:%M} ...")
    wl_h, rf_h, ok, failed = L.fetch_hourly(END, N_QUERIES, os.path.join('data', 'live', '_verify'))
    print(f"requests ok={ok} failed={failed}")
    if failed:
        print("WARNING: some requests failed, so some hours may be missing.")

    lo = pd.Timestamp(END).floor('D') - pd.Timedelta(days=N_QUERIES - 1) + EDGE
    hi = pd.Timestamp(END).floor('h') - EDGE
    st_wl = pd.read_csv(STORED_WL, parse_dates=['datetime'])
    st_rf = pd.read_csv(STORED_RF, parse_dates=['datetime'])
    bad = False

    print("\n=== Water level (live path vs stored study data) ===")
    for name in L.WL_STATIONS:
        a = wl_h[(wl_h['station_name'] == name) & wl_h['datetime'].between(lo, hi)]
        b = st_wl[(st_wl['station_name'] == name) & st_wl['datetime'].between(lo, hi)]
        m = a.merge(b, on='datetime', suffixes=('_live', '_stored'))
        only_live = len(a) - len(m)
        only_stored = len(b) - len(m)
        if len(m) == 0:
            print(f"  {name:<14} no hours to compare")
            bad = True
            continue
        d = float(np.abs(m['water_level_live'] - m['water_level_stored']).max())
        cls = int((m['risk_class_live'] != m['risk_class_stored']).sum())
        flag = 'OK' if d < 1e-6 and cls == 0 and only_live == 0 and only_stored == 0 else 'DIFFERENT'
        if flag != 'OK':
            bad = True
        print(f"  {name:<14} compared={len(m):>3} hours | max level diff={d:.2e} m | "
              f"class differences={cls} | only in live={only_live} | only in stored={only_stored} -> {flag}")

    print("\n=== Rainfall (live path vs stored study data) ===")
    for name in sorted(rf_h['station_name'].unique()):
        a = rf_h[(rf_h['station_name'] == name) & rf_h['datetime'].between(lo, hi)]
        b = st_rf[(st_rf['station_name'] == name) & st_rf['datetime'].between(lo, hi)]
        m = a.merge(b, on='datetime', suffixes=('_live', '_stored'))
        only_live = len(a) - len(m)
        only_stored = len(b) - len(m)
        if len(m) == 0:
            print(f"  {name:<24} no hours to compare")
            bad = True
            continue
        d = float(np.abs(m['rainfall_mm_live'] - m['rainfall_mm_stored']).max())
        flag = 'OK' if d < 1e-6 and only_live == 0 and only_stored == 0 else 'DIFFERENT'
        if flag != 'OK':
            bad = True
        print(f"  {name:<24} compared={len(m):>3} hours | max diff={d:.2e} mm | "
              f"only in live={only_live} | only in stored={only_stored} -> {flag}")

    print("\nRESULT:", "FAIL (paste this output into the chat)" if bad else "PASS")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()