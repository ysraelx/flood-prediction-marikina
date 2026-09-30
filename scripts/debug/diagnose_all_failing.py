# scripts/debug/diagnose_all_failing.py
# Run from anywhere: python scripts/debug/diagnose_all_failing.py

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import pandas as pd

wl = pd.read_csv('data/processed/water_level_hourly.csv', parse_dates=['datetime'])

# The 4 stations with at least one R²-failing horizon
FAILING_STATIONS = ['Nangka', 'San Mateo-1', 'Montalban', 'Burgos']

for station in FAILING_STATIONS:
    s = wl[wl['station_name'] == station].sort_values('datetime')
    train = s[s['datetime'] < '2025-07-01']
    test  = s[s['datetime'] >= '2025-09-01']

    train_std = train['water_level'].std()
    test_std  = test['water_level'].std()
    ratio = test_std / train_std if train_std > 0 else float('nan')

    print(f"\n{station}")
    print(f"  Train WL std : {train_std:.4f}m")
    print(f"  Test  WL std : {test_std:.4f}m")
    print(f"  Test/Train variance ratio: {ratio:.3f}  "
          f"{'<-- test period unusually flat' if ratio < 0.6 else ''}")
    print(f"  Test WL range: {test['water_level'].min():.3f}m to {test['water_level'].max():.3f}m")