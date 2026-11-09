# scripts/experiments/flatline_check.py
# Finds "flatlines": runs of identical water-level readings (to 0.01 m) = stuck sensor.
# Reports, for every station, how much of the data is flat, the longest runs, how much
# of the Alert/Critical labels sit inside flatlines, and how much falls in the test period.
# Also provides flagged_times() used by fair_comparison.py --flat-hours.
# RUN: python scripts\experiments\flatline_check.py

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd

STATIONS = ['Sto Nino', 'Tumana Bridge', 'Rodriguez', 'Nangka', 'San Mateo-1', 'Montalban', 'Burgos']
WL_PATH = 'data/processed/water_level_hourly.csv'
TEST_START = pd.Timestamp('2025-09-01')


def hourly_series(station, wl=None):
    if wl is None:
        wl = pd.read_csv(WL_PATH, parse_dates=['datetime'])
    s = wl[wl['station_name'] == station].set_index('datetime')['water_level'].sort_index()
    s = s[~s.index.duplicated()]
    if s.empty:
        return s
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq='h'))


def flat_runs(s, min_hours, decimals=2):
    """Runs of identical rounded readings: list of (start, end, value, length_hours)."""
    v = s.round(decimals)
    same = v.eq(v.shift()) & v.notna()
    grp = (~same).cumsum()
    out = []
    for _, g in v.groupby(grp):
        if len(g) >= min_hours and g.iloc[0] == g.iloc[0]:
            out.append((g.index[0], g.index[-1], float(g.iloc[0]), len(g)))
    return out


def flagged_times(station, min_hours, wl=None):
    """All hourly timestamps that lie inside a flatline of >= min_hours."""
    runs = flat_runs(hourly_series(station, wl), min_hours)
    if not runs:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(np.concatenate(
        [pd.date_range(a, b, freq='h').values for a, b, _, _ in runs]))


def main():
    from src.data.preprocessor import assign_risk_class
    wl = pd.read_csv(WL_PATH, parse_dates=['datetime'])
    print("Share of hours inside a flatline (identical reading for >= N hours)")
    print(f"{'station':<14}{'hours':>7}{'>=24h':>8}{'>=48h':>8}{'>=72h':>8}{'>=168h':>8}"
          f"{'  Alert/Crit hrs in 48h-flat':>28}{'  flat hrs in test':>18}")
    details = []
    for st in STATIONS:
        s = hourly_series(st, wl)
        n = int(s.notna().sum())
        if n == 0:
            continue
        shares = {}
        for H in (24, 48, 72, 168):
            f = flagged_times(st, H, wl)
            shares[H] = 100.0 * s.index.isin(f)[s.notna().values].sum() / n
        f48 = flagged_times(st, 48, wl)
        lab = pd.Series([assign_risk_class(x, st) if x == x else None for x in s.values], index=s.index)
        risky = lab.isin(['Alert', 'Critical'])
        in_flat = risky & s.index.isin(f48)
        share_risky = 100.0 * in_flat.sum() / risky.sum() if risky.sum() else float('nan')
        flat_test = int(((s.index >= TEST_START) & s.index.isin(f48) & s.notna().values).sum())
        print(f"{st:<14}{n:>7}{shares[24]:>7.1f}%{shares[48]:>7.1f}%{shares[72]:>7.1f}%{shares[168]:>7.1f}%"
              f"{share_risky:>27.1f}%{flat_test:>18}")
        runs = sorted(flat_runs(s, 48), key=lambda r: -r[3])[:3]
        details.append((st, runs))
    print("\nLongest flatlines per station (start, end, value in m, hours):")
    for st, runs in details:
        for a, b, v, L in runs:
            print(f"  {st:<14}{a:%Y-%m-%d %H:%M} -> {b:%Y-%m-%d %H:%M}  {v:.2f} m  {L} h")
    print("\nRule chosen in advance: flatline = >= 48 h identical. Sensitivity: 24 h and 72 h.")


if __name__ == "__main__":
    main()