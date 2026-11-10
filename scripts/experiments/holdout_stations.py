# scripts/experiments/holdout_stations.py
# Applies the PRE-REGISTERED station rule: a station is eligible only if >= 50% of
# its hours are non-stale (stale = inside a run of >= 48 identical hourly readings),
# in BOTH the pre-holdout data and the holdout window. No models are used.
# RUN (after preprocess_holdout.py): python scripts\experiments\holdout_stations.py

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'experiments'))
os.chdir(ROOT)

import numpy as np
import pandas as pd
import flatline_check as F

COMBINED = os.path.join('data', 'processed', 'combined', 'water_level_hourly.csv')
HOLD_START = pd.Timestamp('2026-07-01')
MIN_NONSTALE = 50.0
FLAT_HOURS = 48


def nonstale_share(valid, stale, mask):
    n = int((valid & mask).sum())
    if n == 0:
        return None, 0
    return 100.0 * (1 - (stale & valid & mask).sum() / n), n


def main():
    wl = pd.read_csv(COMBINED, parse_dates=['datetime'])
    rows = []
    for st in F.STATIONS:
        s = F.hourly_series(st, wl)
        valid = s.notna().values
        stale = s.index.isin(F.flagged_times(st, FLAT_HOURS, wl))
        pre, n_pre = nonstale_share(valid, stale, np.asarray(s.index < HOLD_START))
        hold, n_hold = nonstale_share(valid, stale, np.asarray(s.index >= HOLD_START))
        ok = (pre is not None and hold is not None
              and pre >= MIN_NONSTALE and hold >= MIN_NONSTALE)
        rows.append({'station': st, 'pre_hours': n_pre, 'pre_nonstale_pct': pre,
                     'holdout_hours': n_hold, 'holdout_nonstale_pct': hold,
                     'eligible': ok})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join('data', 'processed', 'combined', 'station_eligibility.csv'),
               index=False)
    print("\nPRE-REGISTERED STATION RULE: non-stale >= 50% in BOTH periods (flat >= 48 h)")
    print(out.round(1).to_string(index=False))
    print("\nEligible:", [r['station'] for r in rows if r['eligible']])
    print("Excluded:", [r['station'] for r in rows if not r['eligible']])


if __name__ == "__main__":
    main()