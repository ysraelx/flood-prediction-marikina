# scripts/find_replay_dates.py
# Lists the days in the TEST period (2025-09-01 to 2026-06-30) when the 4 evaluated stations
# reached Critical or Alert, with stuck-sensor hours removed. Use it to pick hours for the
# dashboard replay. It reads the stored CSV only. It trains nothing and changes nothing.
#
# RUN (project root, venv active):
#   python scripts\find_replay_dates.py
#
# "try as_of" is 3 hours before the first Alert or Critical hour of that day. Type it into the
# replay box, then look at the 3 h forecast (and the 1 h and 6 h ones).

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pandas as pd

from src.data import stale

DATA = os.path.join('data', 'processed', 'combined', 'water_level_hourly.csv')
EVALUATED = ['Sto Nino', 'Rodriguez', 'San Mateo-1', 'Burgos']
TEST_START = pd.Timestamp('2025-09-01')
TEST_END = pd.Timestamp('2026-06-30 23:00')

wl = pd.read_csv(DATA, parse_dates=['datetime'])
rows = []
for st in EVALUATED:
    flagged = pd.DatetimeIndex(list(stale.flagged_times(wl, st)))
    d = wl[wl['station_name'] == st].drop_duplicates('datetime')
    d = d[(d['datetime'] >= TEST_START) & (d['datetime'] <= TEST_END)]
    d = d[~d['datetime'].isin(flagged)]
    d = d[d['risk_class'].isin(['Alert', 'Critical'])]
    if d.empty:
        continue
    d = d.assign(day=d['datetime'].dt.date)
    for day, g in d.groupby('day'):
        peak = g.loc[g['water_level'].idxmax()]
        first = g['datetime'].min()
        rows.append({
            'station': st,
            'date': str(day),
            'critical_h': int((g['risk_class'] == 'Critical').sum()),
            'alert_h': int((g['risk_class'] == 'Alert').sum()),
            'peak_m': round(float(peak['water_level']), 2),
            'peak_time': peak['datetime'].strftime('%Y-%m-%d %H:%M'),
            'try as_of': (first - pd.Timedelta(hours=3)).strftime('%Y-%m-%d %H:%M'),
        })

out = pd.DataFrame(rows)
if out.empty:
    print("No Alert or Critical hours found in the test period after removing stuck readings.")
    sys.exit(0)

crit = out[out['critical_h'] > 0].sort_values(['date', 'station'])
print(f"\n=== Days with Critical hours (test period, stuck readings removed): {len(crit)} station-days ===")
print(crit.to_string(index=False) if len(crit) else "none")

alert = out[out['critical_h'] == 0].sort_values('peak_m', ascending=False)
print(f"\n=== Alert-only days: {len(alert)} station-days. Top 15 by peak level ===")
print(alert.head(15).to_string(index=False))
print("\nDONE. Paste this output into the chat if you want help choosing.")