# scripts/experiments/count_holdout_critical.py
# Counts rows per class in the July-November 2026 data (is_holdout and keep).
# Counts only. Nothing is trained or scored.
# RUN: python scripts\experiments\count_holdout_critical.py

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd

FEAT_DIR = os.path.join('data', 'processed', 'holdout_features')
ELIG = os.path.join('data', 'processed', 'combined', 'station_eligibility.csv')


def main():
    elig = pd.read_csv(ELIG)
    stations = elig.loc[elig['eligible'].astype(bool), 'station'].tolist()
    rows = []
    for st in stations:
        safe = st.replace(' ', '_').replace('-', '_')
        for h in (1, 3, 6):
            z = np.load(os.path.join(FEAT_DIR, f"{safe}_h{h}.npz"), allow_pickle=True)
            dts = pd.DatetimeIndex(z['datetimes'])
            y = np.asarray(z['y_labels']).astype(str)
            sel = z['is_holdout'].astype(bool) & z['keep'].astype(bool)
            vc = pd.Series(y[sel]).value_counts()
            crit_days = sorted(set(dts[sel & (y == 'Critical')].date))
            rows.append({'station': st, 'horizon': h, 'rows': int(sel.sum()),
                         'Normal': int(vc.get('Normal', 0)),
                         'Alert': int(vc.get('Alert', 0)),
                         'Critical': int(vc.get('Critical', 0)),
                         'critical_days': ', '.join(str(x) for x in crit_days)})
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 220, 'display.max_columns', 20)
    print(df.to_string(index=False))
    print("\nTotal Critical rows (all stations and horizons):", int(df['Critical'].sum()))


if __name__ == "__main__":
    main()