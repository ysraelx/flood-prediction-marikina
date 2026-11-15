# scripts/experiments/count_label_rows.py
# Counts rows per class in the fit window and the validation window.
# RUN: python scripts\experiments\count_label_rows.py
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
OUT = os.path.join('models', 'rf', 'label_row_counts.csv')
FIT_END = pd.Timestamp('2025-06-30 23:59:59')
VAL_START = pd.Timestamp('2025-07-01')
VAL_END = pd.Timestamp('2025-08-30 23:59:59')
CLASSES = ['Normal', 'Alert', 'Critical']


def main():
    elig = pd.read_csv(ELIG)
    stations = elig.loc[elig['eligible'].astype(bool), 'station'].tolist()
    rows = []
    for st in stations:
        safe = st.replace(' ', '_').replace('-', '_')
        for h in [1, 3, 6]:
            d = np.load(os.path.join(FEAT_DIR, f"{safe}_h{h}.npz"), allow_pickle=True)
            dts = pd.DatetimeIndex(d['datetimes'])
            y = np.asarray(d['y_labels']).astype(str)
            ok = (~d['is_holdout'].astype(bool)) & d['keep'].astype(bool)
            fit = ok & np.asarray(dts <= FIT_END)
            val = ok & np.asarray((dts >= VAL_START) & (dts <= VAL_END))
            rec = {'station': st, 'horizon': h}
            for name, m in (('fit', fit), ('val', val)):
                for c in CLASSES:
                    rec[f'{name}_{c}'] = int(((y == c) & m).sum())
            rows.append(rec)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("\nTOTALS")
    print(df[[c for c in df.columns if c.startswith(('fit_', 'val_'))]].sum())
    df.to_csv(OUT, index=False)
    print("Saved", OUT)


if __name__ == "__main__":
    main()