# scripts/verify_dashboard.py
# Checks that the one-window path used by the API gives the same answers as the
# batch path used for training and evaluation. Also reports how many stored windows
# are not 24 consecutive hours.
# RUN (after build_dashboard_models.py): python scripts\verify_dashboard.py

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd
from src.models import final_pipeline as fp
from src.models.lstm_model import LOOK_BACK

RNG = np.random.default_rng(0)
N_PER_COMBO = 20
TEST_START = pd.Timestamp('2025-09-01')
HOLD_START = pd.Timestamp('2026-07-01')


def main():
    all_ok = True
    for st in fp.EVALUATED_STATIONS:
        for h in fp.HORIZONS:
            sm = fp.load_station_model(st, h)
            rows = fp.build_rows(st, h)
            f, dts, df = rows['f'], rows['dts'], rows['df']

            Xrf_all = np.hstack([f['M1'], sm.pca.transform(f['H'])])
            P_all = fp.proba_in_class_order(sm.rf, Xrf_all)
            cls_all = fp.decide(P_all)

            # contiguity of the stored windows (information for the paper)
            starts = df['datetime'].values
            n_rows = len(dts)
            span = (starts[LOOK_BACK - 1: LOOK_BACK - 1 + n_rows]
                    - starts[0: n_rows]).astype('timedelta64[h]').astype(int)
            non_contig = float((span != LOOK_BACK - 1).mean())

            cand = np.where(np.asarray((dts >= TEST_START) & (dts < HOLD_START)))[0]
            pick = RNG.choice(cand, size=min(N_PER_COMBO, len(cand)), replace=False)
            max_dp, cls_ok = 0.0, 0
            for r in pick:
                i = LOOK_BACK + int(r)
                window = df.iloc[i - LOOK_BACK: i]
                res = fp.predict_window(sm, window)
                p1 = np.array([res['probabilities'][c] for c in fp.CLASSES])
                max_dp = max(max_dp, float(np.abs(p1 - P_all[r]).max()))
                cls_ok += int(res['risk_class'] == str(cls_all[r]))
            ok = cls_ok == len(pick) and max_dp < 0.02
            all_ok &= ok
            print(f"{st:<12} h{h}: {cls_ok}/{len(pick)} same class, max probability diff "
                  f"{max_dp:.4f}, windows not 24 consecutive hours: {100 * non_contig:.2f}%  "
                  f"-> {'OK' if ok else 'CHECK'}")

    print("\nRESULT:", "PASS" if all_ok else "FAIL (send this output to the assistant)")


if __name__ == "__main__":
    main()