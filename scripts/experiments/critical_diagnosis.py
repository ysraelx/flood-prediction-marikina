# scripts/experiments/critical_diagnosis.py
# Diagnosis only. Tunes nothing, changes no design.
# Part 1: which Critical test rows design 1 misses (seeds 1 to 5).
# Part 2: validation-only table of the Critical decision threshold (tau).
# RUN: python scripts\experiments\critical_diagnosis.py

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

import m4_revision as mr
import m1_m2_repeat as rep

SEEDS = [1, 2, 3, 4, 5]
MODELS = (('M1', 'M3r'), ('M2', 'M4r'))
OUT_MISSED = os.path.join('models', 'rf', 'missed_critical_rows.csv')
OUT_SUMMARY = os.path.join('models', 'rf', 'missed_critical_summary.csv')
OUT_TAU = os.path.join('models', 'rf', 'val_tau_table_design1.csv')


def part1(data):
    rows = []
    for (st, h), d in data.items():
        safe = st.replace(' ', '_').replace('-', '_')
        z = np.load(os.path.join(mr.FEAT_DIR, f"{safe}_h{h}.npz"), allow_pickle=True)
        dts = pd.DatetimeIndex(z['datetimes'])[d['test']]
        y = d['y'][d['test']]
        crit = np.where(y == 'Critical')[0]
        if len(crit) == 0:
            continue
        pred_minus_c = d['c1'][d['test']][:, 1]
        cur_minus_c = d['c1'][d['test']][:, 2]
        for paper, which in MODELS:
            for seed in SEEDS:
                P = rep.fit_predict(which, d, seed)
                pred = mr.decide(P, rep.TAU)
                for i in crit:
                    rows.append({'station': st, 'horizon': h, 'target_time': dts[i],
                                 'model': paper, 'seed': seed,
                                 'predicted_class': pred[i],
                                 'p_critical': round(float(P[i, 2]), 4),
                                 'predicted_minus_critical_m': round(float(pred_minus_c[i]), 3),
                                 'current_minus_critical_m': round(float(cur_minus_c[i]), 3),
                                 'caught': int(pred[i] == 'Critical')})
        print(f"part 1 done: {st} h{h}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_MISSED, index=False)
    df['date'] = pd.to_datetime(df['target_time']).dt.date
    s = (df.groupby(['station', 'date', 'horizon', 'model'])
           .agg(rows=('caught', 'size'), caught=('caught', 'sum'),
                mean_p_critical=('p_critical', 'mean'),
                mean_pred_minus_critical_m=('predicted_minus_critical_m', 'mean'))
           .reset_index())
    s['share_caught'] = (s['caught'] / s['rows']).round(3)
    s.to_csv(OUT_SUMMARY, index=False)
    pd.set_option('display.width', 220, 'display.max_columns', 30, 'display.max_rows', 200)
    print("\n=== Critical test rows: caught per station, date, horizon, model (seeds 1-5 pooled) ===")
    print(s.to_string(index=False))


def part2(data):
    cfg = dict(mr.ORIG, c1=1, cw='balanced_subsample', leaf=5, k=5)
    out = []
    for paper, which in MODELS:
        y, P = mr.run(cfg, which, data, 'val')
        n_crit = int((y == 'Critical').sum())
        for tau in [round(0.05 * i, 2) for i in range(1, 20)]:
            pred = mr.decide(P, tau)
            cm = confusion_matrix(y, pred, labels=mr.CLASSES)
            caught = int(cm[2, 2])
            false = int(cm[:2, 2].sum())
            prec = caught / (caught + false) if (caught + false) else 0.0
            rec = caught / n_crit if n_crit else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            out.append({'model': paper, 'tau': tau, 'val_critical_rows': n_crit,
                        'caught': caught, 'false_critical_alarms': false,
                        'precision': round(prec, 4), 'recall': round(rec, 4),
                        'f1': round(f1, 4)})
    df = pd.DataFrame(out)
    df.to_csv(OUT_TAU, index=False)
    pd.set_option('display.width', 220, 'display.max_rows', 200)
    print("\n=== VALIDATION ONLY: Critical decision threshold (design 1 inputs) ===")
    print(df.to_string(index=False))


def main():
    data = mr.load_all()
    part2(data)   # validation only
    part1(data)   # diagnosis of the test rows, nothing is tuned from it


if __name__ == "__main__":
    main()