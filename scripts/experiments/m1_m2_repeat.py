# scripts/experiments/m1_m2_repeat.py
# 20-run evaluation of paper M1 (old M3r, no H_aug) and paper M2 (old M4r, PCA on H_aug).
# Plan: scripts\experiments\M4_REPEAT_PLAN.txt. Design fixed, seeds 1 to 20, run once.
# RUN: python scripts\experiments\m1_m2_repeat.py

import os
import sys
import time
import tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix

import m4_revision as mr
from src.models.rf_comparison import RF_PARAMS

SEEDS = list(range(1, 21))
TAU = 0.45
CLASSES = mr.CLASSES
MODELS = (('M1', 'M3r'), ('M2', 'M4r'))     # (paper name, name used in m4_revision.py)
N_PCA = 5

OUT_RUNS = os.path.join('models', 'rf', 'm1_m2_repeat_runs.csv')
OUT_SUM = os.path.join('models', 'rf', 'm1_m2_repeat_summary.csv')
OUT_CM = os.path.join('models', 'rf', 'm1_m2_repeat_confusion_mean.csv')


def fit_predict(which, d, seed):
    X = np.hstack([d['base'], d['c1']])               # base + threshold distances
    xtr, xte = X[d['all']], X[d['test']]
    if which == 'M4r':
        pca = PCA(n_components=N_PCA, random_state=seed)
        xtr = np.hstack([xtr, pca.fit_transform(d['H'][d['all']])])
        xte = np.hstack([xte, pca.transform(d['H'][d['test']])])
    params = dict(RF_PARAMS)
    params['min_samples_leaf'] = 5
    params['max_features'] = 'sqrt'
    params['class_weight'] = 'balanced_subsample'
    params['random_state'] = seed
    rf = RandomForestClassifier(**params).fit(xtr, d['y'][d['all']])
    pr = rf.predict_proba(xte)
    P = np.zeros((pr.shape[0], 3))
    for i, c in enumerate(rf.classes_):
        P[:, CLASSES.index(c)] = pr[:, i]
    return P


def run_model(which, data, seed):
    ys, Ps = [], []
    for k in data:
        d = data[k]
        ys.append(d['y'][d['test']])
        Ps.append(fit_predict(which, d, seed))
    return np.concatenate(ys), np.vstack(Ps)


def metrics_row(paper, seed, y, P, seconds, peak_mb):
    pred = mr.decide(P, TAU)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
    cm = confusion_matrix(y, pred, labels=CLASSES)
    row = {'model': paper, 'seed': seed, 'accuracy': accuracy_score(y, pred)}
    for i, c in enumerate(CLASSES):
        row[f'precision_{c}'] = pr[i]
        row[f'recall_{c}'] = rc[i]
        row[f'f1_{c}'] = f1[i]
    row['critical_caught'] = int(cm[2, 2])
    row['critical_total'] = int(cm[2].sum())
    row['false_critical_alarms'] = int(cm[:2, 2].sum())
    for i, a in enumerate(CLASSES):
        for j, b in enumerate(CLASSES):
            row[f'cm_{a}_as_{b}'] = int(cm[i, j])
    row['time_seconds'] = seconds
    row['peak_memory_mb'] = peak_mb
    return row


def main():
    for p in (OUT_RUNS, OUT_SUM, OUT_CM):
        if os.path.exists(p):
            raise SystemExit(f"{p} already exists. The plan says the run is executed once. "
                             "Do not overwrite; ask before rerunning.")

    print("RF_PARAMS from src.models.rf_comparison:", RF_PARAMS)
    if RF_PARAMS.get('n_estimators') != 200:
        print("WARNING: n_estimators is not 200. Tell the assistant before using these results.")

    data = mr.load_all()
    rows = []
    start_all = time.time()
    for seed in SEEDS:
        for paper, which in MODELS:
            # timing pass (no memory tracing, so the time is not inflated)
            t0 = time.perf_counter()
            y, P = run_model(which, data, seed)
            secs = time.perf_counter() - t0
            # memory pass (same seed, same result, traced)
            tracemalloc.start()
            run_model(which, data, seed)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            row = metrics_row(paper, seed, y, P, secs, peak / (1024 * 1024))
            rows.append(row)
            print(f"seed {seed:>2} {paper}: acc={row['accuracy']:.4f} "
                  f"critF1={row['f1_Critical']:.4f} critP={row['precision_Critical']:.4f} "
                  f"critR={row['recall_Critical']:.4f} caught={row['critical_caught']}/"
                  f"{row['critical_total']} false={row['false_critical_alarms']} "
                  f"time={secs:.1f}s mem={row['peak_memory_mb']:.0f}MB")
        pd.DataFrame(rows).to_csv(OUT_RUNS, index=False)   # saved after every seed
    print(f"\nAll 20 seeds done in {(time.time() - start_all) / 60:.1f} minutes.")

    runs = pd.DataFrame(rows)
    runs.to_csv(OUT_RUNS, index=False)

    skip = {'model', 'seed'}
    metric_cols = [c for c in runs.columns if c not in skip and not c.startswith('cm_')
                   and c != 'critical_total']
    summ = []
    for paper, _ in MODELS:
        sub = runs[runs['model'] == paper]
        for c in metric_cols:
            summ.append({'model': paper, 'metric': c, 'mean': sub[c].mean(),
                         'sd': sub[c].std(ddof=1), 'min': sub[c].min(), 'max': sub[c].max()})
    sdf = pd.DataFrame(summ)
    sdf.to_csv(OUT_SUM, index=False)

    cm_rows = []
    for paper, _ in MODELS:
        sub = runs[runs['model'] == paper]
        for a in CLASSES:
            r = {'model': paper, 'true': a}
            for b in CLASSES:
                r[f'pred_{b}'] = round(sub[f'cm_{a}_as_{b}'].mean(), 1)
            cm_rows.append(r)
    pd.DataFrame(cm_rows).to_csv(OUT_CM, index=False)

    print("\n=== SUMMARY over 20 runs (mean, SD, min, max) ===")
    pd.set_option('display.width', 200)
    for paper, _ in MODELS:
        print(f"\n{paper}")
        print(sdf[sdf['model'] == paper].drop(columns='model').round(4).to_string(index=False))

    print("\n=== Benchmarks (number of runs meeting each, out of 20) ===")
    for paper, _ in MODELS:
        sub = runs[runs['model'] == paper]
        print(f"{paper}: Accuracy >= 0.85: {int((sub['accuracy'] >= 0.85).sum())}/20 | "
              f"Critical Recall >= 0.85: {int((sub['recall_Critical'] >= 0.85).sum())}/20")

    print("\n=== Mean confusion matrices (rows true, cols predicted: Normal/Alert/Critical) ===")
    print(pd.DataFrame(cm_rows).to_string(index=False))

    print("\n=== M2 against M1, description only (same seeds) ===")
    a = runs[runs['model'] == 'M1'].set_index('seed')
    b = runs[runs['model'] == 'M2'].set_index('seed')
    for col in ('f1_Critical', 'precision_Critical', 'recall_Critical'):
        ahead = int((b[col] > a[col]).sum())
        tied = int((b[col] == a[col]).sum())
        print(f"{col}: M2 ahead in {ahead} seeds, tied in {tied}, M1 ahead in "
              f"{20 - ahead - tied}")

    print("\nSaved:", OUT_RUNS, OUT_SUM, OUT_CM)


if __name__ == "__main__":
    main()