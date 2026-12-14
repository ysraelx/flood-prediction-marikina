# scripts/experiments/m6_holdout_full.py
# Full report for the July to November 2026 hold-out rows (the only result in the paper).
# NO new tuning. It uses the SAME forests as m5a (same seeds 1 to 20, same settings) and
# the Critical thresholds (tau) chosen on validation data and stored in
# models/rf/m5a_tau_choice.csv. It adds what m5a did not save:
#   - Precision, Recall, F1 for Normal, Alert and Critical
#   - mean confusion matrices
#   - Critical Recall and false Critical alarms per station
#   - row counts per station, horizon and class
#   - one robustness line: Critical Recall without the 4 Burgos July hours
#     that were single-hour jumps not seen at other stations (12 rows)
#   - time (seconds) and peak memory (MB), same method as m1_m2_repeat.py
# It also checks that its Critical results are identical to m5a_runs.csv (same seeds).
# It never writes to the m5a or m1_m2_repeat output files. Run once.
#
# RUN (Command Prompt):
#   cd C:\Users\Mananquil\flood_prediction_system
#   venv\Scripts\activate
#   python scripts\experiments\m6_holdout_full.py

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
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import m4_revision as mr
from src.models.rf_comparison import RF_PARAMS

SEEDS = list(range(1, 21))
MEMORY_SEEDS = set(SEEDS)          # change to set(range(1, 6)) to save about 40% of the time
MODELS = (('M1', 'M3r'), ('M2', 'M4r'))   # (paper name, name in m4_revision.py)
CLASSES = mr.CLASSES
TARGET = 0.85
GRID_MIN = 0.05
JULY_CUTOFF = pd.Timestamp('2026-08-01')

EXPECTED_TAU = {('M1', 1): 0.50, ('M1', 3): 0.20, ('M1', 6): 0.05,
                ('M2', 1): 0.40, ('M2', 3): 0.15, ('M2', 6): 0.05}

TAU_CSV = os.path.join('models', 'rf', 'm5a_tau_choice.csv')
M5A_RUNS = os.path.join('models', 'rf', 'm5a_runs.csv')
OUT_RUNS = os.path.join('models', 'rf', 'm6_runs.csv')
OUT_SUM = os.path.join('models', 'rf', 'm6_summary.csv')
OUT_CM = os.path.join('models', 'rf', 'm6_confusion_mean.csv')
OUT_ROWS = os.path.join('models', 'rf', 'm6_rows.csv')


def safe_name(st):
    return st.replace(' ', '_').replace('-', '_').replace('.', '')


def load_taus():
    t = pd.read_csv(TAU_CSV)
    taus = {}
    for (m, h), g in t.groupby(['model', 'horizon']):
        ok = g.loc[g['recall'] >= TARGET, 'tau']
        taus[(m, int(h))] = round(float(ok.max()), 2) if len(ok) else GRID_MIN
    for k, v in EXPECTED_TAU.items():
        if abs(taus.get(k, -1.0) - v) > 1e-9:
            raise SystemExit(f"tau for {k} is {taus.get(k)} in the CSV but {v} in the paper notes. "
                             "Stop and tell the assistant.")
    return taus


def prepare(data):
    """Add the hold-out mask to every station-horizon and a mask for the 4 Burgos July hours."""
    meta = {}
    for (st, h), d in data.items():
        z = np.load(os.path.join(mr.FEAT_DIR, f"{st.replace(' ', '_').replace('-', '_')}_h{h}.npz"),
                    allow_pickle=True)
        hold = z['is_holdout'].astype(bool) & z['keep'].astype(bool)
        d['hold'] = hold
        y = np.asarray(d['y'][hold]).astype(str)
        dt = pd.to_datetime(pd.Series(z['datetimes'][hold]))
        excl = (y == 'Critical') & (st == 'Burgos') & (dt < JULY_CUTOFF).to_numpy()
        meta[(st, h)] = {'excl': excl}
    return meta


def fit_hold(which, d, seed):
    """Same training as m5a fit_both, but it predicts the hold-out rows only."""
    X = np.hstack([d['base'], d['c1']])
    tr = d['all']
    xtr = X[tr]
    xh = X[d['hold']]
    if which == 'M4r':
        pca = PCA(n_components=5, random_state=seed)
        xtr = np.hstack([xtr, pca.fit_transform(d['H'][tr])])
        xh = np.hstack([xh, pca.transform(d['H'][d['hold']])])
    params = dict(RF_PARAMS)
    params.update(min_samples_leaf=5, max_features='sqrt',
                  class_weight='balanced_subsample', random_state=seed)
    rf = RandomForestClassifier(**params).fit(xtr, d['y'][tr])
    pr = rf.predict_proba(xh)
    P = np.zeros((pr.shape[0], 3))
    for i, c in enumerate(rf.classes_):
        P[:, CLASSES.index(str(c))] = pr[:, i]
    return P


def fit_all(which, data, seed):
    return {key: fit_hold(which, d, seed) for key, d in data.items()}


def score(paper, seed, data, meta, Ps, taus, secs, peak_mb, stations):
    ys, ps, hs, sts, ex = [], [], [], [], []
    for key, d in data.items():
        st, h = key
        y = np.asarray(d['y'][d['hold']]).astype(str)
        pred = np.asarray(mr.decide(Ps[key], taus[(paper, h)])).astype(str)
        ys.append(y)
        ps.append(pred)
        hs.append(np.full(len(y), h))
        sts.append(np.full(len(y), st, dtype=object))
        ex.append(meta[key]['excl'])
    y, p, h = np.concatenate(ys), np.concatenate(ps), np.concatenate(hs)
    st_all, excl = np.concatenate(sts), np.concatenate(ex)

    cm = confusion_matrix(y, p, labels=CLASSES)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    crit, pc = (y == 'Critical'), (p == 'Critical')
    caught = int((crit & pc).sum())
    false = int((~crit & pc).sum())

    row = {'model': paper, 'seed': seed, 'accuracy': float((y == p).mean()), 'rows': int(len(y))}
    for i, c in enumerate(CLASSES):
        row[f'precision_{c}'] = float(pr[i])
        row[f'recall_{c}'] = float(rc[i])
        row[f'f1_{c}'] = float(f1[i])
    row['critical_total'] = int(crit.sum())
    row['critical_caught'] = caught
    row['false_critical_alarms'] = false
    for hh in (1, 3, 6):
        m = crit & (h == hh)
        row[f'recall_h{hh}'] = float((pc & m).sum() / m.sum()) if m.sum() else np.nan
    n_ex = int(excl.sum())
    c_ex = int((pc & excl).sum())
    row['excluded_rows'] = n_ex
    row['recall_without_july_burgos'] = ((caught - c_ex) / (crit.sum() - n_ex)
                                         if crit.sum() - n_ex else np.nan)
    for s in stations:
        m = st_all == s
        k = safe_name(s)
        ct = int((crit & m).sum())
        cc = int((crit & pc & m).sum())
        row[f'{k}_rows'] = int(m.sum())
        row[f'{k}_critical_total'] = ct
        row[f'{k}_critical_caught'] = cc
        row[f'{k}_recall_Critical'] = (cc / ct) if ct else np.nan
        row[f'{k}_false_critical_alarms'] = int((~crit & pc & m).sum())
        row[f'{k}_accuracy'] = float((y[m] == p[m]).mean()) if m.sum() else np.nan
    for i, a in enumerate(CLASSES):
        for j, b in enumerate(CLASSES):
            row[f'cm_{a}_as_{b}'] = int(cm[i, j])
    row['time_seconds'] = secs
    row['peak_memory_mb'] = peak_mb
    return row


def main():
    for p in (OUT_RUNS, OUT_SUM, OUT_CM, OUT_ROWS):
        if os.path.exists(p):
            raise SystemExit(f"{p} already exists. The run is executed once. Do not overwrite; ask first.")
    for p in (TAU_CSV, M5A_RUNS):
        if not os.path.exists(p):
            raise SystemExit(f"{p} not found. Run this from the project folder.")

    print("RF_PARAMS:", RF_PARAMS)
    if RF_PARAMS.get('n_estimators') != 200:
        print("WARNING: n_estimators is not 200. Tell the assistant before using these results.")

    taus = load_taus()
    print("Critical thresholds (tau) read from", TAU_CSV)
    for k in sorted(taus):
        print("  ", k, taus[k])

    data = mr.load_all()
    meta = prepare(data)
    stations = []
    for (st, h) in data:
        if st not in stations:
            stations.append(st)

    # ---- rows per station, horizon, class ----
    rows = []
    for (st, h), d in data.items():
        y = np.asarray(d['y'][d['hold']]).astype(str)
        r = {'station': st, 'horizon': h, 'rows': int(len(y))}
        for c in CLASSES:
            r[c] = int((y == c).sum())
        rows.append(r)
    rt = pd.DataFrame(rows)
    rt.to_csv(OUT_ROWS, index=False)
    pd.set_option('display.width', 220, 'display.max_rows', 400, 'display.max_columns', 80)
    print("\n=== Hold-out rows used (July to 8 November 2026, stale rows removed) ===")
    print(rt.to_string(index=False))
    print("Totals per horizon:")
    print(rt.groupby('horizon')[['rows'] + list(CLASSES)].sum().to_string())
    print("Totals: rows =", int(rt['rows'].sum()),
          "| per class:", {c: int(rt[c].sum()) for c in CLASSES})
    n_excl = int(sum(m['excl'].sum() for m in meta.values()))
    print("Rows in the robustness line (Burgos July Critical rows):", n_excl, "(expected 12)")

    # ---- the 20-seed run ----
    out = []
    start = time.time()
    for seed in SEEDS:
        for paper, which in MODELS:
            t0 = time.perf_counter()
            Ps = fit_all(which, data, seed)
            secs = time.perf_counter() - t0
            peak_mb = np.nan
            if seed in MEMORY_SEEDS:
                tracemalloc.start()
                fit_all(which, data, seed)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_mb = peak / (1024 * 1024)
            row = score(paper, seed, data, meta, Ps, taus, secs, peak_mb, stations)
            out.append(row)
            print(f"seed {seed:>2} {paper}: acc={row['accuracy']:.4f} "
                  f"critR={row['recall_Critical']:.4f} caught={row['critical_caught']}/"
                  f"{row['critical_total']} false={row['false_critical_alarms']} "
                  f"time={secs:.1f}s mem={peak_mb:.1f}MB")
            pd.DataFrame(out).to_csv(OUT_RUNS, index=False)   # saved after every run
    print(f"\nAll seeds done in {(time.time() - start) / 60:.1f} minutes.")

    runs = pd.DataFrame(out)
    runs.to_csv(OUT_RUNS, index=False)

    # ---- check against m5a (same seeds, same forests: should be identical) ----
    m5 = pd.read_csv(M5A_RUNS)
    m5 = m5[(m5['period'] == 'hold') & (m5['design'] == 'design2')]
    bad = 0
    for _, r in runs.iterrows():
        q = m5[(m5['model'] == r['model']) & (m5['seed'] == r['seed'])]
        if len(q) != 1:
            bad += 1
            continue
        if (int(q['critical_caught'].iloc[0]) != int(r['critical_caught'])
                or int(q['false_critical_alarms'].iloc[0]) != int(r['false_critical_alarms'])):
            bad += 1
    print(f"\nCheck against m5a_runs.csv: {len(runs) - bad} of {len(runs)} runs have the SAME "
          f"Critical caught and false alarms.")
    if bad:
        print("WARNING: some runs differ from m5a. Tell the assistant before using these numbers.")

    # ---- summary ----
    skip = {'model', 'seed'}
    cols = [c for c in runs.columns if c not in skip and not c.startswith('cm_')]
    summ = []
    for paper, _ in MODELS:
        sub = runs[runs['model'] == paper]
        for c in cols:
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
    for paper, _ in MODELS:
        print(f"\n{paper}")
        print(sdf[sdf['model'] == paper].drop(columns='model').round(4).to_string(index=False))

    print("\n=== Mean confusion matrices (rows true, columns predicted: Normal/Alert/Critical) ===")
    print(pd.DataFrame(cm_rows).to_string(index=False))

    print("\n=== Benchmarks (runs meeting each, out of 20) ===")
    for paper, _ in MODELS:
        sub = runs[runs['model'] == paper]
        print(f"{paper}: Accuracy >= 0.85: {int((sub['accuracy'] >= 0.85).sum())}/20 | "
              f"Critical Recall >= 0.85: {int((sub['recall_Critical'] >= 0.85).sum())}/20 | "
              f"Critical Recall without the 4 Burgos July hours >= 0.85: "
              f"{int((sub['recall_without_july_burgos'] >= 0.85).sum())}/20")

    print("\n=== M2 against M1, description only (same seeds) ===")
    a = runs[runs['model'] == 'M1'].set_index('seed')
    b = runs[runs['model'] == 'M2'].set_index('seed')
    for col in ('accuracy', 'f1_Critical', 'precision_Critical', 'recall_Critical'):
        ahead = int((b[col] > a[col]).sum())
        tied = int((b[col] == a[col]).sum())
        print(f"{col}: M2 ahead in {ahead} seeds, tied in {tied}, M1 ahead in {20 - ahead - tied}")

    print("\nSaved:", OUT_RUNS, OUT_SUM, OUT_CM, OUT_ROWS)


if __name__ == '__main__':
    main()