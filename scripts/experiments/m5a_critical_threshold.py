# scripts/experiments/m5a_critical_threshold.py
# Design 2a = design 1 with the Critical threshold chosen per model and per horizon
# on VALIDATION data only (rule: highest tau with validation Critical Recall >= 0.85;
# if none, tau = 0.05). 20 seeds, run once. Design 1 (tau 0.45) is scored on the SAME
# trained forests for a fair comparison.
# Periods: "test" (Sep 2025 - Jun 2026, used before, descriptive) and
#          "hold" (Jul - Nov 2026, never used to evaluate anything).
# RUN: python scripts\experiments\m5a_critical_threshold.py

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

import m4_revision as mr
from src.models.rf_comparison import RF_PARAMS

SEEDS = list(range(1, 21))
MODELS = (('M1', 'M3r'), ('M2', 'M4r'))
GRID = [round(0.05 * i, 2) for i in range(1, 20)]
TARGET = 0.85
TAU1 = 0.45
CLASSES = mr.CLASSES
OUT_RUNS = os.path.join('models', 'rf', 'm5a_runs.csv')
OUT_SUM = os.path.join('models', 'rf', 'm5a_summary.csv')
OUT_TAU = os.path.join('models', 'rf', 'm5a_tau_choice.csv')


def add_hold_masks(data):
    for (st, h), d in data.items():
        safe = st.replace(' ', '_').replace('-', '_')
        z = np.load(os.path.join(mr.FEAT_DIR, f"{safe}_h{h}.npz"), allow_pickle=True)
        d['hold'] = z['is_holdout'].astype(bool) & z['keep'].astype(bool)


def choose_taus(data):
    cfg = dict(mr.ORIG, c1=1, cw='balanced_subsample', leaf=5, k=5)
    taus, log = {}, []
    for paper, which in MODELS:
        for h in (1, 3, 6):
            ys, Ps = [], []
            for (st, hh), d in data.items():
                if hh != h:
                    continue
                ys.append(d['y'][d['val']])
                Ps.append(mr.fit_proba(cfg, which, d, 'fit', 'val'))
            y, P = np.concatenate(ys), np.vstack(Ps)
            n = int((y == 'Critical').sum())
            ok = []
            for t in GRID:
                pred = mr.decide(P, t)
                caught = int(((pred == 'Critical') & (y == 'Critical')).sum())
                false = int(((pred == 'Critical') & (y != 'Critical')).sum())
                rec = caught / n if n else 0.0
                log.append({'model': paper, 'horizon': h, 'tau': t, 'val_critical_rows': n,
                            'caught': caught, 'false_alarms': false, 'recall': round(rec, 4)})
                if rec >= TARGET:
                    ok.append(t)
            taus[(paper, h)] = max(ok) if ok else GRID[0]
            print(f"chosen tau {paper} h{h}: {taus[(paper, h)]} "
                  f"({'rule met' if ok else 'rule NOT met, lowest tau used'}), "
                  f"validation Critical rows={n}")
    pd.DataFrame(log).to_csv(OUT_TAU, index=False)
    return taus


def fit_both(which, d, seed):
    X = np.hstack([d['base'], d['c1']])
    tr = d['all']
    xtr = X[tr]
    xs = {'test': X[d['test']], 'hold': X[d['hold']]}
    if which == 'M4r':
        pca = PCA(n_components=5, random_state=seed)
        xtr = np.hstack([xtr, pca.fit_transform(d['H'][tr])])
        for k in xs:
            xs[k] = np.hstack([xs[k], pca.transform(d['H'][d[k]])])
    params = dict(RF_PARAMS)
    params.update(min_samples_leaf=5, max_features='sqrt',
                  class_weight='balanced_subsample', random_state=seed)
    rf = RandomForestClassifier(**params).fit(xtr, d['y'][tr])
    out = {}
    for k in xs:
        pr = rf.predict_proba(xs[k])
        P = np.zeros((pr.shape[0], 3))
        for i, c in enumerate(rf.classes_):
            P[:, CLASSES.index(str(c))] = pr[:, i]
        out[k] = P
    return out


def score(ys, preds, hs):
    y, p, h = np.concatenate(ys), np.concatenate(preds), np.concatenate(hs)
    crit = y == 'Critical'
    pc = p == 'Critical'
    caught = int((crit & pc).sum())
    false = int((~crit & pc).sum())
    prec = caught / (caught + false) if (caught + false) else 0.0
    rec = caught / crit.sum() if crit.sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    row = {'accuracy': float((y == p).mean()), 'critical_total': int(crit.sum()),
           'critical_caught': caught, 'false_critical_alarms': false,
           'precision_Critical': prec, 'recall_Critical': rec, 'f1_Critical': f1}
    for hh in (1, 3, 6):
        m = crit & (h == hh)
        row[f'recall_h{hh}'] = float((pc & m).sum() / m.sum()) if m.sum() else np.nan
    return row


def main():
    for p in (OUT_RUNS, OUT_SUM, OUT_TAU):
        if os.path.exists(p):
            raise SystemExit(f"{p} already exists. The run is executed once. Do not overwrite.")

    data = mr.load_all()
    add_hold_masks(data)
    print("\nCritical rows: test =",
          sum(int(((d['y'] == 'Critical') & d['test']).sum()) for d in data.values()),
          "| hold =", sum(int(((d['y'] == 'Critical') & d['hold']).sum()) for d in data.values()))
    taus = choose_taus(data)

    rows = []
    for seed in SEEDS:
        for paper, which in MODELS:
            acc = {(per, des): ([], [], []) for per in ('test', 'hold') for des in ('design1', 'design2')}
            for (st, h), d in data.items():
                Ps = fit_both(which, d, seed)
                for per in ('test', 'hold'):
                    y = d['y'][d[per]]
                    for des, tau in (('design1', TAU1), ('design2', taus[(paper, h)])):
                        pred = mr.decide(Ps[per], tau)
                        acc[(per, des)][0].append(y)
                        acc[(per, des)][1].append(pred)
                        acc[(per, des)][2].append(np.full(len(y), h))
            for (per, des), (ys, ps, hs) in acc.items():
                r = score(ys, ps, hs)
                r.update({'period': per, 'design': des, 'model': paper, 'seed': seed})
                rows.append(r)
            print(f"seed {seed:>2} {paper} done")
        pd.DataFrame(rows).to_csv(OUT_RUNS, index=False)

    runs = pd.DataFrame(rows)
    cols = ['accuracy', 'critical_caught', 'false_critical_alarms', 'precision_Critical',
            'recall_Critical', 'f1_Critical', 'recall_h1', 'recall_h3', 'recall_h6']
    summ = []
    for (per, des, mod), g in runs.groupby(['period', 'design', 'model']):
        for c in cols:
            summ.append({'period': per, 'design': des, 'model': mod, 'metric': c,
                         'mean': g[c].mean(), 'sd': g[c].std(ddof=1),
                         'min': g[c].min(), 'max': g[c].max()})
        summ.append({'period': per, 'design': des, 'model': mod,
                     'metric': 'runs_recall_ge_0.85', 'mean': int((g['recall_Critical'] >= 0.85).sum()),
                     'sd': np.nan, 'min': np.nan, 'max': np.nan})
        summ.append({'period': per, 'design': des, 'model': mod,
                     'metric': 'critical_total', 'mean': g['critical_total'].iloc[0],
                     'sd': np.nan, 'min': np.nan, 'max': np.nan})
    sdf = pd.DataFrame(summ)
    sdf.to_csv(OUT_SUM, index=False)
    pd.set_option('display.width', 220, 'display.max_rows', 400)
    for (per, des, mod), g in sdf.groupby(['period', 'design', 'model']):
        print(f"\n=== period={per} design={des} model={mod} ===")
        print(g[['metric', 'mean', 'sd', 'min', 'max']].round(4).to_string(index=False))
    print("\nSaved:", OUT_RUNS, OUT_SUM, OUT_TAU)


if __name__ == "__main__":
    main()