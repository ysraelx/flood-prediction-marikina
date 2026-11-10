# scripts/experiments/holdout_eval.py
# Implements PREREGISTRATION_v2.txt. RUN ONCE. Writes models/rf/holdout_results.json.
# RUN: python scripts\experiments\holdout_eval.py

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)

import argparse
import json
import subprocess
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

from src.models.rf_comparison import RF_PARAMS, N_PCA_COMPONENTS, RANDOM_STATE
from src.models.lstm_model import inverse_normalize
from src.data.preprocessor import assign_risk_class

FEAT_DIR = os.path.join('data', 'processed', 'holdout_features')
MODEL_DIR = os.path.join('models', 'lstm_resid_clean')
ELIG = os.path.join('data', 'processed', 'combined', 'station_eligibility.csv')
OUT = os.path.join('models', 'rf', 'holdout_results.json')
HOLD_START = pd.Timestamp('2026-07-01')
HORIZONS = [1, 3, 6]
LEAF = 20
H_DIMS = 64
BLOCK = 168          # 7 days in hours
N_BOOT = 2000
SEED = 42
CLASSES = ['Normal', 'Alert', 'Critical']
CIDX = {c: i for i, c in enumerate(CLASSES)}


def lag_change(level, dts, k):
    out = np.zeros_like(level, dtype=np.float32)
    if len(level) <= k:
        return out
    ok = (dts[k:] - dts[:-k]) == np.timedelta64(k, 'h')
    out[k:] = np.where(ok, level[k:] - level[:-k], 0.0)
    return out


def wf1(yt, yp, w):
    """Macro-F1 over classes present in the (weighted) truth. yt, yp are class indices."""
    present = [k for k in range(3) if w[yt == k].sum() > 0]
    if len(present) < 2:
        return np.nan
    f = []
    for k in present:
        tp = w[(yt == k) & (yp == k)].sum()
        fp = w[(yt != k) & (yp == k)].sum()
        fn = w[(yt == k) & (yp != k)].sum()
        d = 2 * tp + fp + fn
        f.append(2 * tp / d if d > 0 else 0.0)
    return float(np.mean(f))


def crit_recall(yt, yp):
    m = yt == 2
    return float((yp[m] == 2).mean()) if m.sum() else None


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def run_combo(st, h, stats_cache):
    safe = st.replace(' ', '_').replace('-', '_')
    d = np.load(os.path.join(FEAT_DIR, f"{safe}_h{h}.npz"), allow_pickle=True)
    feats, raw = d['features'], d['raw_features']
    dts = pd.DatetimeIndex(d['datetimes'])
    y = np.asarray(d['y_labels']).astype(str)
    keep, is_hold = d['keep'].astype(bool), d['is_holdout'].astype(bool)
    with open(os.path.join(MODEL_DIR, f"{safe}_h{h}_stats.json")) as f:
        stats = json.load(f)

    level = raw[:, 1].astype(np.float32)
    w_hat, r_acc, roc = feats[:, 64], feats[:, 65], feats[:, 66]
    base = np.column_stack([level, w_hat, r_acc, roc, w_hat - level]).astype(np.float32)
    dv = dts.values
    lag = np.column_stack([lag_change(level, dv, k) for k in (1, 3, 6)])
    hid = feats[:, :H_DIMS]
    wl_now = np.array([inverse_normalize(float(v), stats) for v in level])
    p0 = np.array([assign_risk_class(x, st) for x in wl_now]).astype(str)

    tr = (~is_hold) & keep
    te = is_hold & keep
    pca = PCA(n_components=N_PCA_COMPONENTS, random_state=RANDOM_STATE)
    h_tr = pca.fit_transform(hid[tr])
    h_te = pca.transform(hid[te])
    specs = {'B0': (base, False), 'B1': (np.hstack([base, lag]), False),
             'B2': (base, True), 'B3': (np.hstack([base, lag]), True)}
    params = dict(RF_PARAMS)
    params['min_samples_leaf'] = LEAF
    params['max_features'] = 'sqrt'
    pred = {'P0': p0[te]}
    for m, (X, use_h) in specs.items():
        xtr = np.hstack([X[tr], h_tr]) if use_h else X[tr]
        xte = np.hstack([X[te], h_te]) if use_h else X[te]
        pred[m] = RandomForestClassifier(**params).fit(xtr, y[tr]).predict(xte).astype(str)

    hrs = ((dts[te] - HOLD_START) / np.timedelta64(1, 'h')).astype(int)
    yt = np.array([CIDX[c] for c in y[te]])
    pidx = {m: np.array([CIDX[c] for c in p]) for m, p in pred.items()}
    return {'station': st, 'horizon': h, 'hrs': np.asarray(hrs), 'yt': yt, 'pred': pidx,
            'n_train': int(tr.sum()), 'n_test': int(te.sum()),
            'counts': {c: int((yt == CIDX[c]).sum()) for c in CLASSES}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--allow-rerun', action='store_true',
                    help='only for a disclosed bug fix; see PREREGISTRATION_v2 RULES')
    args = ap.parse_args()
    if os.path.exists(OUT) and not args.allow_rerun:
        raise SystemExit(f"STOP: {OUT} already exists. The holdout is evaluated ONCE.")
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        commit = 'unknown'

    elig = pd.read_csv(ELIG)
    stations = elig.loc[elig['eligible'].astype(bool), 'station'].tolist()
    combos, dropped = [], []
    for st in stations:
        for h in HORIZONS:
            c = run_combo(st, h, None)
            if len(set(c['yt'])) < 2:
                dropped.append((st, h))
                continue
            combos.append(c)
    T = 131 * 24
    print(f"Combos used: {len(combos)} | dropped (<2 classes): {dropped}")

    models = ['P0', 'B0', 'B1', 'B2', 'B3']
    ones = lambda c: np.ones(len(c['yt']))
    point = {m: [wf1(c['yt'], c['pred'][m], ones(c)) for c in combos] for m in models}
    print("\nHOLDOUT point estimates, mean Macro-F1 over combos:")
    for m in models:
        print(f"  {m}: {np.nanmean(point[m]):.4f}")

    pairs = [('B1', 'B3', 'PRIMARY'), ('B0', 'B2', 'exploratory'), ('B1', 'B2', 'exploratory'),
             ('P0', 'B1', 'exploratory'), ('P0', 'B3', 'exploratory')]
    rng = np.random.default_rng(SEED)
    wmat = np.zeros((N_BOOT, T))
    nb = int(np.ceil(T / BLOCK))
    for r in range(N_BOOT):                      # same blocks for every model and combo
        for s in rng.integers(0, T - BLOCK + 1, size=nb):
            wmat[r, s:s + BLOCK] += 1
    boot = {(a, b): np.full(N_BOOT, np.nan) for a, b, _ in pairs}
    for r in range(N_BOOT):
        w = wmat[r]
        for a, b, _ in pairs:
            diffs = []
            for c in combos:
                wr = w[np.clip(c['hrs'], 0, T - 1)]
                fa = wf1(c['yt'], c['pred'][a], wr)
                fb = wf1(c['yt'], c['pred'][b], wr)
                if not (np.isnan(fa) or np.isnan(fb)):
                    diffs.append(fb - fa)
            if diffs:
                boot[(a, b)][r] = np.mean(diffs)

    rows, pv = [], []
    for a, b, tag in pairs:
        pa = np.array(point[a]); pb = np.array(point[b])
        ok = ~(np.isnan(pa) | np.isnan(pb))
        est = float((pb[ok] - pa[ok]).mean())
        bs = boot[(a, b)][~np.isnan(boot[(a, b)])]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
        rows.append({'comparison': f"{a}->{b}", 'type': tag, 'delta': est, 'ci95': [float(lo), float(hi)],
                     'p_boot': p, 'combos_b_better': int((pb[ok] > pa[ok]).sum()), 'n': int(ok.sum())})
        pv.append(p)
    exp_idx = [i for i, r in enumerate(rows) if r['type'] == 'exploratory']
    adj = holm(np.array([pv[i] for i in exp_idx]))
    for j, i in enumerate(exp_idx):
        rows[i]['p_holm'] = float(adj[j])

    print("\nPRE-REGISTERED RESULTS (positive delta = second model better)")
    for r in rows:
        print(f"  {r['comparison']:<7} [{r['type']}] delta={r['delta']:+.4f} "
              f"95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
              f"better {r['combos_b_better']}/{r['n']}"
              + (f" p_holm={r['p_holm']:.3f}" if 'p_holm' in r else ""))
    prim = rows[0]
    print("\nPRIMARY (B3 vs B1): lower CI bound above 0?",
          "YES - success criterion met" if prim['ci95'][0] > 0
          else "NO - report: no evidence for H_aug in this holdout")

    print("\nPer combination (Macro-F1) and Critical recall (descriptive only):")
    for i, c in enumerate(combos):
        cr1 = crit_recall(c['yt'], c['pred']['B1']); cr3 = crit_recall(c['yt'], c['pred']['B3'])
        print(f"  {c['station']:<12} h{c['horizon']}: P0={point['P0'][i]:.3f} B1={point['B1'][i]:.3f} "
              f"B3={point['B3'][i]:.3f} | rows={c['n_test']} {c['counts']} | "
              f"Crit recall B1={cr1} B3={cr3}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump({'git_commit': commit, 'prereg': 'PREREGISTRATION_v2.txt',
                   'dropped_combos': dropped, 'comparisons': rows,
                   'point_macro_f1': {m: point[m] for m in models},
                   'combos': [{'station': c['station'], 'horizon': c['horizon'],
                               'n_test': c['n_test'], 'counts': c['counts']} for c in combos]},
                  f, indent=2)
    print("\nSaved", OUT, "| code commit:", commit)


if __name__ == "__main__":
    main()