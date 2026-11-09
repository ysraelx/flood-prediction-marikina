# scripts/experiments/fair_comparison.py
#
# PRE-REGISTERED fair comparison (rules fixed BEFORE running; do not change after seeing results).
#
# Every model gets the SAME base features (5): current level, LSTM predicted level,
# rainfall accumulation, rate of change, and (predicted - current).
# The 3 static features are dropped: they are constant inside one station's RF.
#
#   B0  base
#   B1  base + simple level changes (1h, 3h, 6h)        <- best SIMPLE competitor
#   B2  base + PCA(10) of H_aug                          <- proposed augmentation
#   B3  base + level changes + PCA(10) of H_aug          <- does H_aug add on top of simple trajectory?
#
# RF regularization levels (min_samples_leaf): 3 (old), 20 (PRIMARY, chosen in advance), 50.
# All three are reported. Nothing is selected by looking at test scores.
#
# SUCCESS RULE (primary, leaf=20, out-of-sample rows only, target time >= 2025-09-01):
#   B3 beats B1  AND  B2 beats B0, on Macro-F1, paired Wilcoxon p < 0.05 (by combo),
#   with the same sign by station in a clear majority. Critical recall is reported
#   only where >= 10 Critical rows exist.
#
# DATA INTEGRITY EXCLUSION (decided from the verified mismatch, not from scores):
#   Nangka h3 and h6 are excluded from aggregates because their stored H_aug does not
#   match the current LSTM (max diff 0.44 / 0.32). Use --include-suspect to keep them.
#
# RUN:  python scripts\experiments\fair_comparison.py
# OUTPUT: models/rf/fair_results.json

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ablation_temporal as A      # reuses the helpers (also sets project root)
import flatline_check as F         # stuck-sensor detection
import pandas as pd

import argparse, functools, json, logging
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit

log = logging.getLogger(__name__)
LEAVES = [3, 20, 50]
PRIMARY = 20
SUSPECT = {('Nangka', 3), ('Nangka', 6)}
OUT = os.path.join('models', 'rf', 'fair_results.json')
FLAT_HOURS = 0     # set by --flat-hours; 0 = no flatline exclusion
NAMES = {'P0': 'Persistence', 'B0': 'base', 'B1': 'base + level changes',
         'B2': 'base + H_aug (proposed)', 'B3': 'base + level chg + H_aug'}


def rf_params(leaf):
    p = dict(A.RF_PARAMS)
    p['min_samples_leaf'] = leaf
    p['max_features'] = 'sqrt'
    return p


def run_combo(station, horizon):
    d = A.load_station_horizon(station, horizon)
    dts, stats = A.load_extra(station, horizon)
    y = np.asarray(d['y_labels']).astype(str)
    N = len(y)
    f2, f4 = d['features_m2'], d['features_m4']
    level = f2[:, 1].astype(np.float32)
    w_hat, r_acc, roc = f4[:, 64], f4[:, 65], f4[:, 66]
    base = np.column_stack([level, w_hat, r_acc, roc, w_hat - level]).astype(np.float32)
    lag = np.column_stack([A.lag_change(level, dts, k) for k in (1, 3, 6)])
    h = f4[:, :A.H_DIMS]

    wl_now = np.array([A.inverse_normalize(float(v), stats) for v in level])
    p0 = np.array([A.assign_risk_class(w, station) for w in wl_now]).astype(str)

    n_flat_removed = 0
    if FLAT_HOURS > 0:
        flagged = F.flagged_times(station, FLAT_HOURS)
        tgt = pd.DatetimeIndex(dts)
        keep = ~(tgt.isin(flagged) | (tgt - pd.Timedelta(hours=horizon)).isin(flagged))
        n_flat_removed = int((~keep).sum())
        y, base, lag, h, p0, dts = y[keep], base[keep], lag[keep], h[keep], p0[keep], dts[keep]
        N = len(y)

    specs = {'B0': (base, False), 'B1': (np.hstack([base, lag]), False),
             'B2': (base, True), 'B3': (np.hstack([base, lag]), True)}
    keys = [f"{m}@{l}" for l in LEAVES for m in specs]
    pred = {k: np.full(N, '', dtype=object) for k in keys}
    trf1 = {k: [] for k in keys}
    is_test = np.zeros(N, dtype=bool)

    for tr, te in TimeSeriesSplit(n_splits=A.N_SPLITS, gap=A.GAP).split(np.arange(N)):
        is_test[te] = True
        pca = PCA(n_components=A.N_PCA_COMPONENTS, random_state=A.RANDOM_STATE)
        h_tr, h_te = pca.fit_transform(h[tr]), pca.transform(h[te])   # fitted on train part only
        for leaf in LEAVES:
            for m, (X, use_h) in specs.items():
                Xtr = np.hstack([X[tr], h_tr]) if use_h else X[tr]
                Xte = np.hstack([X[te], h_te]) if use_h else X[te]
                clf = RandomForestClassifier(**rf_params(leaf)).fit(Xtr, y[tr])
                k = f"{m}@{leaf}"
                pred[k][te] = clf.predict(Xte)
                trf1[k].append(A.clean(A.macro_f1(y[tr], clf.predict(Xtr).astype(str))))

    preds = {'P0': p0}
    preds.update({k: v.astype(str) for k, v in pred.items()})
    res = {'station': station, 'horizon': horizon, 'n_samples': N,
           'suspect': (station, horizon) in SUSPECT, 'n_flat_removed': n_flat_removed,
           'train_macro_f1': {k: A.mean_ignore_nan(v) for k, v in trf1.items()},
           'pooled': A.score_rows(y, preds, is_test),
           'oos': A.score_rows(y, preds, is_test & (dts >= A.OOS_START))}
    q = res['pooled']
    log.info(f"{station} h{horizon}: P0={q['P0']['macro_f1']:.3f}  "
             f"B1={q[f'B1@{PRIMARY}']['macro_f1']}  B3={q[f'B3@{PRIMARY}']['macro_f1']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--include-suspect', action='store_true')
    ap.add_argument('--model-dir', default='models/lstm')
    ap.add_argument('--aug-dir', default='data/processed/augmented')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--flat-hours', type=int, default=0,
                    help='exclude rows inside flatlines (identical readings) of at least this many hours')
    args = ap.parse_args()
    global FLAT_HOURS
    FLAT_HOURS = args.flat_hours
    A.LSTM_DIR, A.AUG_DIR = args.model_dir, args.aug_dir
    A.load_station_horizon = functools.partial(A.load_station_horizon,
                                               model_dir=args.model_dir,
                                               augmented_dir=args.aug_dir)
    if args.model_dir != 'models/lstm':
        SUSPECT.clear()      # freshly built features: the old Nangka problem does not apply
    results = []
    for st in A.STATIONS:
        for hz in A.HORIZONS:
            try:
                results.append(run_combo(st, hz))
            except Exception as e:
                log.error(f"{st} h{hz} failed: {e}")
                results.append({'station': st, 'horizon': hz, 'error': str(e)})

    ok = [r for r in results if 'pooled' in r]
    use = ok if args.include_suspect else [r for r in ok if not r['suspect']]
    pairs = lambda l: [(f"B0@{l}", f"B2@{l}"), (f"B1@{l}", f"B3@{l}"), (f"B1@{l}", f"B2@{l}"),
                       (f"B0@{l}", f"B1@{l}"), ('P0', f"B1@{l}"), ('P0', f"B3@{l}")]
    agg = {}
    for scope in ['pooled', 'oos']:
        for l in LEAVES:
            for a, b in pairs(l):
                for metric in ['macro_f1', 'critical_recall']:
                    agg[f"{scope}|{a}->{b}|{metric}"] = {
                        'by_combo': A.paired(use, scope, a, b, metric),
                        'by_station': A.paired(use, scope, a, b, metric, by_station=True)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'model_dir': args.model_dir, 'flat_hours': args.flat_hours, 'primary_leaf': PRIMARY, 'leaves': LEAVES, 'excluded_suspect': not args.include_suspect,
                   'aggregate': agg, 'per_combination': results}, f, indent=2)

    print("\n" + "=" * 78)
    print(f"FAIR COMPARISON  ({len(use)} combos used; suspect Nangka h3/h6 "
          f"{'INCLUDED' if args.include_suspect else 'excluded'})")
    print("Positive delta = SECOND model better. Primary setting: min_samples_leaf =", PRIMARY)
    print("Flatline exclusion:", f"rows inside >= {args.flat_hours} h identical-reading runs removed "
          f"({sum(r['n_flat_removed'] for r in use)} rows)" if args.flat_hours else "none")
    print("=" * 78)
    for scope, title in [('oos', 'OUT-OF-SAMPLE ONLY (>= 2025-09-01)  <- PRIMARY'),
                         ('pooled', 'ALL TIME-ORDERED TEST ROWS')]:
        for l in LEAVES:
            tag = ' (PRIMARY)' if l == PRIMARY else ''
            print(f"\n--- {title} | min_samples_leaf={l}{tag} ---")
            print(f"{'id':<4}{'name':<28}{'Macro-F1':>10}{'Crit-Rec':>10}{'train F1':>10}")
            for m in ['P0', 'B0', 'B1', 'B2', 'B3']:
                k = m if m == 'P0' else f"{m}@{l}"
                f1 = [r[scope][k]['macro_f1'] for r in use]
                cr = [r[scope][k]['critical_recall'] for r in use if r[scope]['n_critical'] >= A.MIN_CRIT]
                tr = [r['train_macro_f1'].get(k) for r in use] if m != 'P0' else []
                print(f"{m:<4}{NAMES[m]:<28}{A.fnum(A.mean_ignore_nan(f1), '.4f'):>10}"
                      f"{A.fnum(A.mean_ignore_nan(cr), '.4f'):>10}{A.fnum(A.mean_ignore_nan(tr), '.4f'):>10}")
            for a, b in pairs(l):
                c = agg[f"{scope}|{a}->{b}|macro_f1"]
                bc, bs = c['by_combo'], c['by_station']
                if bc.get('n', 0) == 0:
                    continue
                print(f"  {a.split('@')[0]}->{b.split('@')[0]}: delta={A.fnum(bc['mean_delta_b_minus_a'])} "
                      f"better {bc['b_better']}/{bc['n']} p(w)={A.fnum(bc.get('p_wilcoxon'), '.3f')} | "
                      f"by station: {A.fnum(bs.get('mean_delta_b_minus_a'))} "
                      f"better {bs.get('b_better', 0)}/{bs['n']}")
    print("\nCritical rows (out-of-sample):", sum(r['oos']['n_critical'] for r in use),
          "| combos with >= 10:", sum(1 for r in use if r['oos']['n_critical'] >= A.MIN_CRIT))
    print("=" * 78)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()