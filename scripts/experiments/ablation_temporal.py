import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import argparse
import json
import logging

import numpy as np
import pandas as pd
from scipy import stats as sstats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit

from src.models.rf_comparison import (
    STATIONS, HORIZONS, RISK_CLASSES, RF_PARAMS,
    N_PCA_COMPONENTS, RANDOM_STATE, load_station_horizon,
)
from src.models.lstm_model import inverse_normalize
from src.data.preprocessor import assign_risk_class

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

N_SPLITS = 5
GAP = 48
H_DIMS = 64
MIN_CRIT = 10
OOS_START = np.datetime64('2025-09-01')

AUG_DIR = os.path.join('data', 'processed', 'augmented')
VAR_DIR = os.path.join('data', 'processed', 'augmented_variants')
LSTM_DIR = os.path.join('models', 'lstm')
WL_PATH = 'data/processed/water_level_hourly.csv'
RF_PATH = 'data/processed/rainfall_hourly.csv'
OUT_PATH = os.path.join('models', 'rf', 'ablation_results.json')

NAMES = {
    'P0': 'Persistence (level now)',
    'M1': 'LSTM thresholded',
    'M2': 'RF raw features',
    'M3': 'RF scalars (non-aug)',
    'M4': 'RF + H_aug exp (PROPOSED)',
    'M5': 'RF scalars + level changes',
    'M6': 'RF + H_aug equal weights',
    'M7': 'RF + last hidden state',
}


# ── small helpers ────────────────────────────────────────────────────────────
def safe(station):
    return station.replace(' ', '_').replace('-', '_')


def clean(x):
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else x


def mean_ignore_nan(values):
    vals = [v for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(vals)) if vals else None


def macro_f1(y_true, y_pred):
    present = [c for c in RISK_CLASSES if c in set(y_true)]
    if len(present) < 2:
        return np.nan
    return f1_score(y_true, y_pred, labels=present, average='macro', zero_division=0)


def crit_recall(y_true, y_pred):
    m = (y_true == 'Critical')
    if m.sum() == 0:
        return np.nan
    return float((y_pred[m] == 'Critical').mean())


def lag_change(level, dts, k):
    """level[t] - level[t-k]. Set to 0 where the row k steps back is not exactly k hours earlier."""
    out = np.zeros_like(level, dtype=np.float32)
    if len(level) <= k:
        return out
    ok = (dts[k:] - dts[:-k]) == np.timedelta64(k, 'h')
    out[k:] = np.where(ok, level[k:] - level[:-k], 0.0)
    return out


def load_extra(station, horizon):
    s = safe(station)
    npz = np.load(os.path.join(AUG_DIR, f"{s}_h{horizon}.npz"), allow_pickle=True)
    dts = pd.DatetimeIndex(npz['datetimes']).values      # datetime64[ns]
    with open(os.path.join(LSTM_DIR, f"{s}_h{horizon}_stats.json")) as f:
        stats = json.load(f)
    return dts, stats


# ── hidden-state variants for M6 / M7 ────────────────────────────────────────
def get_variants(station, horizon, ref_h_aug):
    """
    Returns (h_equal, h_last, max_diff).
    max_diff = largest difference between the H_aug rebuilt here and the H_aug stored
    in the .npz. If it is tiny, the rebuild matches the original pipeline.
    Results are cached in data/processed/augmented_variants/.
    """
    name = f"{safe(station)}_h{horizon}"
    path = os.path.join(VAR_DIR, f"{name}.npz")
    if os.path.exists(path):
        v = np.load(path)
        return v['h_equal'], v['h_last'], float(v['max_diff'])

    import tensorflow as tf   # imported late so --no-variants never loads TensorFlow
    from src.models.lstm_model import (
        LastTimestep, build_hidden_state_extractor, load_and_merge,
        normalize_data, temporal_train_val_test_split, build_sequences,
    )
    from src.models.augmentation import compute_h_aug

    model = tf.keras.models.load_model(
        os.path.join(LSTM_DIR, f"{name}_final.keras"),
        custom_objects={'LastTimestep': LastTimestep})
    with open(os.path.join(LSTM_DIR, f"{name}_stats.json")) as f:
        stats = json.load(f)
    extractor = build_hidden_state_extractor(model)

    df = load_and_merge(WL_PATH, RF_PATH, station)
    tr, va, te = temporal_train_val_test_split(df)
    tr, _ = normalize_data(tr, stats)
    va, _ = normalize_data(va, stats)
    te, _ = normalize_data(te, stats)
    full = pd.concat([tr, va, te]).sort_values('datetime')
    X, _ = build_sequences(full, horizon)

    hs = extractor.predict(X, batch_size=512, verbose=0)        # (N, 24, 64)
    h_exp = compute_h_aug(hs)
    h_equal = hs[:, -6:, :].mean(axis=1).astype(np.float32)
    h_last = hs[:, -1, :].astype(np.float32)
    if len(h_exp) == len(ref_h_aug):
        max_diff = float(np.abs(h_exp - ref_h_aug).max())
    else:
        max_diff = float('inf')

    os.makedirs(VAR_DIR, exist_ok=True)
    np.savez(path, h_equal=h_equal, h_last=h_last, max_diff=np.float64(max_diff))
    return h_equal, h_last, max_diff


# ── scoring ──────────────────────────────────────────────────────────────────
def score_rows(y, preds, mask):
    yt = y[mask]
    out = {
        'n_rows': int(mask.sum()),
        'n_alert': int((yt == 'Alert').sum()),
        'n_critical': int((yt == 'Critical').sum()),
    }
    for k, p in preds.items():
        pt = p[mask]
        out[k] = {'macro_f1': clean(macro_f1(yt, pt)),
                  'critical_recall': clean(crit_recall(yt, pt))}
    return out


# ── one station-horizon ──────────────────────────────────────────────────────
def run_combo(station, horizon, use_variants):
    d = load_station_horizon(station, horizon)
    dts, stats = load_extra(station, horizon)
    y = np.asarray(d['y_labels']).astype(str)
    N = len(y)
    if len(dts) != N:
        raise ValueError(f"datetimes ({len(dts)}) and labels ({N}) differ in length")

    f2, f3, f4 = d['features_m2'], d['features_m3'], d['features_m4']
    h_exp = f4[:, :H_DIMS]
    scal = f4[:, H_DIMS:]

    # Rules that need no training
    level_now = f2[:, 1].astype(np.float32)          # raw_features col 1 = current water level (normalized)
    wl_now = np.array([inverse_normalize(float(v), stats) for v in level_now])
    p0 = np.array([assign_risk_class(w, station) for w in wl_now]).astype(str)
    m1 = np.asarray(d['m1_pred_labels']).astype(str)

    # M5 extra features
    extra = np.column_stack([level_now,
                             lag_change(level_now, dts, 1),
                             lag_change(level_now, dts, 3),
                             lag_change(level_now, dts, 6)])
    x_m5 = np.concatenate([f3, extra], axis=1)

    plain = {'M2': f2, 'M3': f3, 'M5': x_m5}
    hsets = {'M4': h_exp}
    variant_note = 'skipped (--no-variants)'
    if use_variants:
        h_equal, h_last, max_diff = get_variants(station, horizon, h_exp)
        if max_diff < 1e-3:
            hsets['M6'] = h_equal
            hsets['M7'] = h_last
            variant_note = f"ok (rebuild matches npz, max diff {max_diff:.2e})"
        else:
            variant_note = f"REJECTED: rebuilt H_aug differs from npz (max diff {max_diff:.3g})"
            log.warning(f"  {station} h{horizon}: {variant_note}")

    keys = list(plain) + list(hsets)
    pred = {k: np.full(N, '', dtype=object) for k in keys}
    train_f1 = {k: [] for k in keys}
    is_test = np.zeros(N, dtype=bool)

    tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP)
    for tr, te in tscv.split(np.arange(N)):
        is_test[te] = True
        for k, X in plain.items():
            clf = RandomForestClassifier(**RF_PARAMS).fit(X[tr], y[tr])
            pred[k][te] = clf.predict(X[te])
            train_f1[k].append(clean(macro_f1(y[tr], clf.predict(X[tr]).astype(str))))
        for k, H in hsets.items():
            pca = PCA(n_components=N_PCA_COMPONENTS, random_state=RANDOM_STATE)
            h_tr = pca.fit_transform(H[tr])
            h_te = pca.transform(H[te])
            xtr = np.concatenate([h_tr, scal[tr]], axis=1)
            xte = np.concatenate([h_te, scal[te]], axis=1)
            clf = RandomForestClassifier(**RF_PARAMS).fit(xtr, y[tr])
            pred[k][te] = clf.predict(xte)
            train_f1[k].append(clean(macro_f1(y[tr], clf.predict(xtr).astype(str))))

    preds = {'P0': p0, 'M1': m1}
    for k in keys:
        preds[k] = pred[k].astype(str)

    res = {
        'station': station, 'horizon': horizon, 'n_samples': N,
        'n_gap_rows': int((np.diff(dts) != np.timedelta64(1, 'h')).sum()),
        'variants': variant_note,
        'train_macro_f1': {k: mean_ignore_nan(v) for k, v in train_f1.items()},
        'pooled': score_rows(y, preds, is_test),
        'oos': score_rows(y, preds, is_test & (dts >= OOS_START)),
    }
    p = res['pooled']
    log.info(f"{station} h{horizon}: crit rows={p['n_critical']:>4}  "
             f"P0={p['P0']['macro_f1']}  M3={p['M3']['macro_f1']}  M4={p['M4']['macro_f1']}")
    return res


# ── aggregation ──────────────────────────────────────────────────────────────
COMPARISONS = [('M3', 'M4'), ('M5', 'M4'), ('M6', 'M4'), ('M7', 'M4'),
               ('M3', 'M5'), ('M2', 'M3'), ('M2', 'M4'), ('P0', 'M3'), ('P0', 'M4')]


def paired(results, scope, a, b, metric, by_station=False):
    rows = []
    for r in results:
        if scope not in r:
            continue
        s = r[scope]
        if a not in s or b not in s:
            continue
        va, vb = s[a][metric], s[b][metric]
        if va is None or vb is None:
            continue
        if metric == 'critical_recall' and s['n_critical'] < MIN_CRIT:
            continue
        rows.append((r['station'], va, vb))
    if by_station:
        groups = {}
        for st, va, vb in rows:
            groups.setdefault(st, []).append((va, vb))
        rows = [(st, np.mean([x[0] for x in g]), np.mean([x[1] for x in g]))
                for st, g in groups.items()]
    out = {'n': len(rows)}
    if not rows:
        return out
    A = np.array([x[1] for x in rows])
    B = np.array([x[2] for x in rows])
    out.update({'mean_a': float(A.mean()), 'mean_b': float(B.mean()),
                'mean_delta_b_minus_a': float((B - A).mean()),
                'b_better': int((B > A).sum())})
    if len(rows) >= 3 and not np.allclose(A, B):
        t, p = sstats.ttest_rel(B, A)
        out['p_ttest'] = clean(p)
        try:
            out['p_wilcoxon'] = clean(sstats.wilcoxon(B, A).pvalue)
        except ValueError:
            out['p_wilcoxon'] = None
    return out


def aggregate(results):
    ok = [r for r in results if 'pooled' in r]
    agg = {'n_combos': len(ok)}
    for scope in ['pooled', 'oos']:
        agg[scope] = {}
        for a, b in COMPARISONS:
            for metric in ['macro_f1', 'critical_recall']:
                agg[scope][f"{a}_vs_{b}__{metric}"] = {
                    'by_combo': paired(ok, scope, a, b, metric),
                    'by_station': paired(ok, scope, a, b, metric, by_station=True),
                }
    return agg


def fnum(x, spec="+.3f"):
    return 'n/a' if x is None else format(x, spec)


def print_summary(results, agg):
    ok = [r for r in results if 'pooled' in r]
    print("\n" + "=" * 78)
    print(f"ABLATION SUMMARY  ({len(ok)} of {len(results)} station-horizon combos worked)")
    print("Positive delta = the SECOND model is better. 'by station' averages the 3")
    print("horizons first (7 values), because horizons of one station are not independent.")
    print("=" * 78)
    for scope, title in [('pooled', 'ALL TIME-ORDERED TEST ROWS (pooled over folds)'),
                         ('oos', 'OUT-OF-SAMPLE ONLY (target time >= 2025-09-01)')]:
        print(f"\n--- {title} ---")
        tot_crit = sum(r[scope]['n_critical'] for r in ok)
        enough = sum(1 for r in ok if r[scope]['n_critical'] >= MIN_CRIT)
        print(f"Critical rows in total: {tot_crit}. Combos with >= {MIN_CRIT} Critical rows: {enough}/{len(ok)}")
        print(f"{'id':<4}{'name':<30}{'Macro-F1':>10}{'Crit-Recall':>13}{'train F1':>10}")
        for m in NAMES:
            f1s = [r[scope][m]['macro_f1'] for r in ok if m in r[scope]]
            crs = [r[scope][m]['critical_recall'] for r in ok
                   if m in r[scope] and r[scope]['n_critical'] >= MIN_CRIT]
            trs = [r['train_macro_f1'].get(m) for r in ok if m in r.get('train_macro_f1', {})]
            print(f"{m:<4}{NAMES[m]:<30}{fnum(mean_ignore_nan(f1s), '.4f'):>10}"
                  f"{fnum(mean_ignore_nan(crs), '.4f'):>13}{fnum(mean_ignore_nan(trs), '.4f'):>10}")
        print("\nPaired comparisons, Macro-F1:")
        for a, b in COMPARISONS:
            c = agg[scope][f"{a}_vs_{b}__macro_f1"]
            bc, bs = c['by_combo'], c['by_station']
            if bc.get('n', 0) == 0:
                continue
            print(f"  {a}->{b}: delta={fnum(bc['mean_delta_b_minus_a'])} "
                  f"better {bc['b_better']}/{bc['n']}  p(t)={fnum(bc.get('p_ttest'), '.3f')} "
                  f"p(w)={fnum(bc.get('p_wilcoxon'), '.3f')}  | by station: "
                  f"delta={fnum(bs.get('mean_delta_b_minus_a'))} "
                  f"better {bs.get('b_better', 0)}/{bs['n']} p(w)={fnum(bs.get('p_wilcoxon'), '.3f')}")
        print(f"\nPaired comparisons, Critical recall (only combos with >= {MIN_CRIT} Critical rows):")
        for a, b in [('M3', 'M4'), ('M5', 'M4'), ('M6', 'M4'), ('M7', 'M4'), ('P0', 'M4')]:
            bc = agg[scope][f"{a}_vs_{b}__critical_recall"]['by_combo']
            if bc.get('n', 0) == 0:
                continue
            print(f"  {a}->{b}: delta={fnum(bc['mean_delta_b_minus_a'])} "
                  f"better {bc['b_better']}/{bc['n']}  p(t)={fnum(bc.get('p_ttest'), '.3f')} "
                  f"p(w)={fnum(bc.get('p_wilcoxon'), '.3f')}")
    gaps = sum(r['n_gap_rows'] for r in ok)
    print(f"\nRows where the next row is NOT exactly 1 hour later (data gaps): {gaps} in total")
    print("=" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-variants', action='store_true',
                    help='skip M6 and M7 (they need TensorFlow and the trained LSTMs)')
    args = ap.parse_args()

    results = []
    for station in STATIONS:
        for horizon in HORIZONS:
            try:
                results.append(run_combo(station, horizon, not args.no_variants))
            except Exception as e:
                log.error(f"{station} h{horizon} failed: {e}")
                results.append({'station': station, 'horizon': horizon, 'error': str(e)})

    agg = aggregate(results)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump({'protocol': {'n_splits': N_SPLITS, 'gap_rows': GAP,
                                'pca_components': N_PCA_COMPONENTS,
                                'oos_start': str(OOS_START), 'min_critical_rows': MIN_CRIT},
                   'aggregate': agg, 'per_combination': results}, f, indent=2)
    log.info(f"Saved {OUT_PATH}")
    print_summary(results, agg)


if __name__ == "__main__":
    main()