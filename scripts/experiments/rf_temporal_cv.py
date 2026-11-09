# scripts/experiments/rf_temporal_cv.py
#
# Time-ordered (blocked, expanding-window) cross-validation for the
# M2 / M3 / M4 comparison.
#
# WHY THIS EXISTS
# The original comparison in src/models/rf_comparison.py uses
# StratifiedKFold(shuffle=True) on hourly, overlapping 24-hour windows.
# Neighbouring hours share almost the same input, so shuffled folds can put
# near-duplicates of a test row into the training set, which inflates scores.
# Chapter 3 says the folds are sequential temporal segments, so this script
# makes the code match the text.
#
# PROTOCOL
#   - TimeSeriesSplit, 5 splits, expanding training window.
#   - GAP rows are removed between train and test so no training window
#     overlaps a test window (24h look-back + up to 6h horizon = 30h; GAP=48).
#   - PCA for M4 is fitted on the training part of each fold only.
#   - Same RF hyper-parameters as the original comparison (RF_PARAMS).
#   - Test folds with fewer than 2 classes are skipped (Macro-F1 would be
#     meaningless). Macro-F1 is averaged over the classes that actually occur
#     in that test fold. Critical recall is only computed when the test fold
#     contains Critical samples.
#   - Train Macro-F1 is also reported, so the train-vs-test gap (overfitting
#     evidence) can be shown in the thesis.
#
# RUN (from anywhere, venv active):
#   python scripts\experiments\rf_temporal_cv.py
#
# OUTPUT: models/rf/temporal_cv_results.json  + a summary printed to screen.

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import json
import logging

import numpy as np
from scipy import stats as sstats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import TimeSeriesSplit

from src.models.rf_comparison import (
    STATIONS, HORIZONS, RISK_CLASSES, RF_PARAMS,
    N_PCA_COMPONENTS, RANDOM_STATE, load_station_horizon,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

N_SPLITS = 5
GAP = 48                      # rows (hours) removed between train and test
H_AUG_DIMS = 64               # first 64 columns of features_m4 are H_aug
OUT_PATH = os.path.join('models', 'rf', 'temporal_cv_results.json')
AUGMENTED_DIR = os.path.join('data', 'processed', 'augmented')


# ── helpers ──────────────────────────────────────────────────────────────────
def clean(x):
    """Convert numpy/NaN values to plain JSON-safe values (NaN -> None)."""
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else x


def load_datetimes(station, horizon):
    """Optional: timestamps for each row, used only to print fold date ranges."""
    safe = station.replace(' ', '_').replace('-', '_')
    path = os.path.join(AUGMENTED_DIR, f"{safe}_h{horizon}.npz")
    try:
        data = np.load(path, allow_pickle=True)
        if 'datetimes' in data.files:
            return data['datetimes']
    except Exception:
        pass
    return None


def fold_metrics(y_true, y_pred):
    present = [c for c in RISK_CLASSES if c in set(y_true)]
    macro = np.nan
    if len(present) >= 2:
        macro = f1_score(y_true, y_pred, labels=present,
                         average='macro', zero_division=0)
    crit = np.nan
    if 'Critical' in present:
        crit = recall_score(y_true, y_pred, labels=['Critical'],
                            average='macro', zero_division=0)
    return {'macro_f1': macro, 'critical_recall': crit}


def mean_ignore_nan(values):
    vals = [v for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(vals)) if vals else None


# ── one station-horizon ──────────────────────────────────────────────────────
def run_combo(station, horizon):
    d = load_station_horizon(station, horizon)
    y = np.asarray(d['y_labels'])
    X_m2, X_m3, X_m4 = d['features_m2'], d['features_m3'], d['features_m4']
    dts = load_datetimes(station, horizon)

    tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP)
    folds = []

    for fold_i, (tr, te) in enumerate(tscv.split(X_m4)):
        y_tr, y_te = y[tr], y[te]
        rec = {
            'fold': fold_i,
            'n_train': int(len(tr)),
            'n_test': int(len(te)),
            'test_class_counts': {c: int((y_te == c).sum()) for c in RISK_CLASSES},
        }
        if dts is not None:
            rec['test_start'] = str(dts[te[0]])
            rec['test_end'] = str(dts[te[-1]])

        if len(set(y_te)) < 2:
            rec['skipped'] = 'test fold has fewer than 2 classes'
            folds.append(rec)
            continue

        # M4: PCA on H_aug, fitted on the training part of THIS fold only
        pca = PCA(n_components=N_PCA_COMPONENTS, random_state=RANDOM_STATE)
        h_tr = pca.fit_transform(X_m4[tr, :H_AUG_DIMS])
        h_te = pca.transform(X_m4[te, :H_AUG_DIMS])

        sets = {
            'M2': (X_m2[tr], X_m2[te]),
            'M3': (X_m3[tr], X_m3[te]),
            'M4': (np.concatenate([h_tr, X_m4[tr, H_AUG_DIMS:]], axis=1),
                   np.concatenate([h_te, X_m4[te, H_AUG_DIMS:]], axis=1)),
        }

        for key, (Xtr, Xte) in sets.items():
            clf = RandomForestClassifier(**RF_PARAMS)
            clf.fit(Xtr, y_tr)
            m_te = fold_metrics(y_te, clf.predict(Xte))
            m_tr = fold_metrics(y_tr, clf.predict(Xtr))
            rec[key] = {
                'test_macro_f1': clean(m_te['macro_f1']),
                'test_critical_recall': clean(m_te['critical_recall']),
                'train_macro_f1': clean(m_tr['macro_f1']),
            }
        folds.append(rec)

    valid = [f for f in folds if 'skipped' not in f]
    summary = {
        'station': station, 'horizon': horizon, 'n_samples': int(len(y)),
        'n_valid_folds': len(valid), 'folds': folds,
    }
    if len(valid) < 2:
        summary['skipped_combo'] = 'fewer than 2 usable folds'
        return summary

    for key in ['M2', 'M3', 'M4']:
        te_f1 = [f[key]['test_macro_f1'] for f in valid]
        tr_f1 = [f[key]['train_macro_f1'] for f in valid]
        te_cr = [f[key]['test_critical_recall'] for f in valid]
        summary[key] = {
            'test_macro_f1': mean_ignore_nan(te_f1),
            'train_macro_f1': mean_ignore_nan(tr_f1),
            'train_test_gap': (mean_ignore_nan(tr_f1) - mean_ignore_nan(te_f1))
                              if mean_ignore_nan(te_f1) is not None else None,
            'test_critical_recall': mean_ignore_nan(te_cr),
        }

    d_f1 = [f['M4']['test_macro_f1'] - f['M3']['test_macro_f1'] for f in valid]
    d_cr = [f['M4']['test_critical_recall'] - f['M3']['test_critical_recall']
            for f in valid
            if f['M4']['test_critical_recall'] is not None
            and f['M3']['test_critical_recall'] is not None]
    summary['delta_macro_f1'] = mean_ignore_nan(d_f1)
    summary['delta_critical_recall'] = mean_ignore_nan(d_cr)
    summary['n_folds_with_critical'] = len(d_cr)

    log.info(f"{station} h{horizon}: valid folds={len(valid)}  "
             f"M3={summary['M3']['test_macro_f1']:.3f}  "
             f"M4={summary['M4']['test_macro_f1']:.3f}  "
             f"dF1={summary['delta_macro_f1']:+.3f}")
    return summary


# ── across all combinations ──────────────────────────────────────────────────
def paired_tests(a, b):
    """Paired t-test and Wilcoxon on matching lists (b minus a)."""
    out = {'n': len(a)}
    if len(a) < 3:
        out['note'] = 'too few combinations for a test'
        return out
    t, p = sstats.ttest_rel(b, a)
    out['t'], out['p_ttest'] = clean(t), clean(p)
    try:
        w = sstats.wilcoxon(b, a)
        out['p_wilcoxon'] = clean(w.pvalue)
    except ValueError:
        out['p_wilcoxon'] = None      # all differences were zero
    return out


def aggregate(results):
    usable = [r for r in results if r.get('n_valid_folds', 0) >= 2
              and 'skipped_combo' not in r]
    agg = {'n_combos_total': len(results), 'n_combos_usable': len(usable)}
    if not usable:
        return agg

    for key in ['M2', 'M3', 'M4']:
        agg[f'mean_test_macro_f1_{key}'] = mean_ignore_nan(
            [r[key]['test_macro_f1'] for r in usable])
        agg[f'mean_train_test_gap_{key}'] = mean_ignore_nan(
            [r[key]['train_test_gap'] for r in usable])

    m3 = [r['M3']['test_macro_f1'] for r in usable]
    m4 = [r['M4']['test_macro_f1'] for r in usable]
    agg['macro_f1'] = {
        'mean_delta_M4_minus_M3': mean_ignore_nan([r['delta_macro_f1'] for r in usable]),
        'combos_M4_better': int(sum(1 for a, b in zip(m3, m4) if b > a)),
        **paired_tests(m3, m4),
    }

    uc = [r for r in usable if r.get('delta_critical_recall') is not None]
    c3 = [r['M3']['test_critical_recall'] for r in uc]
    c4 = [r['M4']['test_critical_recall'] for r in uc]
    agg['critical_recall'] = {
        'mean_delta_M4_minus_M3': mean_ignore_nan([r['delta_critical_recall'] for r in uc]),
        'combos_M4_better': int(sum(1 for a, b in zip(c3, c4) if b > a)),
        **paired_tests(c3, c4),
    }
    return agg


def print_summary(agg):
    print("\n" + "=" * 66)
    print("TIME-ORDERED CV SUMMARY  (blocked folds, gap =", GAP, "hours)")
    print("=" * 66)
    print(f"Usable station-horizon combinations: "
          f"{agg['n_combos_usable']} of {agg['n_combos_total']}")
    if agg['n_combos_usable'] == 0:
        return
    for key in ['M2', 'M3', 'M4']:
        print(f"  {key}: test Macro-F1 = {agg[f'mean_test_macro_f1_{key}']:.4f}   "
              f"train-test gap = {agg[f'mean_train_test_gap_{key}']:.4f}")
    for name, label in [('macro_f1', 'Macro-F1'), ('critical_recall', 'Critical recall')]:
        a = agg[name]
        delta = a['mean_delta_M4_minus_M3']
        print(f"\n  {label}: M4 - M3 = {delta:+.4f}  "
              f"(M4 better in {a['combos_M4_better']}/{a['n']} combos)")
        print(f"     paired t-test p = {a.get('p_ttest')}   "
              f"Wilcoxon p = {a.get('p_wilcoxon')}")
    print("\nCompare with the old shuffled-CV result: dF1 = +0.0478, "
          "dCritical-Recall = +0.0497")
    print("=" * 66)


def main():
    results = []
    for station in STATIONS:
        for horizon in HORIZONS:
            try:
                results.append(run_combo(station, horizon))
            except Exception as e:
                log.error(f"{station} h{horizon} failed: {e}")
                results.append({'station': station, 'horizon': horizon,
                                'n_valid_folds': 0, 'error': str(e)})

    agg = aggregate(results)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump({'protocol': {'n_splits': N_SPLITS, 'gap_rows': GAP,
                                'pca_components': N_PCA_COMPONENTS},
                   'aggregate': agg, 'per_combination': results}, f, indent=2)
    log.info(f"Saved {OUT_PATH}")
    print_summary(agg)


if __name__ == "__main__":
    main()