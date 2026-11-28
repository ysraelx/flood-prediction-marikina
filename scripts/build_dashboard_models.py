# scripts/build_dashboard_models.py
# Trains and saves the final M2 (augmented hybrid) Random Forest + PCA for the dashboard,
# for all 7 stations x 3 horizons, using exactly the offline design:
#   LSTM: models/lstm_resid_clean (final residual LSTMs, not retrained here)
#   rows: target time <= 2025-08-30, stuck-sensor rows removed, hold-out (>= 2026-07-01) excluded
#   RF: 200 trees, min_samples_leaf 5, max_features sqrt, balanced_subsample, PCA 5 components
#   tau = 0.45 (applied when predicting)
# It also checks the new pipeline against your existing offline files.
#
# RUN (from the project root, venv active):
#   python scripts\build_dashboard_models.py --seed 1
# Output: models\rf\dashboard_m2\  (the old models\rf\production is not touched)

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import argparse
import json
import time
import datetime

import numpy as np
import pandas as pd
import joblib
import sklearn
import tensorflow as tf
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from src.models import final_pipeline as fp
from src.data import stale

TRAIN_END = pd.Timestamp('2025-08-30')    # same cut as m4_revision.py
TEST_START = pd.Timestamp('2025-09-01')
HOLD_START = pd.Timestamp('2026-07-01')
FEAT_DIR = os.path.join('data', 'processed', 'holdout_features')
REPEAT_CSV = os.path.join('models', 'rf', 'm1_m2_repeat_runs.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1,
                    help='1 to 20 = one of the 20 evaluated runs (default 1)')
    ap.add_argument('--only', nargs='*', help='e.g. Sto_Nino:1 Burgos:6 (skips the pooled check)')
    ap.add_argument('--out-dir', default=fp.DASH_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jobs = [(s, h) for s in fp.STATIONS for h in fp.HORIZONS]
    if args.only:
        jobs = []
        for item in args.only:
            s, h = item.rsplit(':', 1)
            s = s.replace('_', ' ') if s.replace('_', ' ') in fp.STATIONS else s
            jobs.append((s, int(h)))

    wl_all = pd.read_csv(os.path.join(fp.DATA_DIR, 'water_level_hourly.csv'),
                         parse_dates=['datetime'])
    print("Stored data ends at:", wl_all['datetime'].max())
    flagged_cache, truth_cache = {}, {}
    manifest, pooled_y, pooled_P = [], [], []
    problems = []
    t_all = time.time()

    for st, h in jobs:
        t0 = time.time()
        print(f"\n=== {st} h{h} ===")
        rows = fp.build_rows(st, h)
        f, dts = rows['f'], rows['dts']

        if st not in flagged_cache:
            flagged_cache[st] = stale.flagged_times(wl_all, st)
            truth_cache[st] = (wl_all[wl_all['station_name'] == st]
                               .drop_duplicates('datetime')
                               .set_index('datetime')['risk_class'])
        flagged, truth = flagged_cache[st], truth_cache[st]
        labels = truth.reindex(dts).values
        if pd.isna(labels).any():
            raise SystemExit(f"STOP: {st} h{h} has target times without a label")
        labels = labels.astype(str)

        keep = ~(dts.isin(flagged) | (dts - pd.Timedelta(hours=h)).isin(flagged))
        is_hold = np.asarray(dts >= HOLD_START)
        ok = (~is_hold) & keep
        m_all = ok & np.asarray(dts <= TRAIN_END)
        m_test = ok & np.asarray(dts >= TEST_START)
        n_tr = int(m_all.sum())
        print(f"  rows={len(dts):,}  training rows={n_tr:,}  test rows={int(m_test.sum()):,}")
        if n_tr < 10:
            print("  SKIPPED: too few training rows")
            problems.append(f"{st} h{h}: too few training rows")
            continue

        # ── Check against the existing offline feature files (eligible stations only)
        npz_path = os.path.join(FEAT_DIR, f"{fp.safe_name(st)}_h{h}.npz")
        if os.path.exists(npz_path):
            old = np.load(npz_path, allow_pickle=True)
            odts = pd.DatetimeIndex(old['datetimes'])
            same_dts = len(odts) == len(dts) and bool((odts == dts).all())
            if same_dts:
                of = old['features']
                d_pred = float(np.abs(f['M1'][:, 1] - of[:, 64]).max())
                d_racc = float(np.abs(f['M1'][:, 2] - of[:, 65]).max())
                d_roc = float(np.abs(f['M1'][:, 3] - of[:, 66]).max())
                d_h = float(np.abs(f['H'] - of[:, :64]).max())
                same_keep = bool(np.array_equal(keep, old['keep'].astype(bool)))
                same_lab = bool(np.array_equal(labels, np.asarray(old['y_labels']).astype(str)))
                bad = max(d_pred, d_racc, d_roc, d_h) > 1e-4 or not same_keep or not same_lab
                print(f"  CHECK vs offline npz: max diff pred={d_pred:.1e} r_acc={d_racc:.1e} "
                      f"roc={d_roc:.1e} H_aug={d_h:.1e} | keep same={same_keep} "
                      f"labels same={same_lab} -> {'MISMATCH' if bad else 'OK'}")
                if bad:
                    problems.append(f"{st} h{h}: differs from offline feature file")
            else:
                print("  CHECK vs offline npz: row timestamps differ (not comparable)")
                problems.append(f"{st} h{h}: timestamps differ from offline feature file")
        else:
            print("  (no offline feature file for this station; not an evaluated station)")

        # ── Fit PCA + RF (same recipe as m1_m2_repeat.py, M2)
        pca = PCA(n_components=fp.N_PCA, random_state=args.seed)
        Xtr = np.hstack([f['M1'][m_all], pca.fit_transform(f['H'][m_all])])
        rf = RandomForestClassifier(random_state=args.seed, **fp.RF_SETTINGS)
        rf.fit(Xtr, labels[m_all])
        counts = pd.Series(labels[m_all]).value_counts().to_dict()
        print(f"  training class counts: {counts}")

        joblib.dump({
            'pca': pca, 'rf': rf, 'roc_min': rows['roc_min'], 'roc_max': rows['roc_max'],
            'seed': args.seed, 'tau': fp.TAU, 'n_pca': fp.N_PCA, 'train_rows': n_tr,
            'train_class_counts': counts, 'train_end': str(TRAIN_END),
        }, os.path.join(args.out_dir, f"{fp.model_name(st, h)}_m2.joblib"))
        manifest.append({'station': st, 'horizon': h, 'train_rows': n_tr,
                         'class_counts': counts, 'evaluated': st in fp.EVALUATED_STATIONS})

        # ── Test rows, for the pooled check of the 4 evaluated stations
        if st in fp.EVALUATED_STATIONS and m_test.any():
            Xte = np.hstack([f['M1'][m_test], pca.transform(f['H'][m_test])])
            pooled_y.append(labels[m_test])
            pooled_P.append(fp.proba_in_class_order(rf, Xte))
        print(f"  done in {time.time() - t0:.0f}s")

    with open(os.path.join(args.out_dir, 'manifest.json'), 'w') as fh:
        json.dump({'design': 'M2 augmented hybrid (LSTM -> H_aug -> PCA -> Random Forest)',
                   'pca_components': fp.N_PCA, 'tau': fp.TAU, 'seed': args.seed,
                   'rf_settings': {k: str(v) for k, v in fp.RF_SETTINGS.items()},
                   'lstm_dir': fp.LSTM_DIR, 'data_dir': fp.DATA_DIR,
                   'train_end': str(TRAIN_END),
                   'built_at': datetime.datetime.now().isoformat(timespec='seconds'),
                   'sklearn': sklearn.__version__, 'tensorflow': tf.__version__,
                   'models': manifest}, fh, indent=2)

    # ── Pooled check against the 20-run table (same seed, same 12 combinations)
    if not args.only and pooled_y:
        y = np.concatenate(pooled_y)
        P = np.vstack(pooled_P)
        cm = confusion_matrix(y, fp.decide(P), labels=fp.CLASSES)
        print("\n=== Pooled test confusion matrix of the saved dashboard models "
              "(4 stations x 3 horizons) ===")
        print("rows true / cols predicted: Normal, Alert, Critical")
        print(cm)
        print(f"test rows: {int(cm.sum()):,} (paper: 71,406)")
        if os.path.exists(REPEAT_CSV) and 1 <= args.seed <= 20:
            runs = pd.read_csv(REPEAT_CSV)
            r = runs[(runs['model'] == 'M2') & (runs['seed'] == args.seed)]
            if len(r):
                r = r.iloc[0]
                ref = np.array([[r[f'cm_{a}_as_{b}'] for b in fp.CLASSES] for a in fp.CLASSES],
                               dtype=int)
                print(f"Offline run (seed {args.seed}, M2) from {REPEAT_CSV}:")
                print(ref)
                diff = int(np.abs(cm - ref).sum())
                print("MATCH: identical to the offline run." if diff == 0 else
                      f"DIFFERENCE: {diff} predictions differ from the offline run. "
                      "Tell the assistant before using these models.")
                if diff != 0:
                    problems.append(f"pooled confusion differs from offline seed {args.seed}")

    print(f"\nFinished in {(time.time() - t_all) / 60:.1f} minutes. Models in {args.out_dir}")
    if problems:
        print("\nPROBLEMS TO REPORT:")
        for p in problems:
            print(" -", p)
    else:
        print("No problems found.")


if __name__ == "__main__":
    main()