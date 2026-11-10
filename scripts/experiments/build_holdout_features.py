# scripts/experiments/build_holdout_features.py
# Builds the 70-column feature files for ELIGIBLE stations over the COMBINED data
# (old + holdout) using the clean residual LSTMs. Nothing is trained or scored here.
# Output: data/processed/holdout_features/<station>_h<horizon>.npz
# RUN (after holdout_stations.py): python scripts\experiments\build_holdout_features.py

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)

import json
import numpy as np
import pandas as pd
import train_residual_lstm as T  # registers the custom layers (LastWL, ResidualOut)
import flatline_check as F
from src.models.augmentation import build_augmented_features
from src.models.lstm_model import inverse_normalize
from src.data.preprocessor import assign_risk_class

MODEL_DIR = os.path.join('models', 'lstm_resid_clean')
COMB = os.path.join('data', 'processed', 'combined')
WL = os.path.join(COMB, 'water_level_hourly.csv')
RF = os.path.join(COMB, 'rainfall_hourly.csv')
ELIG = os.path.join(COMB, 'station_eligibility.csv')
OLD_FEATS = os.path.join('data', 'processed', 'augmented_resid_clean')
OUT_DIR = os.path.join('data', 'processed', 'holdout_features')
HOLD_START = pd.Timestamp('2026-07-01')
FLAT_HOURS = 48


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    elig = pd.read_csv(ELIG)
    stations = elig.loc[elig['eligible'].astype(bool), 'station'].tolist()
    print("Eligible stations:", stations)
    wl = pd.read_csv(WL, parse_dates=['datetime'])
    summary = []

    for st in stations:
        safe = st.replace(' ', '_').replace('-', '_')
        flagged = F.flagged_times(st, FLAT_HOURS, wl)
        truth = (wl[wl['station_name'] == st].drop_duplicates('datetime')
                 .set_index('datetime')['risk_class'])
        for h in T.HORIZONS:
            feats, y, dts, raw = build_augmented_features(
                station=st, horizon=h, model_dir=MODEL_DIR, wl_path=WL, rf_path=RF)
            dts = pd.DatetimeIndex(dts)
            labels = truth.reindex(dts).values
            if pd.isna(labels).any():
                raise SystemExit(f"STOP: {st} h{h} has target times without a label")
            labels = labels.astype(str)

            with open(os.path.join(MODEL_DIR, f"{safe}_h{h}_stats.json")) as f:
                stats = json.load(f)
            lab2 = np.array([assign_risk_class(inverse_normalize(float(v), stats), st)
                             for v in y]).astype(str)
            label_agree = float((lab2 == labels).mean())

            keep = ~(dts.isin(flagged) | (dts - pd.Timedelta(hours=h)).isin(flagged))
            is_hold = np.asarray(dts >= HOLD_START)

            # reproducibility check against the earlier clean feature files
            diff_txt = "no old file"
            old_path = os.path.join(OLD_FEATS, f"{safe}_h{h}.npz")
            if os.path.exists(old_path):
                old = np.load(old_path, allow_pickle=True)
                old_dts = pd.DatetimeIndex(old['datetimes'])
                idx = dts.get_indexer(old_dts)
                ok = idx >= 0
                d = np.abs(feats[idx[ok]] - old['features'][ok]).max()
                diff_txt = f"max abs diff vs old files = {d:.2e} on {int(ok.sum()):,} rows"

            np.savez_compressed(
                os.path.join(OUT_DIR, f"{safe}_h{h}.npz"),
                features=feats, y_true_norm=y, datetimes=dts.values.astype('datetime64[ns]'),
                raw_features=raw, y_labels=labels, keep=keep, is_holdout=is_hold)

            sel = is_hold & keep
            counts = pd.Series(labels[sel]).value_counts().to_dict()
            print(f"{st:<12} h{h}: rows={len(y):>6} holdout rows={int(is_hold.sum()):>5} "
                  f"kept={int(sel.sum()):>5} classes={counts} | label agree={label_agree:.4f} | {diff_txt}")
            summary.append((st, h, int(sel.sum()), counts))

    print("\nDone. Features saved in", OUT_DIR)


if __name__ == "__main__":
    main()