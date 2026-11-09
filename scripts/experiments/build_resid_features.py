# scripts/experiments/build_resid_features.py
# Builds the 70-column feature files from the RESIDUAL LSTMs (models/lstm_resid)
# into data/processed/augmented_resid/.  Existing files are NOT touched.
# RUN (venv active): python scripts\experiments\build_resid_features.py
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

import numpy as np
import train_residual_lstm as T          # registers the custom layers (LastWL, ResidualOut)
from src.models.augmentation import build_augmented_features

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--model-dir', default=T.OUT_DIR)
ap.add_argument('--out-dir', default=os.path.join('data', 'processed', 'augmented_resid'))
args = ap.parse_args()
OUT_DIR = args.out_dir
os.makedirs(OUT_DIR, exist_ok=True)
for station in T.STATIONS:
    for h in T.HORIZONS:
        try:
            feats, y, dts, raw = build_augmented_features(
                station=station, horizon=h, model_dir=args.model_dir,
                wl_path=T.WL_PATH, rf_path=T.RF_PATH)
            safe = station.replace(' ', '_').replace('-', '_')
            np.savez_compressed(os.path.join(OUT_DIR, f"{safe}_h{h}.npz"), features=feats,
                                y_true_norm=y, datetimes=dts.astype('datetime64[ns]'),
                                raw_features=raw)
            print(f"saved {station} h{h} {feats.shape}")
        except Exception as e:
            print(f"FAILED {station} h{h}: {e}")
print("Done. Next: python scripts\\experiments\\fair_comparison.py --include-suspect "
      "--model-dir models/lstm_resid --aug-dir data/processed/augmented_resid "
      "--out models/rf/fair_results_resid.json")