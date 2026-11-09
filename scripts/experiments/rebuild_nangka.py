# scripts/experiments/rebuild_nangka.py
#
# Rebuilds ONLY the two suspect feature files (Nangka h3 and h6) with the CURRENT LSTMs.
# The old files are copied to *_OLD_backup.npz first. Nothing else is touched.
#
# RUN (venv active):  python scripts\experiments\rebuild_nangka.py

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import shutil
import numpy as np
from src.models.augmentation import build_augmented_features

TARGETS = [('Nangka', 3), ('Nangka', 6)]
OUT_DIR = os.path.join('data', 'processed', 'augmented')
VAR_DIR = os.path.join('data', 'processed', 'augmented_variants')

for station, h in TARGETS:
    safe = station.replace(' ', '_').replace('-', '_')
    path = os.path.join(OUT_DIR, f"{safe}_h{h}.npz")
    backup = path.replace('.npz', '_OLD_backup.npz')
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
        print(f"Backup saved: {backup}")
    old = np.load(backup, allow_pickle=True)['features']

    features, y, dts, raw = build_augmented_features(station=station, horizon=h)

    if old.shape == features.shape:
        d_h = float(np.abs(old[:, :64] - features[:, :64]).max())
        d_w = float(np.abs(old[:, 64] - features[:, 64]).max())
        print(f"{station} h{h}: max diff in H_aug = {d_h:.4f}, in predicted level = {d_w:.4f}")
    else:
        print(f"{station} h{h}: shape changed {old.shape} -> {features.shape}")

    np.savez_compressed(path, features=features, y_true_norm=y,
                        datetimes=dts.astype('datetime64[ns]'), raw_features=raw)
    print(f"Saved: {path}  shape {features.shape}")

    stale = os.path.join(VAR_DIR, f"{safe}_h{h}.npz")
    if os.path.exists(stale):
        os.remove(stale)
        print(f"Removed stale cache: {stale}")

print("\nDone. Now run fair_comparison.py with --include-suspect")