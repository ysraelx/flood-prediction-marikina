# scripts/experiments/lstm_regression_metrics.py
# RMSE, MAE, R2 of the clean residual LSTMs on the test period (2025-09 to 2026-06),
# flatline sequences removed, each beside persistence (level stays the same).
# Eligible stations only (data/processed/combined/station_eligibility.csv).
# Descriptive table for Chapter 4. This test period was used in earlier logged
# experiments, so this is NOT a fresh hypothesis test.
# RUN: python scripts\experiments\lstm_regression_metrics.py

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
import tensorflow as tf

# Importing this module also registers the custom layers (LastWL, ResidualOut)
import train_residual_lstm as T
import flatline_check as F
from src.models.lstm_model import (
    load_and_merge, normalize_data, build_sequences, temporal_train_val_test_split,
)

MODEL_DIR = os.path.join('models', 'lstm_resid_clean')
ELIG = os.path.join('data', 'processed', 'combined', 'station_eligibility.csv')
OUT = os.path.join(MODEL_DIR, 'lstm_regression_metrics.csv')
HORIZONS = [1, 3, 6]


def metrics(true, pred):
    err = pred - true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    return rmse, mae, r2


def main():
    elig = pd.read_csv(ELIG)
    stations = elig.loc[elig['eligible'].astype(bool), 'station'].tolist()
    print("Eligible stations:", stations)
    rows = []
    for st in stations:
        safe = st.replace(' ', '_').replace('-', '_')
        for h in HORIZONS:
            name = f"{safe}_h{h}"
            with open(os.path.join(MODEL_DIR, f"{name}_stats.json")) as f:
                stats_saved = json.load(f)
            with open(os.path.join(MODEL_DIR, f"{name}_skill.json")) as f:
                skill_saved = json.load(f)
            flat_hours = int(skill_saved.get('flat_hours', 48))

            df = load_and_merge(T.WL_PATH, T.RF_PATH, st)
            tr, va, te = temporal_train_val_test_split(df)
            tr, stats = normalize_data(tr)
            va, _ = normalize_data(va, stats)
            te, _ = normalize_data(te, stats)
            Xte, yte = build_sequences(te, h)
            if flat_hours > 0:
                flagged = F.flagged_times(st, flat_hours)
                Xte, yte = T.drop_flat(Xte, yte, te, h, flagged)

            model = tf.keras.models.load_model(
                os.path.join(MODEL_DIR, f"{name}_final.keras"), compile=False)
            rng = stats_saved['wl_max'] - stats_saved['wl_min']
            pred = model.predict(Xte, verbose=0).flatten() * rng
            true = yte * rng
            now = Xte[:, -1, 1] * rng

            r_l, m_l, q_l = metrics(true, pred)
            r_p, m_p, q_p = metrics(true, now)
            skill = 1 - r_l / r_p
            check = abs(r_l - float(skill_saved['rmse_lstm']))
            print(f"{st:<12} h{h}: n={len(true):>6} flat={flat_hours} "
                  f"RMSE lstm={r_l:.4f} pers={r_p:.4f} skill={skill:+.3f} "
                  f"| check vs saved RMSE diff={check:.2e}")
            rows.append({
                'station': st, 'horizon': h, 'n_test': len(true), 'flat_hours': flat_hours,
                'rmse_lstm': r_l, 'mae_lstm': m_l, 'r2_lstm': q_l,
                'rmse_persistence': r_p, 'mae_persistence': m_p, 'r2_persistence': q_p,
                'rmse_skill': skill, 'saved_rmse_diff': check,
            })

    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    print("\nSaved", OUT)
    print("\nMean over eligible stations by horizon:")
    print(res.groupby('horizon')[['rmse_lstm', 'rmse_persistence', 'mae_lstm',
                                   'mae_persistence', 'r2_lstm', 'r2_persistence',
                                   'rmse_skill']].mean().round(4).to_string())


if __name__ == "__main__":
    main()