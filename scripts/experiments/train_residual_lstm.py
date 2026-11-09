# scripts/experiments/train_residual_lstm.py
#
# RESIDUAL LSTM: the network predicts the CHANGE from the current water level,
# and the saved model adds the current level back. model.predict(X) therefore
# still returns the predicted LEVEL (normalized), so the rest of the pipeline is unchanged.
#
# - Saves to models/lstm_resid/  (your existing models/lstm/ is NOT touched)
# - Fixed random seed
# - After each training it prints the GATE: skill vs persistence on the test period
#       skill = 1 - RMSE_lstm / RMSE_persistence     (> 0 means the LSTM beats persistence)
#
# RUN (venv active):
#   python scripts\experiments\train_residual_lstm.py --only Nangka:3 --max-epochs 3     (quick smoke test)
#   python scripts\experiments\train_residual_lstm.py --only Sto_Nino:3                  (one real model)
#   python scripts\experiments\train_residual_lstm.py                                    (all 21)
# Use underscores for spaces in --only, e.g. Sto_Nino:3  Tumana_Bridge:6  San_Mateo-1:1

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

import argparse
import json
import logging
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from src.models.lstm_model import (
    LastTimestep, load_and_merge, normalize_data, build_sequences,
    temporal_train_val_test_split, LOOK_BACK, LSTM_UNITS, DROPOUT_RATE,
    BATCH_SIZE, MAX_EPOCHS, PATIENCE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

STATIONS = ['Sto Nino', 'Tumana Bridge', 'Rodriguez', 'Nangka', 'San Mateo-1', 'Montalban', 'Burgos']
HORIZONS = [1, 3, 6]
WL_PATH = 'data/processed/water_level_hourly.csv'
RF_PATH = 'data/processed/rainfall_hourly.csv'
OUT_DIR = os.path.join('models', 'lstm_resid')
FLAT_HOURS = 0     # set by --flat-hours (0 = keep all rows)


@tf.keras.utils.register_keras_serializable(package='flood')
class LastWL(tf.keras.layers.Layer):
    """Current (last input step) normalized water level, shape (batch, 1)."""
    def call(self, x):
        return x[:, -1, 1:2]

    def get_config(self):
        return super().get_config()


@tf.keras.utils.register_keras_serializable(package='flood')
class ResidualOut(tf.keras.layers.Layer):
    """level = scaled_residual * scale + current_level"""
    def __init__(self, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = float(scale)

    def call(self, inputs):
        res, cur = inputs
        return res * self.scale + cur

    def get_config(self):
        cfg = super().get_config()
        cfg['scale'] = self.scale
        return cfg


def build_residual_model(scale):
    inputs = Input(shape=(LOOK_BACK, 2), name='input')
    x = LSTM(LSTM_UNITS, return_sequences=True, name='lstm_1')(inputs)
    x = Dropout(DROPOUT_RATE, name='dropout_1')(x)
    x = LSTM(LSTM_UNITS, return_sequences=True, name='lstm_2')(x)   # same name: augmentation code needs it
    x = Dropout(DROPOUT_RATE, name='dropout_2')(x)
    last = LastTimestep(name='last_step')(x)
    res = Dense(1, name='output_res')(last)
    cur = LastWL(name='current_level')(inputs)
    out = ResidualOut(scale, name='output')([res, cur])
    return Model(inputs=inputs, outputs=out, name='lstm_flood_resid')


def drop_flat(X, y, df, horizon, flagged):
    """Remove sequences whose input window or target hour lies inside a flatline."""
    flag = df['datetime'].isin(flagged).values.astype(int)
    cs = np.concatenate([[0], np.cumsum(flag)])
    i = np.arange(LOOK_BACK, len(df) - horizon)
    keep = (cs[i + horizon] - cs[i - LOOK_BACK]) == 0
    return X[keep], y[keep]


def train_one(station, horizon, max_epochs, seed):
    tf.keras.utils.set_random_seed(seed)
    safe = station.replace(' ', '_').replace('-', '_')
    name = f"{safe}_h{horizon}"
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_and_merge(WL_PATH, RF_PATH, station)
    tr, va, te = temporal_train_val_test_split(df)
    tr, stats = normalize_data(tr)
    va, _ = normalize_data(va, stats)
    te, _ = normalize_data(te, stats)

    Xtr, ytr = build_sequences(tr, horizon)
    Xva, yva = build_sequences(va, horizon)
    Xte, yte = build_sequences(te, horizon)
    if FLAT_HOURS > 0:
        import flatline_check as F
        flagged = F.flagged_times(station, FLAT_HOURS)
        n0 = len(Xtr) + len(Xva) + len(Xte)
        Xtr, ytr = drop_flat(Xtr, ytr, tr, horizon, flagged)
        Xva, yva = drop_flat(Xva, yva, va, horizon, flagged)
        Xte, yte = drop_flat(Xte, yte, te, horizon, flagged)
        log.info(f"  flatline filter: kept {len(Xtr)+len(Xva)+len(Xte):,} of {n0:,} sequences")

    scale = float((ytr - Xtr[:, -1, 1]).std())
    if not scale > 0:
        scale = 1.0
    stats['res_scale'] = scale
    stats['seed'] = seed
    with open(os.path.join(OUT_DIR, f"{name}_stats.json"), 'w') as f:
        json.dump(stats, f, indent=2)

    model = build_residual_model(scale)
    # loss measured in "residual units", so the small changes are not drowned out
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss=lambda yt, yp: tf.reduce_mean(tf.square((yt - yp) / scale)))
    t0 = time.time()
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=max_epochs,
                     batch_size=BATCH_SIZE, verbose=0,
                     callbacks=[EarlyStopping(monitor='val_loss', patience=PATIENCE,
                                              restore_best_weights=True),
                                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5,
                                                  min_lr=1e-6)])
    secs = time.time() - t0

    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')   # plain loss so the file reloads cleanly
    path = os.path.join(OUT_DIR, f"{name}_final.keras")
    model.save(path)

    # GATE: compare with persistence on the test period (meters)
    rng = stats['wl_max'] - stats['wl_min']
    pred = model.predict(Xte, verbose=0).flatten() * rng
    true = yte * rng
    now = Xte[:, -1, 1] * rng
    r_l = float(np.sqrt(np.mean((pred - true) ** 2)))
    r_p = float(np.sqrt(np.mean((now - true) ** 2)))
    skill = 1 - r_l / r_p
    out = {'station': station, 'horizon': horizon, 'epochs': len(hist.history['loss']),
           'train_seconds': round(secs), 'rmse_lstm': r_l, 'rmse_persistence': r_p, 'skill': skill, 'flat_hours': FLAT_HOURS}
    with open(os.path.join(OUT_DIR, f"{name}_skill.json"), 'w') as f:
        json.dump(out, f, indent=2)
    log.info(f"GATE {station} h{horizon}: epochs={out['epochs']} time={secs:.0f}s  "
             f"RMSE lstm={r_l:.4f}  persistence={r_p:.4f}  skill={skill:+.3f}")
    return out


def main():
    global OUT_DIR, FLAT_HOURS
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', help='e.g. Nangka:3 Sto_Nino:6')
    ap.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--flat-hours', type=int, default=0,
                    help='drop training/test sequences that touch flatlines of this many hours')
    ap.add_argument('--out-dir', default=OUT_DIR)
    args = ap.parse_args()
    OUT_DIR, FLAT_HOURS = args.out_dir, args.flat_hours

    jobs = [(s, h) for s in STATIONS for h in HORIZONS]
    if args.only:
        jobs = []
        for item in args.only:
            s, h = item.rsplit(':', 1)
            jobs.append((s.replace('_', ' ') if s.replace('_', ' ') in STATIONS else s, int(h)))
    results = []
    for s, h in jobs:
        log.info(f"=== training residual LSTM: {s} h{h} ===")
        results.append(train_one(s, h, args.max_epochs, args.seed))

    print("\nGATE SUMMARY (skill > 0 = LSTM beats persistence)")
    for r in results:
        print(f"  {r['station']:<14} h{r['horizon']}  skill={r['skill']:+.3f}  "
              f"({r['train_seconds']}s, {r['epochs']} epochs)")
    for hz in HORIZONS:
        v = [r['skill'] for r in results if r['horizon'] == hz]
        if v:
            print(f"  mean skill h{hz}: {np.mean(v):+.3f}  ({sum(x > 0 for x in v)}/{len(v)} positive)")


if __name__ == "__main__":
    main()