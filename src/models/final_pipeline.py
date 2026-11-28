# src/models/final_pipeline.py
# The FINAL design (paper M2 = augmented hybrid; the M1 columns are built too).
# One shared code path for: building the dashboard models, the API, and the checks.
#
# Random Forest inputs (same as scripts/experiments/m4_revision.py + m1_m2_repeat.py):
#   base (5): current level (norm), predicted level (norm), 6-h rainfall (norm),
#             rate of change (norm), predicted minus current (norm)
#   threshold distances (3, metres): predicted - Alert, predicted - Critical, current - Critical
#   M2 adds PCA(5) of H_aug (weighted last 6 hidden states of LSTM layer 2)
# Critical decision threshold tau = 0.45.
# Mapping to old code names: code M3r = paper M1, code M4r = paper M2.

import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from src.models.lstm_model import (
    LastTimestep,
    build_hidden_state_extractor,
    load_and_merge,
    normalize_data,
    inverse_normalize,
    build_sequences,
    temporal_train_val_test_split,
    LOOK_BACK,
)
from src.models.augmentation import (
    compute_h_aug,
    compute_r_acc,
    compute_roc,
    normalize_r_acc,
    normalize_roc,
    get_roc_range,
)
from src.data.preprocessor import THRESHOLDS

STATIONS = ['Sto Nino', 'Tumana Bridge', 'Rodriguez', 'Nangka',
            'San Mateo-1', 'Montalban', 'Burgos']
HORIZONS = [1, 3, 6]
EVALUATED_STATIONS = ['Sto Nino', 'Rodriguez', 'San Mateo-1', 'Burgos']

LSTM_DIR = os.path.join('models', 'lstm_resid_clean')
DASH_DIR = os.path.join('models', 'rf', 'dashboard_m2')
DATA_DIR = os.path.join('data', 'processed', 'combined')

TAU = 0.45
N_PCA = 5
CLASSES = ['Normal', 'Alert', 'Critical']

RF_SETTINGS = dict(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=5,
    max_features='sqrt',
    class_weight='balanced_subsample',
    n_jobs=-1,
)


# ── Custom layers of the residual LSTM (same definitions as train_residual_lstm.py)
# Not registered globally on purpose, so this file never clashes with the
# experiment script. They are passed to load_model through CUSTOM_OBJECTS.
class LastWL(tf.keras.layers.Layer):
    """Current (last input step) normalized water level, shape (batch, 1)."""
    def call(self, x):
        return x[:, -1, 1:2]

    def get_config(self):
        return super().get_config()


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


CUSTOM_OBJECTS = {
    'LastTimestep': LastTimestep, 'Custom>LastTimestep': LastTimestep,
    'LastWL': LastWL, 'flood>LastWL': LastWL,
    'ResidualOut': ResidualOut, 'flood>ResidualOut': ResidualOut,
}


def safe_name(station: str) -> str:
    return station.replace(' ', '_').replace('-', '_')


def model_name(station: str, horizon: int) -> str:
    return f"{safe_name(station)}_h{horizon}"


def load_lstm(station: str, horizon: int, lstm_dir: str = LSTM_DIR):
    name = model_name(station, horizon)
    model = tf.keras.models.load_model(
        os.path.join(lstm_dir, f"{name}_final.keras"),
        custom_objects=CUSTOM_OBJECTS, compile=False)
    with open(os.path.join(lstm_dir, f"{name}_stats.json")) as f:
        stats = json.load(f)
    return model, build_hidden_state_extractor(model), stats


# ── Features (vectorised: N windows at once; the API uses N = 1) ───────────────

def rf_features(X, station, stats, roc_min, roc_max, extractor, lstm, batch_size=1024):
    """
    X: (N, 24, 2) normalized [rainfall, water level] windows.
    Returns dict: 'M1' (N, 8) inputs without H_aug, 'H' (N, 64) H_aug,
    'pred_m' / 'level_m' predicted and current level in metres.
    """
    hidden = extractor.predict(X, verbose=0, batch_size=batch_size)      # (N, 24, 64)
    pred = lstm.predict(X, verbose=0, batch_size=batch_size).flatten()   # normalized level
    h_aug = compute_h_aug(hidden)                                        # (N, 64)

    rf_seq, wl_seq = X[:, :, 0], X[:, :, 1]
    r_acc = normalize_r_acc(compute_r_acc(rf_seq), stats)
    roc = normalize_roc(compute_roc(wl_seq), stats, roc_min, roc_max)
    level = wl_seq[:, -1].astype(np.float32)
    pred = pred.astype(np.float32)

    lm = np.array([inverse_normalize(float(v), stats) for v in level])
    pm = np.array([inverse_normalize(float(v), stats) for v in pred])
    a = THRESHOLDS[station]['alert']
    c = THRESHOLDS[station]['critical']

    base = np.column_stack([level, pred, r_acc, roc, pred - level]).astype(np.float32)
    c1 = np.column_stack([pm - a, pm - c, lm - c]).astype(np.float32)
    return {'M1': np.hstack([base, c1]), 'H': h_aug, 'pred_m': pm, 'level_m': lm}


def proba_in_class_order(rf, X):
    pr = rf.predict_proba(X)
    P = np.zeros((pr.shape[0], 3))
    for i, c in enumerate(rf.classes_):
        P[:, CLASSES.index(str(c))] = pr[:, i]
    return P


def decide(P, tau: float = TAU):
    """Critical when P(Critical) >= tau, otherwise the more probable of Normal and Alert."""
    idx = np.where(P[:, 2] >= tau, 2, P[:, :2].argmax(axis=1))
    return np.array(CLASSES)[idx]


# ── Rows for training / checking ───────────────────────────────────────────────

def build_rows(station: str, horizon: int, data_dir: str = DATA_DIR, lstm_dir: str = LSTM_DIR):
    """
    All sequences of one station-horizon over the full stored data, built exactly like
    src.models.augmentation.build_augmented_features (same split for the ROC range,
    same normalisation, same target time alignment).
    """
    wl_path = os.path.join(data_dir, 'water_level_hourly.csv')
    rf_path = os.path.join(data_dir, 'rainfall_hourly.csv')
    lstm, extractor, stats = load_lstm(station, horizon, lstm_dir)
    df = load_and_merge(wl_path, rf_path, station)
    train_df, _, _ = temporal_train_val_test_split(df)
    roc_min, roc_max = get_roc_range(train_df)
    norm, _ = normalize_data(df, stats)
    X, y_norm = build_sequences(norm, horizon)
    off = LOOK_BACK + horizon - 1
    dts = pd.DatetimeIndex(norm['datetime'].values[off: off + len(X)])
    f = rf_features(X, station, stats, roc_min, roc_max, extractor, lstm)
    return {'f': f, 'dts': dts, 'df': df, 'stats': stats,
            'roc_min': roc_min, 'roc_max': roc_max}


# ── Serving ────────────────────────────────────────────────────────────────────

class StationModel:
    def __init__(self, station, horizon, lstm, extractor, stats, bundle):
        self.station = station
        self.horizon = horizon
        self.lstm = lstm
        self.extractor = extractor
        self.stats = stats
        self.pca = bundle['pca']
        self.rf = bundle['rf']
        self.roc_min = bundle['roc_min']
        self.roc_max = bundle['roc_max']
        self.bundle_info = {k: bundle[k] for k in ('seed', 'tau', 'n_pca', 'train_rows')
                            if k in bundle}


def load_station_model(station: str, horizon: int,
                       lstm_dir: str = LSTM_DIR, dash_dir: str = DASH_DIR) -> StationModel:
    path = os.path.join(dash_dir, f"{model_name(station, horizon)}_m2.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    lstm, extractor, stats = load_lstm(station, horizon, lstm_dir)
    return StationModel(station, horizon, lstm, extractor, stats, joblib.load(path))


def latest_window(df: pd.DataFrame, as_of=None, look_back: int = LOOK_BACK):
    """
    Last `look_back` hourly rows (up to `as_of` if given).
    Returns (window, 'ok') or (None, reason). The window must be 24 consecutive hours.
    """
    d = df if as_of is None else df[df['datetime'] <= pd.Timestamp(as_of)]
    d = d.tail(look_back)
    if len(d) < look_back:
        return None, 'not_enough_data'
    span = d['datetime'].iloc[-1] - d['datetime'].iloc[0]
    if span != pd.Timedelta(hours=look_back - 1):
        return None, 'gap_in_window'
    return d, 'ok'


def predict_window(sm: StationModel, window: pd.DataFrame) -> dict:
    """Full M2 pipeline for one 24-hour window."""
    norm, _ = normalize_data(window, sm.stats)
    X = norm[['rf_norm', 'wl_norm']].values.reshape(1, LOOK_BACK, 2).astype(np.float32)
    f = rf_features(X, sm.station, sm.stats, sm.roc_min, sm.roc_max, sm.extractor, sm.lstm)
    Xrf = np.hstack([f['M1'], sm.pca.transform(f['H'])])
    P = proba_in_class_order(sm.rf, Xrf)
    return {
        'risk_class': str(decide(P)[0]),
        'probabilities': {c: float(P[0, i]) for i, c in enumerate(CLASSES)},
        'predicted_water_level_m': float(f['pred_m'][0]),
        'current_water_level_m': float(f['level_m'][0]),
    }