# tests/test_correctness.py
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessor import assign_risk_class, interpolate_gaps
from src.models.augmentation import compute_temporal_weights, compute_h_aug


# TC-U01 .. TC-U03: temporal weights (Eq. 3.8b)
def test_weights_sum_to_one():
    assert np.isclose(compute_temporal_weights().sum(), 1.0, atol=1e-6)


def test_weights_increase_toward_recent_hour():
    w = compute_temporal_weights()
    assert np.all(np.diff(w) > 0)


def test_weight_ratio_matches_lambda():
    w = compute_temporal_weights()
    assert np.isclose(w[-1] / w[0], np.exp(0.5 * 5), rtol=1e-4)


# TC-U04 .. TC-U06: H_aug construction (Eq. 3.8c)
def test_h_aug_shape():
    hs = np.random.rand(7, 24, 64).astype(np.float32)
    assert compute_h_aug(hs).shape == (7, 64)


def test_h_aug_of_constant_states_is_constant():
    hs = np.ones((3, 24, 64), dtype=np.float32)
    assert np.allclose(compute_h_aug(hs), 1.0, atol=1e-6)


def test_h_aug_uses_only_last_six_steps():
    hs = np.full((2, 24, 64), 100.0, dtype=np.float32)
    hs[:, -6:, :] = 1.0
    assert np.allclose(compute_h_aug(hs), 1.0, atol=1e-5)


# TC-U07 .. TC-U12: risk class at the official thresholds
@pytest.mark.parametrize("level,station,expected", [
    (14.99, "Sto Nino", "Normal"),
    (15.00, "Sto Nino", "Alert"),
    (16.99, "Sto Nino", "Alert"),
    (17.00, "Sto Nino", "Critical"),
    (27.39, "Burgos", "Normal"),
    (28.40, "Burgos", "Critical"),
])
def test_risk_class_boundaries(level, station, expected):
    assert assign_risk_class(level, station) == expected


# TC-U13: invalid input
def test_risk_class_invalid_inputs():
    assert assign_risk_class(float('nan'), "Sto Nino") is None
    assert assign_risk_class(15.0, "Unknown Station") is None


# TC-U14, TC-U15: gap handling (<= 3 hours bridged, longer gaps kept missing)
def _frame(values):
    return pd.DataFrame({
        'station_name': 'Sto Nino',
        'datetime': pd.date_range('2026-01-01', periods=len(values), freq='h'),
        'water_level': values})


def test_three_hour_gap_is_interpolated():
    out = interpolate_gaps(_frame([10, 10, 10, np.nan, np.nan, np.nan, 14, 14, 14, 14]),
                           'water_level', max_gap_hours=3)
    assert out['water_level'].notna().all()
    assert np.allclose(out['water_level'].iloc[3:6], [11, 12, 13])


def test_four_hour_gap_stays_missing():
    out = interpolate_gaps(_frame([10, 10, np.nan, np.nan, np.nan, np.nan, 16, 16, 16, 16]),
                           'water_level', max_gap_hours=3)
    assert out['water_level'].iloc[2:6].isna().all()


# TC-U16: weights are one per step of the last six hours, all positive
def test_weights_length_and_positive():
    w = compute_temporal_weights()
    assert len(w) == 6
    assert np.all(w > 0)


# TC-U17: H_aug equals the hand-computed weighted sum of the last six hidden states
def test_h_aug_matches_hand_computation():
    rng = np.random.default_rng(0)
    hs = rng.random((4, 24, 64)).astype(np.float32)
    w = compute_temporal_weights()
    expected = np.zeros((4, 64), dtype=np.float64)
    for i in range(6):
        expected += w[i] * hs[:, 24 - 6 + i, :]
    assert np.allclose(compute_h_aug(hs), expected, atol=1e-4)


# TC-U18: Burgos Alert boundary (Alert starts at 27.40 m)
def test_burgos_alert_boundary():
    assert assign_risk_class(27.40, "Burgos") == "Alert"
    assert assign_risk_class(28.39, "Burgos") == "Alert"


# TC-U19: interpolation keeps the observed values unchanged
def test_interpolation_keeps_observed_values():
    values = [10, 10, 10, np.nan, np.nan, 13, 13, 13, 13, 13]
    out = interpolate_gaps(_frame(values), 'water_level', max_gap_hours=3)
    observed = [i for i, v in enumerate(values) if not np.isnan(v)]
    assert np.allclose(out['water_level'].iloc[observed].values,
                       [values[i] for i in observed])


# TC-U20: a series with no gaps is returned unchanged
def test_interpolation_no_gap_unchanged():
    values = [10, 11, 12, 13, 14, 15]
    out = interpolate_gaps(_frame(values), 'water_level', max_gap_hours=3)
    assert np.allclose(out['water_level'].values, values)