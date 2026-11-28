# tests/test_stale.py
# RUN: pytest tests\test_stale.py
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from src.data import stale


def make(values, start='2025-01-01 00:00'):
    idx = pd.date_range(start, periods=len(values), freq='h')
    return pd.Series(values, index=idx, dtype=float)


def test_trailing_run_of_48_is_stale():
    s = make([14.0] * 5 + [16.54] * 48)
    assert stale.trailing_flat_hours(s) == 48


def test_run_of_47_is_not_stale():
    s = make([14.0] + [16.54] * 47)
    assert stale.trailing_flat_hours(s) == 47
    assert stale.trailing_flat_hours(s) < stale.FLAT_HOURS


def test_missing_hour_breaks_the_run():
    s = make([16.54] * 30 + [np.nan] + [16.54] * 30)
    assert stale.trailing_flat_hours(s) == 30


def test_missing_last_hour_gives_zero():
    s = make([16.54] * 10 + [np.nan])
    assert stale.trailing_flat_hours(s) == 0


def test_rounding_to_two_decimals():
    s = make([16.541, 16.544, 16.539, 16.5401])
    assert stale.trailing_flat_hours(s) == 4


def test_end_argument_cuts_the_series():
    s = make([14.0] * 10 + [15.0] * 60)
    end = s.index[9]
    assert stale.trailing_flat_hours(s, end=end) == 10


def test_flat_runs_matches_flagged_hours():
    s = make([14.0] * 60 + [15.0, 15.2, 15.4])
    runs = stale.flat_runs(s, 48)
    assert len(runs) == 1 and runs[0][3] == 60