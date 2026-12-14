# tests/test_live_schedule.py
# Pure logic only: no network, no models. RUN: pytest tests\test_live_schedule.py
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytest
import pandas as pd

from src.data.schedule import is_new_hour, cron_minutes, minutes_behind


def test_new_hour_when_nothing_swept_yet():
    assert is_new_hour(None, pd.Timestamp("2026-11-29 15:00")) is True


def test_same_hour_is_not_new():
    t = pd.Timestamp("2026-11-29 15:00")
    assert is_new_hour(t, t) is False


def test_newer_hour_is_new():
    assert is_new_hour(pd.Timestamp("2026-11-29 15:00"),
                       pd.Timestamp("2026-11-29 16:00")) is True


def test_older_hour_is_not_new():
    assert is_new_hour(pd.Timestamp("2026-11-29 16:00"),
                       pd.Timestamp("2026-11-29 15:00")) is False


def test_no_hour_is_not_new():
    assert is_new_hour(pd.Timestamp("2026-11-29 15:00"), None) is False


def test_cron_default():
    assert cron_minutes(10, 5) == "5-59/10"


def test_cron_other_intervals():
    assert cron_minutes(15, 5) == "5-59/15"
    assert cron_minutes(60, 5) == "5"


@pytest.mark.parametrize("interval,offset", [(5, 0), (7, 0), (10, 10), (10, -1), (90, 0)])
def test_cron_rejects_bad_values(interval, offset):
    with pytest.raises(ValueError):
        cron_minutes(interval, offset)


def test_minutes_behind():
    assert minutes_behind("2026-11-29 15:50", "2026-11-29 16:28") == 38.0