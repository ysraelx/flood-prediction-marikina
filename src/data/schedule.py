# src/data/schedule.py
# Small pure helpers for the live check schedule (no network, no models).

import pandas as pd


def is_new_hour(last_swept_hour, newest_hour):
    """True when the newest usable hour is newer than the hour of the last prediction sweep."""
    if newest_hour is None:
        return False
    if last_swept_hour is None:
        return True
    return pd.Timestamp(newest_hour) > pd.Timestamp(last_swept_hour)


def cron_minutes(interval, offset):
    """Minute field for a cron job: every `interval` minutes, starting `offset` minutes
    after the hour. Example: (10, 5) -> '5-59/10' = minutes 5, 15, 25, 35, 45, 55.
    The interval must be between 10 and 60 and divide 60 evenly (PAGASA itself updates
    every 10 minutes, so going below 10 is pointless)."""
    interval = int(interval)
    offset = int(offset)
    if interval < 10 or interval > 60 or 60 % interval != 0:
        raise ValueError("check interval must be 10, 12, 15, 20, 30 or 60 minutes")
    if offset < 0 or offset >= interval:
        raise ValueError("check offset must be from 0 to interval minus 1")
    if interval == 60:
        return str(offset)
    return f"{offset}-59/{interval}"


def minutes_behind(newest_reading, now):
    """How many minutes the newest real reading is behind the clock."""
    return round((pd.Timestamp(now) - pd.Timestamp(newest_reading)).total_seconds() / 60.0, 1)