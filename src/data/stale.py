# src/data/stale.py
# Stuck-sensor ("stale") detection. Same rule as the study:
# a run of 48 or more identical hourly values (to 0.01 m) is stale.
# A missing hour breaks a run.

import numpy as np
import pandas as pd

FLAT_HOURS = 48
FLAT_DECIMALS = 2


def hourly_series(wl: pd.DataFrame, station: str) -> pd.Series:
    """Hourly water level for one station, with NaN for missing hours."""
    s = (wl[wl['station_name'] == station]
         .set_index('datetime')['water_level'].sort_index())
    s = s[~s.index.duplicated()]
    if s.empty:
        return s
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq='h'))


def flat_runs(s: pd.Series, min_hours: int = FLAT_HOURS, decimals: int = FLAT_DECIMALS):
    """Runs of identical rounded readings: list of (start, end, value, length_hours)."""
    v = s.round(decimals)
    same = v.eq(v.shift()) & v.notna()
    grp = (~same).cumsum()
    out = []
    for _, g in v.groupby(grp):
        if len(g) >= min_hours and g.iloc[0] == g.iloc[0]:
            out.append((g.index[0], g.index[-1], float(g.iloc[0]), len(g)))
    return out


def flagged_times(wl: pd.DataFrame, station: str, min_hours: int = FLAT_HOURS):
    """All hourly timestamps that lie inside a flat run of >= min_hours."""
    runs = flat_runs(hourly_series(wl, station), min_hours)
    if not runs:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(np.concatenate(
        [pd.date_range(a, b, freq='h').values for a, b, _, _ in runs]))


def trailing_flat_hours(s: pd.Series, end=None, decimals: int = FLAT_DECIMALS) -> int:
    """
    Length (in hours) of the run of identical values that ends at `end`
    (or at the last hour of the series). 0 if the last hour is missing.
    """
    if s is None or len(s) == 0:
        return 0
    if end is not None:
        end = pd.Timestamp(end).floor('h')
        s = s[s.index <= end]
        if len(s) == 0:
            return 0
        s = s.reindex(pd.date_range(s.index.min(), end, freq='h'))
    vals = s.round(decimals).to_numpy(dtype=float)
    n = len(vals)
    if n == 0 or np.isnan(vals[-1]):
        return 0
    last = vals[-1]
    k = 1
    while k < n:
        x = vals[n - 1 - k]
        if np.isnan(x) or x != last:
            break
        k += 1
    return k