# src/data/source.py
# Data source for the API. Today: StoredSource (CSV files).
# A LiveSource (PAGASA scraper) can be added later with the same three methods:
#   refresh(), frame(station), series(station)

import os
import logging
import pandas as pd

from src.models.lstm_model import load_and_merge
from src.models.final_pipeline import STATIONS
from src.data import stale

log = logging.getLogger(__name__)


class StoredSource:
    name = 'stored'

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.wl_path = os.path.join(data_dir, 'water_level_hourly.csv')
        self.rf_path = os.path.join(data_dir, 'rainfall_hourly.csv')
        self._frames = {}
        self._series = {}

    def refresh(self):
        """Re-read the CSV files. Keeps the old data if reading fails."""
        wl = pd.read_csv(self.wl_path, parse_dates=['datetime'])
        frames, series = {}, {}
        for st in STATIONS:
            frames[st] = load_and_merge(self.wl_path, self.rf_path, st)
            series[st] = stale.hourly_series(wl, st)
        self._frames, self._series = frames, series
        log.info(f"Stored data loaded from {self.data_dir}")

    def frame(self, station: str) -> pd.DataFrame:
        """Merged hourly frame: datetime, water_level, rainfall_mm."""
        return self._frames[station]

    def series(self, station: str) -> pd.Series:
        """Hourly water level (NaN for missing hours), used for stale detection."""
        return self._series[station]