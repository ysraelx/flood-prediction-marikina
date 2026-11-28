# src/data/live_source.py
# Live data source for the API. It asks the PAGASA FFWS site for the latest 10-minute readings,
# cleans them with the SAME functions as the study (src/data/preprocessor.py, the same steps as
# scripts/experiments/preprocess_holdout.py), and exposes the same methods as StoredSource:
#   refresh(), frame(station), series(station)
#
# How it works
#  - The site returns a rolling 24-hour window (144 records) ending at the time you ask for.
#    First refresh: 5 requests per station (about 5 days). Later refreshes: 1 request per station.
#  - Needs the computer clock to be correct and set to Philippine time (the site uses PH time).
#  - The newest hour is held back: only hours that ended at least one full hour ago are used,
#    because the most recent readings are often still "-" (not filled in yet).
#  - The stored combined history is kept underneath (the model code expects it), and the live
#    hours are added on top. Files are written to data/live/ (your processed files are not touched).
#  - If PAGASA fails, the old data stay in use and `note` explains why.
#  - Request delay is 1.5 s like the study scraper: a full first refresh is about 105 s.

import os
import time
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

try:  # Windows certificate store (needed for the PAGASA site, same as the holdout scraper)
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

from src.data import preprocessor as P
from src.data import stale
from src.data.source import StoredSource
from src.models.lstm_model import load_and_merge
from src.models.final_pipeline import STATIONS

log = logging.getLogger(__name__)

BASE_URL = "https://pasig-marikina-tullahanffws.pagasa.dost.gov.ph"
WL_URL = f"{BASE_URL}/water/detail_list.do"
RF_URL = f"{BASE_URL}/rainfall/detail_list.do"

# obscd codes copied from scraper/station_config.py
WL_STATIONS = {
    "Sto Nino": "11104201",
    "Tumana Bridge": "11103203",
    "Rodriguez": "11102201",
    "Nangka": "11103202",
    "San Mateo-1": "11103201",
    "Montalban": "11102202",
    "Burgos": "11102203",
}
# The 7 rainfall gauges that stations use (Mt. Aries is not assigned to any station)
RF_GAUGES = {
    "Marikina (Youth Camp)": "11103107",
    "Boso Boso": "11103103",
    "Macabud": "11102103",
    "Nangka": "11103106",
    "San Mateo-2": "11103101",
    "Sitio Wawa": "11102101",
    "Mt. Campana": "11101102",
}
RENAME = {"Sto.Nino(2nd)": "Sto Nino"}  # same as preprocess_holdout.py
DELAY = 1.5
FULL_QUERIES = 5          # first refresh: 5 x 24 h
KEEP_DAYS = 6             # raw cache length
HEADERS = {
    "Content-Type": "application/x-www-form-urlencoded",
    "Referer": BASE_URL + "/",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
}


# Same rules as scraper/water_level_scraper.py and rainfall_scraper.py
def _clean_wl(raw):
    if raw is None:
        return None
    cleaned = str(raw).replace("(*)", "").strip()
    if cleaned in ("-", "", "null", "None"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _clean_rf(raw):
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if cleaned in ("-", "", "null", "None"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _post(url, obscd, when):
    r = requests.post(
        url,
        data={"obscd": obscd, "ymdhm": when.strftime("%Y%m%d%H%M")},
        headers=HEADERS,
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else []


def fetch_raw(end, n_queries):
    """Ask for n_queries windows of 24 h, ending at `end`, `end`-24h, ... Returns (wl_df, rf_df, ok, failed)."""
    wl_rows, rf_rows = [], []
    ok = failed = 0
    for k in range(n_queries):
        when = end - timedelta(hours=24 * k)
        for name, obscd in WL_STATIONS.items():
            try:
                items = _post(WL_URL, obscd, when)
                ok += 1
            except Exception as e:
                items = []
                failed += 1
                log.warning(f"Live fetch failed: water level {name} at {when:%Y-%m-%d %H:%M}: {e}")
            for it in items:
                ts = it.get("timestr", "")
                if not ts:
                    continue
                wl_rows.append({
                    "station_name": it.get("obsnm"),
                    "obscd": obscd,
                    "datetime": ts,
                    "water_level": _clean_wl(it.get("wl")),
                    "wl_change": it.get("wlchange"),
                    "alertwl": _clean_wl(it.get("alertwl")),
                    "alarmwl": _clean_wl(it.get("alarmwl")),
                    "criticalwl": _clean_wl(it.get("criticalwl")),
                    "raw_wl": it.get("wl"),
                })
            time.sleep(DELAY)
        for name, obscd in RF_GAUGES.items():
            try:
                items = _post(RF_URL, obscd, when)
                ok += 1
            except Exception as e:
                items = []
                failed += 1
                log.warning(f"Live fetch failed: rainfall {name} at {when:%Y-%m-%d %H:%M}: {e}")
            for it in items:
                ts = it.get("timestr", "")
                if not ts:
                    continue
                rf_rows.append({
                    "station_name": it.get("obsnm"),
                    "obscd": obscd,
                    "datetime": ts,
                    "rainfall_mm": _clean_rf(it.get("rf")),
                    "rfday": _clean_rf(it.get("rfday")),
                    "raw_rf": it.get("rf"),
                })
            time.sleep(DELAY)
    return pd.DataFrame(wl_rows), pd.DataFrame(rf_rows), ok, failed


def make_hourly(wl_raw, rf_raw, work_dir):
    """Raw 10-minute rows -> hourly rows, with exactly the steps of preprocess_holdout.py."""
    os.makedirs(work_dir, exist_ok=True)
    wl_path = os.path.join(work_dir, "raw_wl.csv")
    rf_path = os.path.join(work_dir, "raw_rf.csv")
    wl_raw.to_csv(wl_path, index=False)
    rf_raw.to_csv(rf_path, index=False)

    wl = P.load_water_level(wl_path)
    wl["station_name"] = wl["station_name"].replace(RENAME)
    unknown = set(wl["station_name"]) - set(P.THRESHOLDS)
    if unknown:
        raise RuntimeError(f"Unknown water-level station names from PAGASA: {unknown}")
    wl["water_level"] = wl["water_level"].replace(0.0, np.nan)  # 0.0 m = sensor dropout
    rf = P.load_rainfall(rf_path)

    wl_h = P.resample_water_level(wl)
    rf_h = P.resample_rainfall(rf)
    wl_h = P.interpolate_gaps(wl_h, "water_level", max_gap_hours=3)
    rf_h = P.interpolate_gaps(rf_h, "rainfall_mm", max_gap_hours=3)
    wl_h = wl_h.dropna(subset=["water_level"])
    rf_h = rf_h.dropna(subset=["rainfall_mm"])
    wl_h = P.add_risk_labels(wl_h)
    wl_h = wl_h.sort_values(["station_name", "datetime"]).reset_index(drop=True)
    rf_h = rf_h.sort_values(["station_name", "datetime"]).reset_index(drop=True)
    return wl_h, rf_h


def fetch_hourly(end, n_queries, work_dir):
    """Used by scripts/verify_live.py to test the live path on a past period."""
    wl_raw, rf_raw, ok, failed = fetch_raw(end, n_queries)
    if wl_raw.empty or rf_raw.empty:
        raise RuntimeError(f"No data returned (requests ok={ok}, failed={failed})")
    wl_h, rf_h = make_hourly(wl_raw, rf_raw, work_dir)
    return wl_h, rf_h, ok, failed


class LiveSource:
    """Live data on top of the stored history. Falls back to the stored data if PAGASA fails."""

    def __init__(self, data_dir: str, live_dir: str = os.path.join("data", "live")):
        self.stored = StoredSource(data_dir)
        self.live_dir = live_dir
        self.live_ok = False          # True after the first successful live refresh
        self.attempted = False
        self.last_error = None
        self.last_fetch = None        # when PAGASA was last read successfully
        self.last_hour = None         # newest hour in use from the live feed
        self.stats = {}
        self._raw_wl = None
        self._raw_rf = None
        self._frames, self._series = {}, {}

    # ---- same interface as StoredSource ----
    @property
    def name(self):
        return "live" if self.live_ok else "stored"

    @property
    def note(self):
        if not self.live_ok:
            if not self.attempted:
                return "Starting up: showing stored data while the live feed loads."
            return f"Live feed unavailable ({self.last_error}). Showing stored data."
        if self.last_error:
            return (f"The last live update failed ({self.last_error}). "
                    f"Showing the newest data received at {self.last_fetch:%Y-%m-%d %H:%M}.")
        return None

    @property
    def status(self):
        return {
            "live_ok": self.live_ok,
            "last_fetch": self.last_fetch.isoformat(timespec="seconds") if self.last_fetch else None,
            "newest_hour_in_use": str(self.last_hour) if self.last_hour is not None else None,
            "last_error": self.last_error,
            "requests": self.stats,
        }

    def load_stored(self):
        self.stored.refresh()

    def frame(self, station: str):
        return self._frames[station] if self.live_ok else self.stored.frame(station)

    def series(self, station: str):
        return self._series[station] if self.live_ok else self.stored.series(station)

    # ---- live refresh ----
    def _have_recent(self, end):
        if self._raw_wl is None or self._raw_wl.empty:
            return False
        newest = pd.to_datetime(self._raw_wl["datetime"]).max()
        return newest >= pd.Timestamp(end) - pd.Timedelta(hours=20)

    def refresh(self):
        # `attempted` is set only when a refresh has FINISHED (success or failure).
        # While the first refresh is still running (about 2.5 minutes) the note says "Starting up".
        try:
            self._refresh()
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"[:200]
            self.attempted = True
            raise
        else:
            self.attempted = True

    def _refresh(self):
        now = datetime.now()
        end = now.replace(minute=(now.minute // 10) * 10, second=0, microsecond=0)
        n = 1 if self._have_recent(end) else FULL_QUERIES
        log.info(f"Live refresh: {n} request(s) per station, window ends {end:%Y-%m-%d %H:%M}")
        wl_new, rf_new, ok, failed = fetch_raw(end, n)
        self.stats = {"ok": ok, "failed": failed}
        if ok == 0 or wl_new.empty or rf_new.empty:
            raise RuntimeError(f"PAGASA returned no usable data (ok={ok}, failed={failed})")

        # merge into the raw cache; newer fetch wins (an earlier "-" may be filled in later)
        def merge(old, new):
            both = new if old is None or old.empty else pd.concat([old, new], ignore_index=True)
            both = both.drop_duplicates(["obscd", "datetime"], keep="last")
            keep_from = (pd.Timestamp(end) - pd.Timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d %H:%M")
            return both[both["datetime"] >= keep_from].reset_index(drop=True)

        raw_wl = merge(self._raw_wl, wl_new)
        raw_rf = merge(self._raw_rf, rf_new)

        wl_h, rf_h = make_hourly(raw_wl, raw_rf, self.live_dir)
        # hold back the newest hour (it may still be incomplete)
        cut = pd.Timestamp(end).floor("h") - pd.Timedelta(hours=1)
        wl_h = wl_h[wl_h["datetime"] <= cut]
        rf_h = rf_h[rf_h["datetime"] <= cut]
        if wl_h.empty or rf_h.empty:
            raise RuntimeError("No complete hours after cleaning")

        base_wl = pd.read_csv(self.stored.wl_path, parse_dates=["datetime"])
        base_rf = pd.read_csv(self.stored.rf_path, parse_dates=["datetime"])
        wl_c = (pd.concat([base_wl, wl_h[base_wl.columns]], ignore_index=True)
                .drop_duplicates(["station_name", "datetime"], keep="first")
                .sort_values(["station_name", "datetime"]).reset_index(drop=True))
        rf_c = (pd.concat([base_rf, rf_h[base_rf.columns]], ignore_index=True)
                .drop_duplicates(["station_name", "datetime"], keep="first")
                .sort_values(["station_name", "datetime"]).reset_index(drop=True))
        wl_path = os.path.join(self.live_dir, "water_level_hourly.csv")
        rf_path = os.path.join(self.live_dir, "rainfall_hourly.csv")
        wl_c.to_csv(wl_path, index=False)
        rf_c.to_csv(rf_path, index=False)

        frames, series = {}, {}
        for st in STATIONS:
            frames[st] = load_and_merge(wl_path, rf_path, st)
            series[st] = stale.hourly_series(wl_c, st)

        # swap in one step so a request never sees half-updated data
        self._raw_wl, self._raw_rf = raw_wl, raw_rf
        self._frames, self._series = frames, series
        self.live_ok = True
        self.last_error = None
        self.last_fetch = now
        self.last_hour = wl_h["datetime"].max()
        log.info(f"Live data ready. Newest hour in use: {self.last_hour}")