# src/api/main.py
# FastAPI backend for the final system (paper M2, augmented hybrid).
# Models are loaded once at startup; a prediction sweep runs at startup and then every hour.
#
# Data source (environment variable FLOOD_DATA_SOURCE):
#   stored (default)  stored CSV files (data/processed/combined)
#   live              PAGASA live readings on top of the stored history. If the live feed
#                     fails, the API keeps using the stored data and says so (source_note).
#
# RUN (project root, venv active):
#   python -m src.api.main                       (stored)
#   set FLOOD_DATA_SOURCE=live                   (Windows Command Prompt)
#   python -m src.api.main                       (live)
#
# Endpoints:
# GET /health         model load status, last sweep, design summary, live status
# GET /latest         cached predictions for all stations x horizons
# GET /replay?as_of=  same, computed as if the data ended at that hour
# POST /predict       fresh prediction for one station and horizon

import os
import json
import logging
import threading
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from apscheduler.schedulers.background import BackgroundScheduler

from src.models import final_pipeline as fp
from src.data import stale
from src.data.source import StoredSource

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

STATIONS = fp.STATIONS
HORIZONS = fp.HORIZONS
EXPECTED = len(STATIONS) * len(HORIZONS)
STALE_HOURS = stale.FLAT_HOURS

DATA_SOURCE = os.getenv('FLOOD_DATA_SOURCE', 'stored').strip().lower()
DATA_DIR = os.getenv('FLOOD_DATA_DIR', fp.DATA_DIR)
CORS_ORIGINS = [o.strip() for o in os.getenv(
    'FLOOD_CORS_ORIGINS', 'http://localhost:5173,http://127.0.0.1:5173').split(',') if o.strip()]

app = FastAPI(
    title="Marikina Flood Prediction API",
    description="Flood risk prediction and station-level hotspot mapping, Marikina River "
                "(augmented hybrid LSTM-Random Forest). Research prototype.",
    version="2.1.0",
)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

MODELS = {}          # (station, horizon) -> fp.StationModel
SOURCE = None        # StoredSource or LiveSource
LATEST = {}          # (station, horizon) -> prediction dict
LATEST_TIME: Optional[datetime] = None
MANIFEST = {}
MODEL_LOCK = threading.Lock()    # TensorFlow models are not used from two threads at once
STATE_LOCK = threading.Lock()
REFRESH_LOCK = threading.Lock()  # only one data refresh + sweep at a time
scheduler = BackgroundScheduler()


# ── Loading ────────────────────────────────────────────────────────────────────

def load_manifest():
    global MANIFEST
    path = os.path.join(fp.DASH_DIR, 'manifest.json')
    if os.path.exists(path):
        with open(path) as f:
            MANIFEST = json.load(f)


def load_all_models():
    log.info("Loading dashboard models (final M2 design)...")
    for st in STATIONS:
        for h in HORIZONS:
            try:
                MODELS[(st, h)] = fp.load_station_model(st, h)
            except FileNotFoundError as e:
                log.warning(f"  Skipping {st} h{h}: missing file {e}")
            except Exception as e:
                log.error(f"  Failed to load {st} h{h}: {e}")
    log.info(f"Models loaded: {len(MODELS)}/{EXPECTED}")


# ── Prediction ─────────────────────────────────────────────────────────────────

def predict_one(station: str, horizon: int, as_of=None) -> dict:
    sm = MODELS.get((station, horizon))
    if sm is None:
        raise ValueError(f"No model loaded for {station} h{horizon}")
    window, status = fp.latest_window(SOURCE.frame(station), as_of)
    if window is None:
        raise ValueError(f"{station} h{horizon}: {status}")
    with MODEL_LOCK:
        res = fp.predict_window(sm, window)

    end = window['datetime'].iloc[-1]
    flat = stale.trailing_flat_hours(SOURCE.series(station), end=end)
    p = res['probabilities']
    return {
        'station': station,
        'horizon': horizon,
        'as_of': end.isoformat(),
        'target_time': (end + pd.Timedelta(hours=horizon)).isoformat(),
        'predicted_water_level_m': round(res['predicted_water_level_m'], 3),
        'current_water_level_m': round(res['current_water_level_m'], 3),
        'recent_rainfall_mm': round(float(window['rainfall_mm'].tail(6).sum()), 2),
        'risk_class': res['risk_class'],
        'probabilities': {k: round(v, 4) for k, v in p.items()},
        'hotspot_severity_score': round(p['Alert'] + 2 * p['Critical'], 4),
        'is_stale': bool(flat >= STALE_HOURS),
        'flat_hours': int(flat),
        'evaluated': station in fp.EVALUATED_STATIONS,
        'model': 'M2',
    }


def sweep(as_of=None):
    preds, skipped = [], []
    for st in STATIONS:
        for h in HORIZONS:
            try:
                preds.append(predict_one(st, h, as_of))
            except Exception as e:
                skipped.append({'station': st, 'horizon': h, 'reason': str(e)})
                log.error(f"  Prediction failed for {st} h{h}: {e}")
    return preds, skipped


def payload(preds, skipped, mode, updated):
    as_of_values = sorted(p['as_of'] for p in preds)
    return {
        'last_updated': updated.isoformat(timespec='seconds') if updated else None,
        'data_source': SOURCE.name if SOURCE else None,
        'source_note': getattr(SOURCE, 'note', None),
        'mode': mode,
        'data_as_of': as_of_values[-1] if as_of_values else None,
        'count': len(preds),
        'predictions': preds,
        'skipped': skipped,
    }


def store_sweep():
    """Run a prediction sweep on the current data and keep it as the latest result."""
    global LATEST, LATEST_TIME
    log.info("Running prediction sweep...")
    preds, skipped = sweep()
    with STATE_LOCK:
        LATEST = {(p['station'], p['horizon']): p for p in preds}
        LATEST_TIME = datetime.now()
    log.info(f"Sweep complete: {len(preds)}/{EXPECTED} succeeded")


def run_scheduled_sweep():
    if not REFRESH_LOCK.acquire(blocking=False):
        log.info("A refresh is already running; skipping this one")
        return
    try:
        try:
            SOURCE.refresh()
        except Exception as e:
            log.error(f"Could not refresh data, keeping the previous data: {e}")
        store_sweep()
    finally:
        REFRESH_LOCK.release()


@app.on_event("startup")
def startup_event():
    global SOURCE
    if DATA_SOURCE not in ('stored', 'live'):
        raise RuntimeError("FLOOD_DATA_SOURCE must be 'stored' or 'live'")
    load_manifest()
    if DATA_SOURCE == 'live':
        from src.data.live_source import LiveSource   # imported only in live mode
        SOURCE = LiveSource(DATA_DIR)
        SOURCE.load_stored()          # stored history first, so the API answers at once
        load_all_models()
        store_sweep()                 # first result from stored data
        # first live refresh in the background (about 2 minutes), then every hour
        scheduler.add_job(run_scheduled_sweep, 'date',
                          run_date=datetime.now() + timedelta(seconds=5), id='first_live')
    else:
        SOURCE = StoredSource(DATA_DIR)
        SOURCE.refresh()
        load_all_models()
        run_scheduled_sweep()
    scheduler.add_job(run_scheduled_sweep, 'interval', hours=1, id='hourly_predict')
    scheduler.start()
    log.info(f"Scheduler started: predictions refresh hourly (data source: {DATA_SOURCE})")


@app.on_event("shutdown")
def shutdown_event():
    if scheduler.running:
        scheduler.shutdown()


# ── Request models ─────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    station: str
    horizon: int
    as_of: Optional[str] = None


def parse_time(text: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(text)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Cannot read time '{text}'. "
                            "Use a form like 2025-10-01 12:00")
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        'status': 'ok' if len(MODELS) == EXPECTED and LATEST else 'degraded',
        'models_loaded': len(MODELS),
        'expected_models': EXPECTED,
        'data_source': SOURCE.name if SOURCE else None,
        'requested_data_source': DATA_SOURCE,
        'source_note': getattr(SOURCE, 'note', None),
        'live': getattr(SOURCE, 'status', None),
        'last_prediction_sweep': LATEST_TIME.isoformat(timespec='seconds') if LATEST_TIME else None,
        'design': {
            'model': 'M2 augmented hybrid (LSTM -> H_aug -> PCA -> Random Forest)',
            'pca_components': fp.N_PCA,
            'critical_threshold_tau': fp.TAU,
            'seed': MANIFEST.get('seed'),
            'built_at': MANIFEST.get('built_at'),
        },
    }


@app.get("/latest")
def latest(station: Optional[str] = None):
    if not LATEST:
        raise HTTPException(status_code=503, detail="No predictions available yet")
    with STATE_LOCK:
        preds = [p for (st, _), p in LATEST.items() if not station or st == station]
        updated = LATEST_TIME
    if station and not preds:
        raise HTTPException(status_code=404, detail=f"No data for station '{station}'")
    return payload(preds, [], 'latest', updated)


@app.get("/replay")
def replay(as_of: str = Query(..., description="Hour to replay, e.g. 2025-10-01 12:00")):
    ts = parse_time(as_of)
    preds, skipped = sweep(ts)
    if not preds:
        raise HTTPException(status_code=404,
                            detail=f"No predictions possible at {as_of} (before the data starts "
                                   "or inside a data gap)")
    return payload(preds, skipped, 'replay', datetime.now())


@app.post("/predict")
def predict(req: PredictRequest):
    if req.station not in STATIONS:
        raise HTTPException(status_code=400, detail=f"Unknown station. Valid: {STATIONS}")
    if req.horizon not in HORIZONS:
        raise HTTPException(status_code=400, detail=f"Unknown horizon. Valid: {HORIZONS}")
    ts = parse_time(req.as_of) if req.as_of else None
    try:
        return predict_one(req.station, req.horizon, ts)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        log.error(f"Predict failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)