# scripts/analysis/collect_lstm_metrics.py
# Run from anywhere: python scripts/analysis/collect_lstm_metrics.py

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import json
import logging
from src.evaluation.lstm_metrics import evaluate_saved_model

logging.basicConfig(level=logging.WARNING)  # quiet the per-model logs, we just want the summary

STATIONS = [
    'Sto Nino', 'Tumana Bridge', 'Rodriguez', 'Nangka',
    'San Mateo-1', 'Montalban', 'Burgos',
]
HORIZONS = [1, 3, 6]

all_results = []

for station in STATIONS:
    for horizon in HORIZONS:
        try:
            result = evaluate_saved_model(station=station, horizon=horizon)
            all_results.append(result)
            print(f"{station:15} h{horizon} | RMSE={result['rmse']:.4f} "
                  f"MAE={result['mae']:.4f} R²={result['r2']:.4f} | "
                  f"{'ALL PASS' if result['all_pass'] else 'partial'}")
        except Exception as e:
            print(f"{station:15} h{horizon} | FAILED: {e}")

with open('models/lstm/all_metrics.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\nSaved: models/lstm/all_metrics.json ({len(all_results)} combinations)")