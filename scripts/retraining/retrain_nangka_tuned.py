# scripts/retraining/retrain_nangka_tuned.py
# Run from anywhere: python scripts/retraining/retrain_nangka_tuned.py
#
# Nangka's R² failures at h3/h6 are NOT explained by low test-period
# variance (test/train std ratio = 0.949, essentially normal) — unlike
# San Mateo-1/Montalban/Burgos. This means more training budget has a
# real chance of helping here, unlike those three.

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import logging
import numpy as np
import src.models.lstm_model as lstm_model
from src.evaluation.lstm_metrics import compute_lstm_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# Increase training budget — give the model more room to actually
# converge, rather than stopping early on a harder-to-fit station
lstm_model.PATIENCE = 20
lstm_model.MAX_EPOCHS = 150

TARGETS = [
    ('Nangka', 3),
    ('Nangka', 6),
]

results = []

for station, horizon in TARGETS:
    log.info(f"\nRetraining (tuned): {station} h{horizon} "
             f"(patience={lstm_model.PATIENCE}, max_epochs={lstm_model.MAX_EPOCHS})")
    model, history, X_test, y_test, stats, test_df = lstm_model.train_lstm(
        station=station,
        horizon=horizon,
    )
    y_pred = model.predict(X_test, verbose=0).flatten()
    result = compute_lstm_metrics(y_test, y_pred, stats, station, horizon)
    status = "PASS" if result['all_pass'] else "FAIL"
    log.info(f"  {station} h{horizon}: RMSE={result['rmse']} "
             f"MAE={result['mae']} R²={result['r2']} | {status}")
    results.append(result)

log.info("\n" + "=" * 50)
log.info("TUNED RETRAIN SUMMARY — Nangka")
log.info("=" * 50)
log.info("Previous (before this retrain):")
log.info("  Nangka h3: RMSE=0.1848 MAE=0.0875 R²=0.7963 | R² fail")
log.info("  Nangka h6: RMSE=0.2146 MAE=0.1321 R²=0.7254 | R² fail")
log.info("\nNew results:")
for r in results:
    status = "ALL PASS" if r['all_pass'] else "R² fail (still)"
    log.info(f"  {r['station']} h{r['horizon']}: RMSE={r['rmse']} "
              f"MAE={r['mae']} R²={r['r2']} | {status}")