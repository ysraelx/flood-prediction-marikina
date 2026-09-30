# scripts/retraining/retrain_nangka_default.py
# Run from anywhere: python scripts/retraining/retrain_nangka_default.py
#
# The tuned attempt (higher patience/epochs) made Nangka h3/h6 WORSE.
# This reverts to the original default hyperparameters (patience=10,
# max_epochs=100) for one final retrain. The previous ("old") weights
# are not recoverable (never committed to git), so this is the best
# available path back toward the original reported performance.

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import logging
from src.models.lstm_model import train_lstm, PATIENCE, MAX_EPOCHS
from src.evaluation.lstm_metrics import compute_lstm_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

log.info(f"Using ORIGINAL default hyperparameters: "
         f"patience={PATIENCE}, max_epochs={MAX_EPOCHS}")

TARGETS = [
    ('Nangka', 3),
    ('Nangka', 6),
]

results = []

for station, horizon in TARGETS:
    log.info(f"\nRetraining (default settings): {station} h{horizon}")
    model, history, X_test, y_test, stats, test_df = train_lstm(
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
log.info("FINAL RETRAIN SUMMARY — Nangka (default hyperparameters)")
log.info("=" * 50)
log.info("For reference:")
log.info("  Original reported : h3 RMSE=0.1848 MAE=0.0875 R²=0.7963")
log.info("                      h6 RMSE=0.2146 MAE=0.1321 R²=0.7254")
log.info("  Tuned attempt      : h3 RMSE=0.2033 MAE=0.0570 R²=0.7536")
log.info("                      h6 RMSE=0.2670 MAE=0.1355 R²=0.5750")
log.info("\nThis run:")
for r in results:
    status = "ALL PASS" if r['all_pass'] else "R² fail"
    log.info(f"  {r['station']} h{r['horizon']}: RMSE={r['rmse']} "
              f"MAE={r['mae']} R²={r['r2']} | {status}")