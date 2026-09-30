# Marikina flood prediction — dashboard

Phase 8 of the thesis project. React + Vite + Tailwind frontend consuming
the FastAPI backend (`src/api/main.py`) at `GET /latest` and `GET /health`.

## Setup

```bash
npm install
cp .env.example .env      # then edit VITE_API_URL if your backend isn't on localhost:8000
npm run dev
```

Make sure the FastAPI backend is running first (`python -m src.api.main`
from the project root), otherwise the dashboard will show a connection
error banner instead of data.

## What's here

- `src/App.jsx` — top-level layout, tab switching (Live predictions / Model performance), polling
- `src/api.js` — the only place that talks to the backend; change VITE_API_URL, not this file, to point elsewhere
- `src/components/StationCard.jsx` — one card per station: water level, risk class, probability bar
- `src/components/HotspotMap.jsx` — Leaflet map, marker color/size driven by hotspot_severity_score
- `src/components/AugmentationPanel.jsx` — the M3-vs-M4 comparison, using data from `src/data/modelPerformance.js`
- `src/pages/PerformancePage.jsx` — Macro-F1 bar chart (M1–M4) and the paired t-test summary

## Known TODOs / things to verify before defending

1. **Station coordinates** (`src/data/stations.js`) — Sto Nino and Tumana Bridge
   are barangay-centroid coordinates from a verified public source (high
   confidence). Rodriguez, Nangka, San Mateo-1, Montalban, and Burgos are
   *municipality-level approximations* — good enough for a city-zoom map,
   but confirm the actual gauge/bridge location on Google Maps before your
   defense if precision matters to your panel.

2. **`src/data/modelPerformance.js` is fallback data** copied from your
   Chapter 4 draft (Macro-F1 by model, the M3-vs-M4 paired t-test numbers).
   Regenerate the real files by running, from the project root:
   ```bash
   python -m src.pipeline.train_all_rf
   python scripts\analysis\aggregate_analysis.py
   ```
   Then replace the contents of `modelPerformance.js` with values parsed
   from `models/rf/aggregate_analysis.json` so the dashboard reflects your
   actual latest training run, not a hardcoded snapshot.

3. **`TRAJECTORY_EXAMPLES` in `modelPerformance.js`** are illustrative
   (mirroring your Chapter 3 TC-R02/TC-R04 test cases) — not live M3
   predictions. If you want this panel to show a real M3-vs-M4 disagreement
   from your held-out test set, that needs either a live M3 endpoint added
   to `main.py`, or precomputed results exported alongside the JSON above.

4. **`as_of` timestamps are frozen at the end of your dataset**
   (2026-06-30), since the backend replays stored CSVs rather than live
   PAGASA data. The dashboard doesn't currently flag this — consider adding
   a note in the UI if "real-time" claims come up during your defense.
