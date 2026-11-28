// Station list for the dashboard.
// IMPORTANT: `name` must match the station string the FastAPI backend returns
// in GET /latest (the old code matched on these exact names, so they are kept).
// `label` is only for display.
// Coordinates marked 'approximate' must be checked against the PAGASA gauge
// locations before the defense.
// `evaluated` = station was part of the 4-station evaluation in the paper.
// `stuckShare` = share of hours flagged as stuck-sensor readings, Jul 2024 to Jun 2026.
export const STATIONS = [
  {
    name: 'Sto Nino',
    label: 'Sto. Niño',
    lat: 14.6367,
    lng: 121.0973,
    thresholds: { alert: 15.0, critical: 17.0 },
    coordConfidence: 'high',
    evaluated: true,
    stuckShare: '1.5%',
  },
  {
    name: 'Tumana Bridge',
    label: 'Tumana Bridge',
    lat: 14.6562,
    lng: 121.0973,
    thresholds: { alert: 17.26, critical: 19.26 },
    coordConfidence: 'high',
    evaluated: false,
    stuckShare: '22.9%',
  },
  {
    name: 'Rodriguez',
    label: 'Rodriguez',
    lat: 14.742,
    lng: 121.152,
    thresholds: { alert: 28.8, critical: 30.7 },
    coordConfidence: 'approximate',
    evaluated: true,
    stuckShare: '13.7%',
  },
  {
    name: 'Nangka',
    label: 'Nangka',
    lat: 14.6647,
    lng: 121.108,
    thresholds: { alert: 16.5, critical: 17.7 },
    coordConfidence: 'approximate',
    evaluated: false,
    stuckShare: '90.0%',
  },
  {
    name: 'San Mateo-1',
    label: 'San Mateo-1',
    lat: 14.6944,
    lng: 121.118,
    thresholds: { alert: 18.0, critical: 20.0 },
    coordConfidence: 'approximate',
    evaluated: true,
    stuckShare: '10.7%',
  },
  {
    name: 'Montalban',
    label: 'Montalban',
    lat: 14.731,
    lng: 121.1454,
    thresholds: { alert: 22.4, critical: 23.6 },
    coordConfidence: 'approximate',
    evaluated: false,
    stuckShare: '74.1%',
  },
  {
    name: 'Burgos',
    label: 'Burgos',
    lat: 14.715,
    lng: 121.155,
    thresholds: { alert: 27.4, critical: 28.4 },
    coordConfidence: 'approximate',
    evaluated: true,
    stuckShare: '0.7%',
  },
]

export const HORIZONS = [1, 3, 6]

// Colors: green Normal, yellow Alert, red Critical (same Tailwind tokens as before).
export const RISK_STYLES = {
  Normal: { text: 'text-risk-normal', bg: 'bg-risk-normalBg' },
  Alert: { text: 'text-risk-alert', bg: 'bg-risk-alertBg' },
  Critical: { text: 'text-risk-critical', bg: 'bg-risk-criticalBg' },
}

export const RISK_COLORS = {
  Normal: '#3F7D4F',
  Alert: '#C7871D',
  Critical: '#B3402E',
}

export function getStation(name) {
  return STATIONS.find((s) => s.name === name)
}

// Label shown in the header. Keep in sync with what the backend really loads.
export const MODEL_LABEL =
  'Development build: backend models are being updated to the final M2 design'

export const PROTOTYPE_NOTICE =
  'Research prototype. It runs on stored PAGASA data, not a live feed, and must not be used for evacuation or emergency decisions. In the 20-run evaluation the mean Critical Recall was about 43%, below the 85% benchmark.'