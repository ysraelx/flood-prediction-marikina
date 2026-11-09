// Coordinates are barangay/municipality-level approximations (see README —
// verify against the exact PAGASA gauge location before defending).
export const STATIONS = [
  {
    name: 'Sto Nino',
    lat: 14.6367,
    lng: 121.0973,
    thresholds: { alert: 15.0, critical: 17.0 },
    coordConfidence: 'high',
  },
  {
    name: 'Tumana Bridge',
    lat: 14.6562,
    lng: 121.0973,
    thresholds: { alert: 17.26, critical: 19.26 },
    coordConfidence: 'high',
  },
  {
    name: 'Rodriguez',
    lat: 14.7420,
    lng: 121.1520,
    thresholds: { alert: 28.80, critical: 30.70 },
    coordConfidence: 'approximate',
  },
  {
    name: 'Nangka',
    lat: 14.6647,
    lng: 121.1080,
    thresholds: { alert: 16.50, critical: 17.70 },
    coordConfidence: 'approximate',
  },
  {
    name: 'San Mateo-1',
    lat: 14.6944,
    lng: 121.1180,
    thresholds: { alert: 18.0, critical: 20.0 },
    coordConfidence: 'approximate',
  },
  {
    name: 'Montalban',
    lat: 14.7310,
    lng: 121.1454,
    thresholds: { alert: 22.40, critical: 23.60 },
    coordConfidence: 'approximate',
  },
  {
    name: 'Burgos',
    lat: 14.7150,
    lng: 121.1550,
    thresholds: { alert: 27.40, critical: 28.40 },
    coordConfidence: 'approximate',
  },
]

export const HORIZONS = [1, 3, 6]

export const RISK_STYLES = {
  Normal: { text: 'text-risk-normal', bg: 'bg-risk-normalBg' },
  Alert: { text: 'text-risk-alert', bg: 'bg-risk-alertBg' },
  Critical: { text: 'text-risk-critical', bg: 'bg-risk-criticalBg' },
}
