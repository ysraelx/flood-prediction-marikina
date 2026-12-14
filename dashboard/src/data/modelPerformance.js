// FINAL RESULTS from the thesis (Chapter 4, Tables 15 to 21).
// Paper naming: M1 = non-augmented hybrid, M2 = augmented hybrid.
// Only these two models are shown. Do not add other models here.
// Each entry: [mean, SD, min, max]. Percent metrics are stored as fractions.
// min and max are null where the paper gives only mean and SD.

export const RUN_INFO = {
  runs: 20,
  seeds: '1 to 20',
  testRows: 31993,
  testRowsByClass: { Normal: 26368, Alert: 5313, Critical: 312 },
  scope: '4 stations (Sto. Niño, Rodriguez, San Mateo-1, Burgos) x 3 horizons (1, 3, 6 h) = 12 combinations',
  testPeriod: 'July to November 2026 (data up to 8 November 2026), stuck readings removed',
  criticalNote:
    '312 Critical rows = 104 Critical hours at three horizons. 216 Critical rows (69%) are from Burgos, which also has 4,095 of the 5,313 Alert rows.',
  rowsByStation: [
    { station: 'Sto. Niño', rows: 8448 },
    { station: 'Rodriguez', rows: 9429 },
    { station: 'San Mateo-1', rows: 4847 },
    { station: 'Burgos', rows: 9269 },
  ],
}

export const METRICS = [
  { label: 'Accuracy', type: 'pct', m1: [0.9399, 0.0008, 0.9384, 0.9415], m2: [0.9432, 0.0007, 0.9423, 0.9446] },
  { label: 'Precision, Normal', type: 'pct', m1: [0.9932, 0.0001, 0.993, 0.9934], m2: [0.9933, 0.0002, 0.9929, 0.9936] },
  { label: 'Recall, Normal', type: 'pct', m1: [0.9763, 0.0007, 0.9751, 0.9776], m2: [0.9804, 0.0005, 0.9796, 0.9812] },
  { label: 'F1, Normal', type: 'pct', m1: [0.9847, 0.0004, 0.9841, 0.9853], m2: [0.9868, 0.0002, 0.9865, 0.9873] },
  { label: 'Precision, Alert', type: 'pct', m1: [0.9215, 0.0037, 0.9153, 0.9294], m2: [0.9411, 0.0011, 0.9385, 0.9433] },
  { label: 'Recall, Alert', type: 'pct', m1: [0.7609, 0.0026, 0.7549, 0.7642], m2: [0.7595, 0.0037, 0.7538, 0.7655] },
  { label: 'F1, Alert', type: 'pct', m1: [0.8335, 0.0025, 0.8274, 0.8383], m2: [0.8406, 0.0024, 0.8365, 0.8442] },
  { label: 'Precision, Critical', type: 'pct', m1: [0.1688, 0.0016, 0.165, 0.1711], m2: [0.1727, 0.0029, 0.1689, 0.1779] },
  { label: 'Recall, Critical', type: 'pct', m1: [0.9128, 0.0027, 0.9071, 0.9167], m2: [0.9293, 0.005, 0.9167, 0.9359] },
  { label: 'F1, Critical', type: 'pct', m1: [0.2849, 0.0024, 0.2795, 0.2883], m2: [0.2913, 0.0042, 0.2854, 0.299] },
  { label: 'Critical caught (of 312)', type: 'num', digits: 2, m1: [284.8, 0.83, 283, 286], m2: [289.95, 1.57, 286, 292] },
  { label: 'False Critical alarms', type: 'num', digits: 2, m1: [1402.75, 15.0, 1382, 1442], m2: [1388.9, 25.1, 1346, 1427] },
  { label: 'Time (seconds, RF stage)', type: 'num', digits: 2, m1: [16.61, 4.57, null, null], m2: [17.56, 4.59, null, null] },
  { label: 'Peak memory (MB)', type: 'num', digits: 2, m1: [6.88, 0.16, null, null], m2: [7.18, 0.14, null, null] },
]

// Chart data for the Critical class (percent). sd = standard deviation over 20 runs.
export const CRITICAL_CHART = [
  { name: 'Precision', M1: 16.88, M2: 17.27, M1sd: 0.16, M2sd: 0.29 },
  { name: 'Recall', M1: 91.28, M2: 92.93, M1sd: 0.27, M2sd: 0.5 },
  { name: 'F1', M1: 28.49, M2: 29.13, M1sd: 0.24, M2sd: 0.42 },
]
export const CRITICAL_RECALL_BENCHMARK = 85

// Benchmarks (not changed). "Met" counts are runs out of 20.
export const BENCHMARKS = [
  { name: 'Accuracy >= 85%', m1: 'Met in 20 of 20 runs', m2: 'Met in 20 of 20 runs', met: true },
  {
    name: 'Critical Recall >= 85%',
    m1: 'Met in 20 of 20 runs (mean 91.28%, lowest run 90.71%)',
    m2: 'Met in 20 of 20 runs (mean 92.93%, lowest run 91.67%)',
    met: true,
  },
  { name: 'Correctness (20 unit tests)', m1: '20 of 20 passed', m2: '20 of 20 passed', met: true },
]
export const BENCHMARK_NOTE =
  'The 85% benchmark was not changed. A further 29 automated tests of the dashboard backend were also run (49 tests in all).'

// Critical Recall per horizon (Table 19). 104 Critical rows at each horizon.
export const RECALL_BY_HORIZON = {
  rowsPerHorizon: 104,
  horizons: [1, 3, 6],
  M1: [0.8986, 0.8981, 0.9418],
  M2: [0.925, 0.9082, 0.9548],
}

// Mean confusion matrices over 20 runs, pooled over 31,993 rows (Table 20).
// Rows = true class, columns = predicted class.
export const CONFUSION_MEAN = {
  M1: [
    [25741.8, 323.4, 302.8],
    [170.2, 4042.9, 1099.9],
    [6.0, 21.2, 284.8],
  ],
  M2: [
    [25851.6, 236.7, 279.8],
    [168.4, 4035.4, 1109.2],
    [6.0, 16.0, 290.0],
  ],
}
export const CLASSES = ['Normal', 'Alert', 'Critical']

// Per station (Table 21). Mean of 20 runs; rows pooled over 1, 3 and 6 h.
// recall = null means "not defined" (no Critical rows).
export const STATION_TABLE = [
  { station: 'Sto. Niño', rows: 8448, criticalRows: 72, recall: [0.9021, 0.9417], falseCritical: [189.95, 225.2], accuracy: [0.9703, 0.9688] },
  { station: 'Rodriguez', rows: 9429, criticalRows: 24, recall: [0.9979, 0.9833], falseCritical: [91.45, 100.7], accuracy: [0.977, 0.9765] },
  { station: 'San Mateo-1', rows: 4847, criticalRows: 0, recall: [null, null], falseCritical: [353.7, 341.7], accuracy: [0.921, 0.9252] },
  { station: 'Burgos', rows: 9269, criticalRows: 216, recall: [0.9069, 0.9192], falseCritical: [767.65, 721.3], accuracy: [0.8843, 0.8956] },
]
export const STATION_NOTE =
  'San Mateo-1 has no Critical rows, so its Critical Recall is not defined. Rodriguez has 24 Critical rows (8 hours), so each missed row changes its recall by about 4 percentage points. Each pair of values is M1 / M2.'

// LSTM regression on the test split (Table 15). Order: horizon 1, 3, 6 h.
export const LSTM_TABLE = [
  { station: 'Sto. Niño', rmse: [0.049, 0.1048, 0.1573], mae: [0.0218, 0.0594, 0.0962], r2: [0.9961, 0.982, 0.9594] },
  { station: 'Rodriguez', rmse: [0.0561, 0.1226, 0.1902], mae: [0.0151, 0.0415, 0.0729], r2: [0.991, 0.957, 0.8969] },
  { station: 'San Mateo-1', rmse: [0.0683, 0.1543, 0.2436], mae: [0.0351, 0.0726, 0.1156], r2: [0.9845, 0.9209, 0.803] },
  { station: 'Burgos', rmse: [0.0263, 0.054, 0.0759], mae: [0.0091, 0.017, 0.0217], r2: [0.9726, 0.8841, 0.7709] },
]
export const LSTM_INFO =
  'LSTM test period: September 2025 to June 2026. One model per station and horizon (seed 42).'
export const LSTM_BENCHMARK_NOTE =
  'Benchmarks (RMSE < 0.50 m, MAE < 0.35 m, R2 >= 0.85) were met in 12 of 12, 12 of 12 and 10 of 12 combinations. R2 was not met for San Mateo-1 at 6 h (0.8030) and Burgos at 6 h (0.7709). No no-change forecast or other baseline is reported, so the table does not show how much the LSTM adds.'

// The cost of the Critical setting (paper wording).
export const CRITICAL_COST = [
  'The Critical threshold favors Critical Recall at the cost of many false Critical alarms and a lower Alert Recall (about 76%).',
  'About 21% of the 5,313 Alert rows were predicted Critical.',
  'About 78% (M1) and 80% (M2) of false Critical alarms came from true-Alert rows. The rest came from Normal rows (303 and 280 rows, about 1% of Normal rows).',
  'By station, Burgos gave about 55% (M1) and 52% (M2) of the false Critical alarms, and San Mateo-1 about 25% for both.',
  'Whether such alarms are acceptable in practice was not studied.',
]

export const LIMITATIONS = [
  'The Critical rows come from a small number of days (12 calendar days at Burgos, 4 at Sto. Niño, 3 at Rodriguez), and 69% are from Burgos. Rodriguez has only 4 Critical hours in the training and validation rows.',
  'The Random Forest was trained on LSTM outputs that are in-sample for the LSTM training year.',
  'Three stations (Tumana Bridge, Nangka, Montalban) were excluded because of stuck-sensor data. San Mateo-1 has no Critical rows.',
  'Rainfall comes from only one or two gauges per station, and missing rainfall was set to 0.0 mm.',
  'Four Burgos hours (21, 22, 23 and 28 July 2026; 12 rows) were rises of about 1 m within one hour. Almost all were missed (on average 0.5 of 12 rows caught by M1 and 1.0 by M2). Without these 12 rows, mean Critical Recall would be 94.78% (M1) and 96.32% (M2). These hours were not checked against other PAGASA records.',
  'Whether the result holds in another period was not tested.',
  'Hotspot mapping at barangay level was not evaluated, and the Hotspot Severity Score was not evaluated against observed flooding.',
  'The dashboard was checked with automated tests. It was not rated by users, and live predictions were not scored against later observations.',
  'Descriptive only. No significance test. No simpler baseline is reported, so the study does not show that the hybrid is better than simpler models.',
]

// Required disclosure (Chapter 5 of the paper). Must stay on the Performance tab.
export const DISCLOSURE =
  'The Critical decision threshold was chosen on validation data, and the setting was designed after an earlier evaluation in which the benchmark was not met.'