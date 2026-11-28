// FINAL RESULTS from the thesis (Chapter 4). Copied from
// models\rf\m1_m2_repeat_summary.csv and the thesis tables.
// Paper naming: M1 = non-augmented hybrid, M2 = augmented hybrid.
// Only these two models are shown. Do not add other models here.
// Each entry: [mean, SD, min, max]. Percent metrics are stored as fractions.

export const RUN_INFO = {
  runs: 20,
  seeds: '1 to 20',
  testRows: 71406,
  testRowsByClass: { Normal: 69690, Alert: 1683, Critical: 33 },
  scope: '4 stations (Sto. Niño, Rodriguez, San Mateo-1, Burgos) x 3 horizons (1, 3, 6 h)',
  testPeriod: 'September 2025 to June 2026',
}

export const METRICS = [
  { label: 'Accuracy', type: 'pct', m1: [0.9904, 0.0001, 0.9902, 0.9907], m2: [0.9922, 0.0001, 0.9919, 0.9924] },
  { label: 'Precision, Normal', type: 'pct', m1: [0.9974, 0.0, 0.9974, 0.9975], m2: [0.9973, 0.0, 0.9972, 0.9974] },
  { label: 'Recall, Normal', type: 'pct', m1: [0.9933, 0.0001, 0.993, 0.9936], m2: [0.9951, 0.0001, 0.9948, 0.9953] },
  { label: 'F1, Normal', type: 'pct', m1: [0.9954, 0.0001, 0.9952, 0.9955], m2: [0.9962, 0.0001, 0.9961, 0.9963] },
  { label: 'Precision, Alert', type: 'pct', m1: [0.7594, 0.0038, 0.7532, 0.7669], m2: [0.8085, 0.0043, 0.799, 0.816] },
  { label: 'Recall, Alert', type: 'pct', m1: [0.8818, 0.0012, 0.8794, 0.8841], m2: [0.8815, 0.0018, 0.877, 0.8847] },
  { label: 'F1, Alert', type: 'pct', m1: [0.816, 0.0022, 0.8129, 0.8203], m2: [0.8434, 0.0026, 0.8381, 0.8482] },
  { label: 'Precision, Critical', type: 'pct', m1: [0.2788, 0.0141, 0.2549, 0.3061], m2: [0.3962, 0.0175, 0.3714, 0.4412] },
  { label: 'Recall, Critical', type: 'pct', m1: [0.4318, 0.0293, 0.3636, 0.4545], m2: [0.4273, 0.0194, 0.3939, 0.4545] },
  { label: 'F1, Critical', type: 'pct', m1: [0.3387, 0.0182, 0.3038, 0.3659], m2: [0.4111, 0.0171, 0.3824, 0.4478] },
  { label: 'Critical caught (of 33)', type: 'num', digits: 2, m1: [14.25, 0.97, 12, 15], m2: [14.1, 0.64, 13, 15] },
  { label: 'False Critical alarms', type: 'num', digits: 2, m1: [36.85, 1.81, 34, 40], m2: [21.5, 1.05, 19, 23] },
  { label: 'Time (seconds)', type: 'num', digits: 2, m1: [22.49, 1.96, 15.73, 24.98], m2: [25.75, 2.36, 23.67, 29.87] },
  { label: 'Peak memory (MB)', type: 'num', digits: 2, m1: [9.97, 0.18, 9.66, 10.32], m2: [10.3, 0.15, 10.0, 10.52] },
]

// Chart data for the Critical class (percent).
export const CRITICAL_CHART = [
  { name: 'Precision', M1: 27.88, M2: 39.62 },
  { name: 'Recall', M1: 43.18, M2: 42.73 },
  { name: 'F1', M1: 33.87, M2: 41.11 },
]

// Benchmarks (not changed). "Met" counts are runs out of 20.
export const BENCHMARKS = [
  { name: 'Accuracy >= 85%', m1: '20/20 runs met', m2: '20/20 runs met', met: true },
  { name: 'Critical Recall >= 85%', m1: '0/20 runs met (mean 43.18%)', m2: '0/20 runs met (mean 42.73%)', met: false },
  { name: 'Correctness (20 unit tests)', m1: '20 of 20 passed', m2: '20 of 20 passed', met: true },
]

// Mean confusion matrices over 20 runs. Rows = true class, columns = predicted.
export const CONFUSION_MEAN = {
  M1: [
    [69222.6, 458.4, 9.0],
    [171.1, 1484.0, 27.9],
    [7.0, 11.8, 14.2],
  ],
  M2: [
    [69350.4, 339.4, 0.2],
    [178.2, 1483.6, 21.3],
    [7.0, 11.9, 14.1],
  ],
}
export const CLASSES = ['Normal', 'Alert', 'Critical']

// LSTM regression on the test split (Table 1). Order: horizon 1, 3, 6 h.
export const LSTM_TABLE = [
  { station: 'Sto. Niño', rmse: [0.049, 0.1048, 0.1573], mae: [0.0218, 0.0594, 0.0962], r2: [0.9961, 0.982, 0.9594] },
  { station: 'Rodriguez', rmse: [0.0561, 0.1226, 0.1902], mae: [0.0151, 0.0415, 0.0729], r2: [0.991, 0.957, 0.8969] },
  { station: 'San Mateo-1', rmse: [0.0683, 0.1543, 0.2436], mae: [0.0351, 0.0726, 0.1156], r2: [0.9845, 0.9209, 0.803] },
  { station: 'Burgos', rmse: [0.0263, 0.054, 0.0759], mae: [0.0091, 0.017, 0.0217], r2: [0.9726, 0.8841, 0.7709] },
]
export const LSTM_BENCHMARK_NOTE =
  'Benchmarks (RMSE < 0.50 m, MAE < 0.35 m, R2 >= 0.85) were met in 12/12, 12/12 and 10/12 combinations. R2 was not met for San Mateo-1 at 6 h and Burgos at 6 h.'

export const LIMITATIONS = [
  'Only 33 Critical rows in the test split; the Critical results are based on very few events.',
  'The same Critical events were missed in every run, so the miss is not random-seed noise.',
  'Three stations (Tumana Bridge, Nangka, Montalban) were excluded from the evaluation because of stuck-sensor data.',
  'The test period was used in earlier runs, so the results are descriptive and are not a significance test.',
  'One rainfall gauge per station, and missing rainfall was set to 0.0 mm.',
  'No simpler baseline is reported, so the study does not show that the hybrid is better than simpler models.',
]