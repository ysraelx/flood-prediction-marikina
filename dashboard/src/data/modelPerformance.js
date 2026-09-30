// FALLBACK DATA — sourced from Chapter 4 (Results and Discussion), not a live
// file. Replace this module's contents with real values parsed from
// models/rf/aggregate_analysis.json once you regenerate it (see README).
// Everything below matches numbers already reported and defended in the
// thesis draft, so it's safe to ship as-is if regeneration isn't done yet.

export const MACRO_F1_BY_MODEL = [
  { model: 'M1', label: 'Standalone LSTM', macroF1: 0.7306 },
  { model: 'M2', label: 'Standalone RF', macroF1: 0.7868 },
  { model: 'M3', label: 'Non-augmented hybrid', macroF1: 0.7897 },
  { model: 'M4', label: 'Augmented hybrid (proposed)', macroF1: 0.8375 },
]

export const AUGMENTATION_COMPARISON = {
  deltaMacroF1: 0.0478,
  pMacroF1: 0.001, // reported as p < 0.001
  deltaCriticalRecall: 0.0497,
  pCriticalRecall: 0.048,
  combosFavoringM4_macroF1: '20/21',
  combosFavoringM4_criticalRecall: '14/21',
  outlier: {
    combo: 'Tumana Bridge, h6',
    deltaF1: -0.0725,
    note: 'Only 18 Critical and 22 Alert samples of 17,239 rows for this combo — most extreme class scarcity in the study. Treated as evaluation noise, not a failure of the augmentation approach.',
  },
}

// A few representative moments where M3 (non-augmented) and M4 (augmented)
// would have disagreed, mirroring Chapter 3's TC-R02 / TC-R04 test cases.
// Replace with real replayed predictions once you have a way to run M3 live
// or precompute it from the held-out test set.
export const TRAJECTORY_EXAMPLES = [
  {
    station: 'Tumana Bridge',
    horizon: 6,
    predictedLevel: 17.8,
    m3Class: 'Alert',
    m4Class: 'Critical',
    note: 'H_aug detected a rapidly rising trajectory the scalar prediction alone missed.',
  },
  {
    station: 'Sto Nino',
    horizon: 3,
    predictedLevel: 15.5,
    m3Class: 'Alert',
    m4Class: 'Alert',
    note: 'Falling trajectory — both models agree here; augmentation adds confidence, not disagreement.',
  },
]
