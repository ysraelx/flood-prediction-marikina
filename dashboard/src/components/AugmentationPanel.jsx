import { METRICS } from '../data/modelPerformance'

// Explains the pipeline and shows the DESCRIPTIVE 20-run numbers
// for M1 (non-augmented) and M2 (augmented). No made-up examples.
function row(label) {
  return METRICS.find((m) => m.label === label)
}

const pct = (v) => `${(v * 100).toFixed(2)}%`

export default function AugmentationPanel() {
  const recall = row('Recall, Critical')
  const precision = row('Precision, Critical')
  const fa = row('False Critical alarms')
  const caught = row('Critical caught (of 312)')

  return (
    <div className="rounded-xl bg-card border border-river/10 p-5">
      <p className="text-sm font-medium mb-3">How the prediction is made</p>
      <ol className="text-xs text-river/70 space-y-1.5 mb-4 list-decimal pl-4">
        <li>
          LSTM: reads 24 hourly steps of rainfall and water level and forecasts the water level 1, 3
          and 6 hours ahead.
        </li>
        <li>
          Augmentation (M2 only): the last six hidden states of the second LSTM layer are weighted
          with an exponential time-decay (recent ones count more), giving a 64-value summary that is
          reduced to 5 values with PCA.
        </li>
        <li>
          Random Forest (200 trees): gives probabilities for Normal, Alert and Critical. The class is
          Critical if P(Critical) is at least a threshold τ. τ is set separately for each model and
          each horizon on validation data (July to August 2025), so that the validation Critical
          Recall is at least 0.85. Otherwise the class is Alert if P(Alert) is greater than
          P(Normal), and Normal if not.
        </li>
        <li>
          Hotspot Severity Score H<sub>b</sub> = P(Alert) + 2 x P(Critical), range 0 to 2. Colors are
          green, yellow and red at station level.
        </li>
      </ol>

      <p className="text-xs font-medium mb-2">
        M1 and M2 in the 20-run evaluation (Critical class, 312 Critical rows)
      </p>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="rounded-lg bg-page p-3">
          <p className="text-xs text-river/60 mb-1">Mean Critical Recall</p>
          <p className="font-mono text-sm">M1 {pct(recall.m1[0])}</p>
          <p className="font-mono text-sm">M2 {pct(recall.m2[0])}</p>
        </div>
        <div className="rounded-lg bg-page p-3">
          <p className="text-xs text-river/60 mb-1">Mean Critical Precision</p>
          <p className="font-mono text-sm">M1 {pct(precision.m1[0])}</p>
          <p className="font-mono text-sm">M2 {pct(precision.m2[0])}</p>
        </div>
        <div className="rounded-lg bg-page p-3">
          <p className="text-xs text-river/60 mb-1">Mean false Critical alarms</p>
          <p className="font-mono text-sm">M1 {fa.m1[0].toFixed(1)}</p>
          <p className="font-mono text-sm">M2 {fa.m2[0].toFixed(1)}</p>
        </div>
        <div className="rounded-lg bg-page p-3">
          <p className="text-xs text-river/60 mb-1">Mean Critical caught (of 312)</p>
          <p className="font-mono text-sm">M1 {caught.m1[0].toFixed(1)}</p>
          <p className="font-mono text-sm">M2 {caught.m2[0].toFixed(1)}</p>
        </div>
      </div>
      <p className="text-[11px] text-river/50 mt-3">
        Descriptive only: mean of 20 runs on the July to November 2026 data. It is not shown that the
        augmentation caused the difference. The live predictions use M2. Hotspot mapping at barangay
        level was not evaluated, and the Hotspot Severity Score was not evaluated against observed
        flooding.
      </p>
    </div>
  )
}