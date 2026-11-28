import { METRICS } from '../data/modelPerformance'

// Explains the three-stage pipeline and shows the DESCRIPTIVE 20-run numbers
// for M1 (non-augmented) and M2 (augmented). No made-up examples.
function row(label) {
  return METRICS.find((m) => m.label === label)
}

export default function AugmentationPanel() {
  const f1 = row('F1, Critical')
  const fa = row('False Critical alarms')
  const caught = row('Critical caught (of 33)')

  return (
    <div className="rounded-xl bg-card border border-river/10 p-5">
      <p className="text-sm font-medium mb-3">How the prediction is made</p>
      <ol className="text-xs text-river/70 space-y-1.5 mb-4 list-decimal pl-4">
        <li>
          LSTM: reads 24 hourly steps of rainfall and water level and forecasts the water level 1, 3 and
          6 hours ahead.
        </li>
        <li>
          Augmentation (M2 only): the last 6 hidden states of the second LSTM layer are weighted
          (recent ones count more) and reduced to 5 values with PCA.
        </li>
        <li>
          Random Forest: gives probabilities for Normal, Alert and Critical. Critical is predicted when
          P(Critical) is 0.45 or higher. Hotspot Severity Score H<sub>b</sub> = P(Alert) + 2 x P(Critical).
        </li>
      </ol>

      <p className="text-xs font-medium mb-2">M1 and M2 in the 20-run evaluation (Critical class)</p>
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="rounded-lg bg-page p-3">
          <p className="text-xs text-river/60 mb-1">Mean Critical F1</p>
          <p className="font-mono text-sm">M1 {(f1.m1[0] * 100).toFixed(2)}%</p>
          <p className="font-mono text-sm">M2 {(f1.m2[0] * 100).toFixed(2)}%</p>
        </div>
        <div className="rounded-lg bg-page p-3">
          <p className="text-xs text-river/60 mb-1">Mean false Critical alarms</p>
          <p className="font-mono text-sm">M1 {fa.m1[0].toFixed(1)}</p>
          <p className="font-mono text-sm">M2 {fa.m2[0].toFixed(1)}</p>
        </div>
        <div className="rounded-lg bg-page p-3">
          <p className="text-xs text-river/60 mb-1">Mean Critical caught (of 33)</p>
          <p className="font-mono text-sm">M1 {caught.m1[0].toFixed(2)}</p>
          <p className="font-mono text-sm">M2 {caught.m2[0].toFixed(2)}</p>
        </div>
      </div>
      <p className="text-[11px] text-river/50 mt-3">
        Descriptive only, from one train/test split. It is not a test of significance. M1 and M2 caught
        a similar number of Critical events. The live predictions above use M2.
      </p>
    </div>
  )
}