import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts'
import { MACRO_F1_BY_MODEL, AUGMENTATION_COMPARISON } from '../data/modelPerformance'

const BAR_COLORS = ['#9CA9B2', '#9CA9B2', '#9CA9B2', '#0F3D5C']

export default function PerformancePage() {
  const c = AUGMENTATION_COMPARISON

  return (
    <div className="space-y-6">
      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-4">Macro-F1 by model configuration</p>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={MACRO_F1_BY_MODEL} margin={{ top: 4, right: 8, left: -16, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#0F3D5C10" vertical={false} />
            <XAxis dataKey="model" tick={{ fontSize: 12, fill: '#0F3D5C99' }} axisLine={false} tickLine={false} />
            <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: '#0F3D5C99' }} axisLine={false} tickLine={false} />
            <Tooltip
              formatter={(v, _n, entry) => [v.toFixed(4), entry.payload.label]}
              contentStyle={{ fontSize: 12, borderRadius: 8, border: '1px solid #0F3D5C20' }}
            />
            <Bar dataKey="macroF1" radius={[6, 6, 0, 0]}>
              {MACRO_F1_BY_MODEL.map((_, i) => (
                <Cell key={i} fill={BAR_COLORS[i]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <p className="text-xs text-river/50 mt-2">
          M4 (augmented, proposed) is the only configuration receiving temporally weighted LSTM hidden states.
        </p>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-4">M3 vs M4 — statistical validation</p>
        <div className="grid grid-cols-2 gap-4 mb-4">
          <div className="rounded-lg bg-page p-3">
            <p className="text-xs text-river/60 mb-1">&Delta; Macro-F1</p>
            <p className="font-mono text-lg font-medium">+{c.deltaMacroF1.toFixed(4)}</p>
            <p className="text-xs text-river/50">p &lt; {c.pMacroF1}</p>
          </div>
          <div className="rounded-lg bg-page p-3">
            <p className="text-xs text-river/60 mb-1">&Delta; Critical-class recall</p>
            <p className="font-mono text-lg font-medium">+{c.deltaCriticalRecall.toFixed(4)}</p>
            <p className="text-xs text-river/50">p = {c.pCriticalRecall}</p>
          </div>
        </div>
        <p className="text-xs text-river/60">
          M4 outperformed M3 in {c.combosFavoringM4_macroF1} station-horizon combinations on Macro-F1,
          and {c.combosFavoringM4_criticalRecall} on Critical-class recall.
        </p>
        <p className="text-xs text-river/40 mt-3">
          Outlier — {c.outlier.combo}: &Delta;F1 = {c.outlier.deltaF1}. {c.outlier.note}
        </p>
      </div>
    </div>
  )
}
