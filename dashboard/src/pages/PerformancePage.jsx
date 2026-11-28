import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts'
import {
  RUN_INFO,
  METRICS,
  CRITICAL_CHART,
  BENCHMARKS,
  CONFUSION_MEAN,
  CLASSES,
  LSTM_TABLE,
  LSTM_BENCHMARK_NOTE,
  LIMITATIONS,
} from '../data/modelPerformance'

function fmt(entry, metric) {
  const [mean, sd] = entry
  if (metric.type === 'pct') return `${(mean * 100).toFixed(2)}% (SD ${(sd * 100).toFixed(2)})`
  return `${mean.toFixed(metric.digits)} (SD ${sd.toFixed(metric.digits)})`
}

function fmtRange(entry, metric) {
  const [, , min, max] = entry
  if (metric.type === 'pct') return `[${(min * 100).toFixed(2)}, ${(max * 100).toFixed(2)}]`
  return `[${min}, ${max}]`
}

function ConfusionTable({ title, matrix }) {
  return (
    <div className="flex-1 min-w-[240px]">
      <p className="text-xs font-medium mb-2">{title}</p>
      <table className="w-full text-xs border border-river/10">
        <thead>
          <tr className="bg-page text-river/70">
            <th className="p-1.5 text-left font-medium">True \ Predicted</th>
            {CLASSES.map((c) => (
              <th key={c} className="p-1.5 font-medium">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((r, i) => (
            <tr key={CLASSES[i]} className="border-t border-river/10">
              <td className="p-1.5">{CLASSES[i]}</td>
              {r.map((v, j) => (
                <td key={j} className="p-1.5 text-center font-mono">
                  {v.toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 })}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function PerformancePage() {
  return (
    <div className="space-y-6">
      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-2">Evaluation summary</p>
        <p className="text-xs text-river/70">
          Non-augmented hybrid (M1) and augmented hybrid (M2), {RUN_INFO.runs} runs with random seeds{' '}
          {RUN_INFO.seeds}. Test period {RUN_INFO.testPeriod}, {RUN_INFO.testRows.toLocaleString()} rows
          pooled over {RUN_INFO.scope} (Normal {RUN_INFO.testRowsByClass.Normal.toLocaleString()}, Alert{' '}
          {RUN_INFO.testRowsByClass.Alert.toLocaleString()}, Critical {RUN_INFO.testRowsByClass.Critical}).
        </p>
        <p className="text-xs text-river/50 mt-2">
          The test period was also used in earlier runs, so the results are descriptive. The 20 runs
          measure only the effect of random initialization on the same test rows. They are not a test of
          significance.
        </p>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-3">Benchmarks</p>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-river/60 border-b border-river/10">
                <th className="py-2 pr-3 font-medium">Benchmark</th>
                <th className="py-2 pr-3 font-medium">M1</th>
                <th className="py-2 pr-3 font-medium">M2</th>
                <th className="py-2 font-medium">Status</th>
              </tr>
            </thead>
            <tbody>
              {BENCHMARKS.map((b) => (
                <tr key={b.name} className="border-b border-river/5">
                  <td className="py-2 pr-3">{b.name}</td>
                  <td className="py-2 pr-3">{b.m1}</td>
                  <td className="py-2 pr-3">{b.m2}</td>
                  <td className="py-2">
                    <span
                      className={`px-2 py-0.5 rounded ${
                        b.met ? 'bg-risk-normalBg text-risk-normal' : 'bg-risk-criticalBg text-risk-critical'
                      }`}
                    >
                      {b.met ? 'Met' : 'Not met'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-4">Critical class: 20-run mean (%)</p>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={CRITICAL_CHART} margin={{ top: 4, right: 8, left: -16, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#0F3D5C10" vertical={false} />
            <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#0F3D5C99' }} axisLine={false} tickLine={false} />
            <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#0F3D5C99' }} axisLine={false} tickLine={false} />
            <Tooltip
              formatter={(v) => `${v.toFixed(2)}%`}
              contentStyle={{ fontSize: 12, borderRadius: 8, border: '1px solid #0F3D5C20' }}
            />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Bar dataKey="M1" name="M1 (non-augmented)" fill="#9CA9B2" radius={[6, 6, 0, 0]} />
            <Bar dataKey="M2" name="M2 (augmented)" fill="#0F3D5C" radius={[6, 6, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
        <p className="text-xs text-river/50 mt-2">
          Mean Critical Recall is about 43% for both models, below the 85% benchmark.
        </p>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-3">All metrics: mean (SD) [min, max] over 20 runs</p>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-river/60 border-b border-river/10">
                <th className="py-2 pr-3 font-medium">Metric</th>
                <th className="py-2 pr-3 font-medium">M1</th>
                <th className="py-2 font-medium">M2</th>
              </tr>
            </thead>
            <tbody>
              {METRICS.map((m) => (
                <tr key={m.label} className="border-b border-river/5 align-top">
                  <td className="py-2 pr-3">{m.label}</td>
                  <td className="py-2 pr-3 font-mono">
                    {fmt(m.m1, m)}
                    <br />
                    <span className="text-river/40">{fmtRange(m.m1, m)}</span>
                  </td>
                  <td className="py-2 font-mono">
                    {fmt(m.m2, m)}
                    <br />
                    <span className="text-river/40">{fmtRange(m.m2, m)}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-3">Mean confusion matrices (20 runs, rows = true class)</p>
        <div className="flex flex-wrap gap-4">
          <ConfusionTable title="M1 (non-augmented)" matrix={CONFUSION_MEAN.M1} />
          <ConfusionTable title="M2 (augmented)" matrix={CONFUSION_MEAN.M2} />
        </div>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-3">LSTM water level forecast (test split)</p>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-river/60 border-b border-river/10">
                <th className="py-2 pr-3 font-medium">Station</th>
                <th className="py-2 pr-3 font-medium">RMSE (m) 1 / 3 / 6 h</th>
                <th className="py-2 pr-3 font-medium">MAE (m) 1 / 3 / 6 h</th>
                <th className="py-2 font-medium">R2 1 / 3 / 6 h</th>
              </tr>
            </thead>
            <tbody>
              {LSTM_TABLE.map((r) => (
                <tr key={r.station} className="border-b border-river/5">
                  <td className="py-2 pr-3">{r.station}</td>
                  <td className="py-2 pr-3 font-mono">{r.rmse.map((v) => v.toFixed(4)).join(' / ')}</td>
                  <td className="py-2 pr-3 font-mono">{r.mae.map((v) => v.toFixed(4)).join(' / ')}</td>
                  <td className="py-2 font-mono">{r.r2.map((v) => v.toFixed(4)).join(' / ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-river/50 mt-3">{LSTM_BENCHMARK_NOTE}</p>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-3">Limitations</p>
        <ul className="text-xs text-river/70 space-y-1.5 list-disc pl-4">
          {LIMITATIONS.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      </div>
    </div>
  )
}