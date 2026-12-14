import {
  BarChart,
  Bar,
  ErrorBar,
  ReferenceLine,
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
  CRITICAL_RECALL_BENCHMARK,
  BENCHMARKS,
  BENCHMARK_NOTE,
  RECALL_BY_HORIZON,
  CONFUSION_MEAN,
  CLASSES,
  STATION_TABLE,
  STATION_NOTE,
  LSTM_TABLE,
  LSTM_INFO,
  LSTM_BENCHMARK_NOTE,
  CRITICAL_COST,
  LIMITATIONS,
  DISCLOSURE,
} from '../data/modelPerformance'

function fmt(entry, metric) {
  const [mean, sd] = entry
  if (metric.type === 'pct') return `${(mean * 100).toFixed(2)}% (SD ${(sd * 100).toFixed(2)})`
  return `${mean.toFixed(metric.digits)} (SD ${sd.toFixed(metric.digits)})`
}

// Some rows (time, memory) have no min and max in the paper. Show nothing for them.
function fmtRange(entry, metric) {
  const [, , min, max] = entry
  if (min == null || max == null) return ''
  if (metric.type === 'pct') return `[${(min * 100).toFixed(2)}, ${(max * 100).toFixed(2)}]`
  return `[${min.toLocaleString()}, ${max.toLocaleString()}]`
}

const pct1 = (v) => (v == null ? 'not defined' : `${(v * 100).toFixed(2)}%`)

function ConfusionTable({ title, matrix }) {
  return (
    <div className="flex-1 min-w-[240px]">
      <p className="text-xs font-medium mb-2">{title}</p>
      <div className="overflow-x-auto">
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
    </div>
  )
}

export default function PerformancePage() {
  return (
    <div className="space-y-6">
      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-2">What was evaluated</p>
        <p className="text-xs text-river/70">
          Non-augmented hybrid (M1) and augmented hybrid (M2), {RUN_INFO.runs} runs with paired random
          seeds {RUN_INFO.seeds}. Evaluation data: {RUN_INFO.testPeriod}. {RUN_INFO.testRows.toLocaleString()}{' '}
          rows pooled over {RUN_INFO.scope} (Normal {RUN_INFO.testRowsByClass.Normal.toLocaleString()},
          Alert {RUN_INFO.testRowsByClass.Alert.toLocaleString()}, Critical{' '}
          {RUN_INFO.testRowsByClass.Critical}).
        </p>
        <p className="text-xs text-river/70 mt-2">{RUN_INFO.criticalNote}</p>
        <p className="text-xs text-river/70 mt-2">
          Rows per station:{' '}
          {RUN_INFO.rowsByStation.map((r) => `${r.station} ${r.rows.toLocaleString()}`).join('; ')}.
        </p>
        <p className="text-xs text-river/50 mt-2">
          Descriptive only. No significance test. The 20 runs show only the effect of random
          initialization on the same rows. The live dashboard runs M2.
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
                <tr key={b.name} className="border-b border-river/5 align-top">
                  <td className="py-2 pr-3">{b.name}</td>
                  <td className="py-2 pr-3">{b.m1}</td>
                  <td className="py-2 pr-3">{b.m2}</td>
                  <td className="py-2">
                    <span
                      className={`px-2 py-0.5 rounded whitespace-nowrap ${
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
        <p className="text-xs text-river/50 mt-3">{BENCHMARK_NOTE}</p>
        <p className="text-xs text-river/50 mt-1">{LSTM_BENCHMARK_NOTE}</p>
      </div>

      <div className="rounded-xl bg-risk-alertBg text-risk-alert p-5">
        <p className="text-sm font-medium mb-1">Disclosure</p>
        <p className="text-xs">{DISCLOSURE}</p>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-4">Critical class: mean of 20 runs (%), bars show SD</p>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={CRITICAL_CHART} margin={{ top: 8, right: 8, left: -16, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#0F3D5C10" vertical={false} />
            <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#0F3D5C99' }} axisLine={false} tickLine={false} />
            <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#0F3D5C99' }} axisLine={false} tickLine={false} />
            <Tooltip
              formatter={(v) => (typeof v === 'number' ? `${v.toFixed(2)}%` : v)}
              contentStyle={{ fontSize: 12, borderRadius: 8, border: '1px solid #0F3D5C20' }}
            />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <ReferenceLine
              y={CRITICAL_RECALL_BENCHMARK}
              stroke="#B3402E"
              strokeDasharray="5 4"
              label={{ value: '85% benchmark (Recall)', position: 'insideTopRight', fontSize: 11, fill: '#B3402E' }}
            />
            <Bar dataKey="M1" name="M1 (non-augmented)" fill="#9CA9B2" radius={[6, 6, 0, 0]}>
              <ErrorBar dataKey="M1sd" width={4} stroke="#16232B" strokeWidth={1.5} />
            </Bar>
            <Bar dataKey="M2" name="M2 (augmented)" fill="#0F3D5C" radius={[6, 6, 0, 0]}>
              <ErrorBar dataKey="M2sd" width={4} stroke="#16232B" strokeWidth={1.5} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <p className="text-xs text-river/50 mt-2">
          Mean Critical Recall was 91.28% (M1) and 92.93% (M2). Mean Critical Precision was 16.88% (M1)
          and 17.27% (M2). The dashed line is the 85% benchmark for Recall.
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
        <p className="text-sm font-medium mb-3">
          Critical Recall by forecast horizon (mean of 20 runs, {RECALL_BY_HORIZON.rowsPerHorizon} Critical rows at each horizon)
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-river/60 border-b border-river/10">
                <th className="py-2 pr-3 font-medium">Model</th>
                {RECALL_BY_HORIZON.horizons.map((h) => (
                  <th key={h} className="py-2 pr-3 font-medium">
                    {h} h
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {['M1', 'M2'].map((k) => (
                <tr key={k} className="border-b border-river/5">
                  <td className="py-2 pr-3">{k === 'M1' ? 'M1 (non-augmented)' : 'M2 (augmented)'}</td>
                  {RECALL_BY_HORIZON[k].map((v, i) => (
                    <td key={i} className="py-2 pr-3 font-mono">
                      {pct1(v)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-3">
          Mean confusion matrices (20 runs, {RUN_INFO.testRows.toLocaleString()} rows, rows = true class)
        </p>
        <div className="flex flex-wrap gap-4">
          <ConfusionTable title="M1 (non-augmented)" matrix={CONFUSION_MEAN.M1} />
          <ConfusionTable title="M2 (augmented)" matrix={CONFUSION_MEAN.M2} />
        </div>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-3">Per station (mean of 20 runs, rows pooled over 1, 3 and 6 h)</p>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-river/60 border-b border-river/10">
                <th className="py-2 pr-3 font-medium">Station</th>
                <th className="py-2 pr-3 font-medium">Rows</th>
                <th className="py-2 pr-3 font-medium">Critical rows</th>
                <th className="py-2 pr-3 font-medium">Critical Recall (M1 / M2)</th>
                <th className="py-2 pr-3 font-medium">False Critical alarms (M1 / M2)</th>
                <th className="py-2 font-medium">Accuracy (M1 / M2)</th>
              </tr>
            </thead>
            <tbody>
              {STATION_TABLE.map((r) => (
                <tr key={r.station} className="border-b border-river/5">
                  <td className="py-2 pr-3">{r.station}</td>
                  <td className="py-2 pr-3 font-mono">{r.rows.toLocaleString()}</td>
                  <td className="py-2 pr-3 font-mono">{r.criticalRows}</td>
                  <td className="py-2 pr-3 font-mono">{r.recall.map(pct1).join(' / ')}</td>
                  <td className="py-2 pr-3 font-mono">{r.falseCritical.map((v) => v.toFixed(2)).join(' / ')}</td>
                  <td className="py-2 font-mono">{r.accuracy.map(pct1).join(' / ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-river/50 mt-3">{STATION_NOTE}</p>
      </div>

      <div className="rounded-xl bg-card border border-river/10 p-5">
        <p className="text-sm font-medium mb-3">The cost of the Critical setting</p>
        <ul className="text-xs text-river/70 space-y-1.5 list-disc pl-4">
          {CRITICAL_COST.map((c) => (
            <li key={c}>{c}</li>
          ))}
        </ul>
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
        <p className="text-xs text-river/50 mt-3">{LSTM_INFO}</p>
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