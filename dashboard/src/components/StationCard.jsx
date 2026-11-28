import { RISK_STYLES, getStation } from '../data/stations'

// prediction = one entry from GET /latest "predictions":
// { station, horizon, predicted_water_level_m, risk_class, probabilities,
//   hotspot_severity_score, is_stale? }
export default function StationCard({ prediction, onSelect, selected }) {
  if (!prediction) return null
  const { station, predicted_water_level_m, risk_class, probabilities, hotspot_severity_score } = prediction
  const info = getStation(station)
  const style = RISK_STYLES[risk_class] || RISK_STYLES.Normal
  const probs = probabilities || {}

  return (
    <button
      onClick={() => onSelect(station)}
      className={`text-left w-full rounded-xl bg-card border p-4 transition-shadow hover:shadow-sm ${
        selected ? 'border-river ring-1 ring-river' : 'border-river/10'
      }`}
    >
      <div className="flex items-start justify-between gap-2 mb-1">
        <p className="text-sm text-river/70">{info?.label ?? station}</p>
        {prediction.is_stale === true && (
          <span className="text-[10px] px-1.5 py-0.5 rounded bg-risk-alertBg text-risk-alert">
            Stale data
          </span>
        )}
      </div>

      <p className="font-mono text-2xl font-medium mb-3">
        {Number(predicted_water_level_m).toFixed(2)} <span className="text-sm text-river/50">m</span>
      </p>

      <div className="flex h-1.5 rounded-full overflow-hidden mb-2 bg-river/5">
        <div className="bg-risk-normal" style={{ width: `${(probs.Normal ?? 0) * 100}%` }} />
        <div className="bg-risk-alert" style={{ width: `${(probs.Alert ?? 0) * 100}%` }} />
        <div className="bg-risk-critical" style={{ width: `${(probs.Critical ?? 0) * 100}%` }} />
      </div>

      <div className="flex items-center justify-between mb-2">
        <span className={`inline-block text-xs font-medium px-2 py-0.5 rounded ${style.bg} ${style.text}`}>
          {risk_class}
        </span>
        <span className="text-xs font-mono text-river/60">
          H<sub>b</sub> {hotspot_severity_score != null ? Number(hotspot_severity_score).toFixed(2) : '-'}
        </span>
      </div>

      {info && (
        <p className="text-[11px] text-river/50">
          Alert {info.thresholds.alert.toFixed(2)} m | Critical {info.thresholds.critical.toFixed(2)} m
        </p>
      )}
      {info && !info.evaluated && (
        <p className="text-[11px] text-risk-alert mt-1">
          Not in the evaluation: frequent stuck-sensor readings ({info.stuckShare} of hours)
        </p>
      )}
    </button>
  )
}