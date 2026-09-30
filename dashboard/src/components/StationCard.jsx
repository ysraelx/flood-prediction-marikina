import { RISK_STYLES } from '../data/stations'

// prediction shape matches one entry from GET /latest's "predictions" array:
// { station, horizon, predicted_water_level_m, risk_class, probabilities, hotspot_severity_score }
export default function StationCard({ prediction, onSelect, selected }) {
  if (!prediction) return null
  const { station, predicted_water_level_m, risk_class, probabilities } = prediction
  const style = RISK_STYLES[risk_class] || RISK_STYLES.Normal

  return (
    <button
      onClick={() => onSelect(station)}
      className={`text-left w-full rounded-xl bg-card border p-4 transition-shadow hover:shadow-sm ${
        selected ? 'border-river ring-1 ring-river' : 'border-river/10'
      }`}
    >
      <p className="text-sm text-river/60 mb-1">{station}</p>
      <p className="font-mono text-2xl font-medium mb-3">
        {predicted_water_level_m.toFixed(2)} <span className="text-sm text-river/50">m</span>
      </p>

      <div className="flex h-1.5 rounded-full overflow-hidden mb-2 bg-river/5">
        <div
          className="bg-risk-normal"
          style={{ width: `${(probabilities.Normal ?? 0) * 100}%` }}
        />
        <div
          className="bg-risk-alert"
          style={{ width: `${(probabilities.Alert ?? 0) * 100}%` }}
        />
        <div
          className="bg-risk-critical"
          style={{ width: `${(probabilities.Critical ?? 0) * 100}%` }}
        />
      </div>

      <span className={`inline-block text-xs font-medium px-2 py-0.5 rounded ${style.bg} ${style.text}`}>
        {risk_class}
      </span>
    </button>
  )
}
