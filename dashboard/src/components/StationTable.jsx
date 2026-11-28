import { RISK_STYLES, getStation } from '../data/stations'

// Table view of the same predictions shown on the map (one forecast horizon).
export default function StationTable({ predictions }) {
  return (
    <div className="rounded-xl bg-card border border-river/10 p-5">
      <p className="text-sm font-medium mb-3">All stations at this horizon</p>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="text-left text-river/60 border-b border-river/10">
              <th className="py-2 pr-3 font-medium">Station</th>
              <th className="py-2 pr-3 font-medium">Predicted level (m)</th>
              <th className="py-2 pr-3 font-medium">Risk class</th>
              <th className="py-2 pr-3 font-medium">P(Alert)</th>
              <th className="py-2 pr-3 font-medium">P(Critical)</th>
              <th className="py-2 pr-3 font-medium">H<sub>b</sub> (0 to 2)</th>
              <th className="py-2 font-medium">Note</th>
            </tr>
          </thead>
          <tbody>
            {predictions.map((p) => {
              const info = getStation(p.station)
              const style = RISK_STYLES[p.risk_class] || RISK_STYLES.Normal
              const probs = p.probabilities || {}
              return (
                <tr key={p.station} className="border-b border-river/5">
                  <td className="py-2 pr-3">{info?.label ?? p.station}</td>
                  <td className="py-2 pr-3 font-mono">{Number(p.predicted_water_level_m).toFixed(2)}</td>
                  <td className="py-2 pr-3">
                    <span className={`px-2 py-0.5 rounded ${style.bg} ${style.text}`}>{p.risk_class}</span>
                  </td>
                  <td className="py-2 pr-3 font-mono">{((probs.Alert ?? 0) * 100).toFixed(1)}%</td>
                  <td className="py-2 pr-3 font-mono">{((probs.Critical ?? 0) * 100).toFixed(1)}%</td>
                  <td className="py-2 pr-3 font-mono">
                    {p.hotspot_severity_score != null ? Number(p.hotspot_severity_score).toFixed(2) : '-'}
                  </td>
                  <td className="py-2 text-river/60">
                    {p.is_stale === true
                      ? 'Stale data'
                      : info && !info.evaluated
                      ? 'Not in evaluation'
                      : ''}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="text-[11px] text-river/50 mt-3">
        H<sub>b</sub> = P(Alert) + 2 x P(Critical). Hotspots are shown at station level.
      </p>
    </div>
  )
}