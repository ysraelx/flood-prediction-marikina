import { MapContainer, TileLayer, CircleMarker, Tooltip } from 'react-leaflet'
import { STATIONS } from '../data/stations'

// Severity score (Alert prob + 2 * Critical prob, range 0-2) drives marker
// color and radius. predictions: array from GET /latest filtered to one horizon.
function colorForSeverity(score) {
  if (score >= 1.0) return '#B3402E' // Critical
  if (score >= 0.2) return '#C7871D' // Alert
  return '#3F7D4F' // Normal
}

function Legend() {
  const items = [
    { label: 'Normal', color: '#3F7D4F' },
    { label: 'Alert', color: '#C7871D' },
    { label: 'Critical', color: '#B3402E' },
  ]
  return (
    <div className="absolute bottom-2 left-2 z-[400] bg-white/95 rounded-lg border border-river/10 px-3 py-2 flex gap-3 text-xs shadow-sm">
      {items.map((it) => (
        <div key={it.label} className="flex items-center gap-1.5">
          <span
            className="inline-block w-2.5 h-2.5 rounded-full"
            style={{ backgroundColor: it.color }}
          />
          <span className="text-river/70">{it.label}</span>
        </div>
      ))}
      <div className="flex items-center gap-1.5 border-l border-river/10 pl-3">
        <span className="text-river/40">Marker size = severity</span>
      </div>
    </div>
  )
}

export default function HotspotMap({ predictions }) {
  const byStation = Object.fromEntries(predictions.map((p) => [p.station, p]))

  return (
    <div className="relative">
      <MapContainer
        center={[14.68, 121.11]}
        zoom={11}
        scrollWheelZoom={false}
        style={{ height: '380px', width: '100%' }}
      >
        <TileLayer
          attribution='&copy; OpenStreetMap contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        {STATIONS.map((s) => {
          const pred = byStation[s.name]
          if (!pred) return null
          const severity = pred.hotspot_severity_score ?? 0
          const color = colorForSeverity(severity)
          const rainMm = pred.recent_rainfall_mm
          return (
            <CircleMarker
              key={s.name}
              center={[s.lat, s.lng]}
              radius={8 + severity * 6}
              pathOptions={{ color, fillColor: color, fillOpacity: 0.65, weight: 2 }}
            >
              <Tooltip>
                <div className="font-sans text-xs">
                  <strong>{s.name}</strong>
                  <br />
                  {pred.predicted_water_level_m.toFixed(2)} m &middot; {pred.risk_class}
                  {rainMm != null && (
                    <>
                      <br />
                      {rainMm.toFixed(1)} mm rainfall (6h)
                    </>
                  )}
                </div>
              </Tooltip>
            </CircleMarker>
          )
        })}
      </MapContainer>
      <Legend />
    </div>
  )
}
