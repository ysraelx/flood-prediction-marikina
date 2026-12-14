import { MapContainer, TileLayer, CircleMarker, Tooltip } from 'react-leaflet'
import { STATIONS, RISK_COLORS } from '../data/stations'

// Marker COLOR = risk class (green Normal, yellow Alert, red Critical).
// Marker SIZE = Hotspot Severity Score H_b (0 to 2).
// predictions: array from GET /latest filtered to one horizon.

function Legend() {
  const items = ['Normal', 'Alert', 'Critical']
  return (
    <div className="absolute bottom-2 left-2 z-[400] bg-white/95 rounded-lg border border-river/10 px-3 py-2 flex flex-wrap gap-3 text-xs shadow-sm">
      {items.map((label) => (
        <div key={label} className="flex items-center gap-1.5">
          <span
            className="inline-block w-2.5 h-2.5 rounded-full"
            style={{ backgroundColor: RISK_COLORS[label] }}
          />
          <span className="text-river/70">{label}</span>
        </div>
      ))}
      <div className="flex items-center gap-1.5 border-l border-river/10 pl-3">
        <span className="text-river/50">Marker size = severity score</span>
      </div>
    </div>
  )
}

export default function HotspotMap({ predictions, selected }) {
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
          attribution="&copy; OpenStreetMap contributors"
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        {STATIONS.map((s) => {
          const pred = byStation[s.name]
          if (!pred) return null
          const severity = pred.hotspot_severity_score ?? 0
          const color = RISK_COLORS[pred.risk_class] || RISK_COLORS.Normal
          const rainMm = pred.recent_rainfall_mm
          const isSelected = selected === s.name
          return (
            <CircleMarker
              key={s.name}
              center={[s.lat, s.lng]}
              radius={8 + severity * 6}
              pathOptions={{
                color: isSelected ? '#0F3D5C' : color,
                fillColor: color,
                fillOpacity: 0.65,
                weight: isSelected ? 4 : 2,
                dashArray: pred.is_stale === true ? '4 4' : undefined,
              }}
            >
              <Tooltip>
                <div className="font-sans text-xs">
                  <strong>{s.label}</strong>
                  <br />
                  {Number(pred.predicted_water_level_m).toFixed(2)} m | {pred.risk_class}
                  <br />
                  Severity score {Number(severity).toFixed(2)}
                  {rainMm != null && (
                    <>
                      <br />
                      {Number(rainMm).toFixed(1)} mm rainfall (6 h)
                    </>
                  )}
                  {pred.is_stale === true && (
                    <>
                      <br />
                      Stale data
                    </>
                  )}
                </div>
              </Tooltip>
            </CircleMarker>
          )
        })}
      </MapContainer>
      <Legend />
      <p className="text-[11px] text-river/50 px-3 py-2 bg-card">
        Station-level hotspots. Marker positions are approximate for some stations. Critical is set
        to favour recall: in the evaluation, about 17% of Critical alarms were real Critical rows.
      </p>
    </div>
  )
}