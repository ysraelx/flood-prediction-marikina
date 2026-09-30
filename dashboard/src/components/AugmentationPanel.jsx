import { TRAJECTORY_EXAMPLES } from '../data/modelPerformance'
import { RISK_STYLES } from '../data/stations'

export default function AugmentationPanel() {
  const example = TRAJECTORY_EXAMPLES[0]
  const m3Style = RISK_STYLES[example.m3Class]
  const m4Style = RISK_STYLES[example.m4Class]

  return (
    <div className="rounded-xl bg-card border border-river/10 p-5">
      <p className="text-sm font-medium mb-1">Augmentation effect</p>
      <p className="text-xs text-river/60 mb-4">
        {example.station} &middot; h{example.horizon} &middot; predicted {example.predictedLevel} m
      </p>

      <div className="flex gap-6">
        <div className="flex-1">
          <p className="text-xs text-river/60 mb-1.5">Non-augmented (M3)</p>
          <span className={`inline-block text-xs font-medium px-2.5 py-1 rounded ${m3Style.bg} ${m3Style.text}`}>
            {example.m3Class}
          </span>
        </div>
        <div className="flex-1">
          <p className="text-xs text-river/60 mb-1.5">Augmented (M4, proposed)</p>
          <span className={`inline-block text-xs font-medium px-2.5 py-1 rounded ${m4Style.bg} ${m4Style.text}`}>
            {example.m4Class}
          </span>
        </div>
      </div>

      <p className="text-xs text-river/50 mt-4">{example.note}</p>
    </div>
  )
}
