import { HORIZONS } from '../data/stations'

export default function HorizonToggle({ value, onChange }) {
  return (
    <div className="inline-flex rounded-lg border border-river/20 bg-card p-1">
      {HORIZONS.map((h) => (
        <button
          key={h}
          onClick={() => onChange(h)}
          className={`px-3 py-1.5 text-sm font-medium rounded-md transition-colors ${
            value === h
              ? 'bg-river text-white'
              : 'text-river/70 hover:bg-river/5'
          }`}
        >
          {h}h
        </button>
      ))}
    </div>
  )
}
