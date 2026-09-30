import { useEffect, useState } from 'react'
import { fetchLatest, fetchHealth } from './api'
import { STATIONS } from './data/stations'
import StationCard from './components/StationCard'
import StationCardSkeleton from './components/StationCardSkeleton'
import HorizonToggle from './components/HorizonToggle'
import HotspotMap from './components/HotspotMap'
import AugmentationPanel from './components/AugmentationPanel'
import PerformancePage from './pages/PerformancePage'

export default function App() {
  const [tab, setTab] = useState('live') // 'live' | 'performance'
  const [horizon, setHorizon] = useState(1)
  const [selectedStation, setSelectedStation] = useState(null)
  const [latest, setLatest] = useState(null)
  const [health, setHealth] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    let cancelled = false

    async function load() {
      try {
        const [latestData, healthData] = await Promise.all([fetchLatest(), fetchHealth()])
        if (!cancelled) {
          setLatest(latestData)
          setHealth(healthData)
          setError(null)
        }
      } catch (e) {
        if (!cancelled) setError(e.message)
      }
    }

    load()
    // Backend refreshes hourly; poll well under that so the dashboard stays
    // current without hammering the API.
    const interval = setInterval(load, 10 * 60 * 1000)
    return () => {
      cancelled = true
      clearInterval(interval)
    }
  }, [])

  const predictionsAtHorizon = (latest?.predictions ?? []).filter((p) => p.horizon === horizon)

  return (
    <div className="min-h-screen bg-page text-[#16232B]">
      <div className="max-w-5xl mx-auto px-6 py-8">
        <header className="flex items-start justify-between mb-6">
          <div>
            <h1 className="text-lg font-medium">Marikina flood prediction</h1>
            <p className="text-xs text-river/50 mt-1 font-mono">
              {latest ? `Last updated ${latest.last_updated}` : error ? 'Unable to reach API' : 'Loading…'}
            </p>
          </div>
          {health && (
            <span className="text-xs px-2.5 py-1 rounded bg-risk-normalBg text-risk-normal font-mono">
              {health.models_loaded}/{health.expected_models} models loaded
            </span>
          )}
        </header>

        <nav className="flex gap-1 mb-6 border-b border-river/10">
          {[
            ['live', 'Live predictions'],
            ['performance', 'Model performance'],
          ].map(([key, label]) => (
            <button
              key={key}
              onClick={() => setTab(key)}
              className={`px-3 py-2 text-sm -mb-px border-b-2 ${
                tab === key ? 'border-river text-river font-medium' : 'border-transparent text-river/50'
              }`}
            >
              {label}
            </button>
          ))}
        </nav>

        {error && (
          <div className="rounded-lg bg-risk-criticalBg text-risk-critical text-sm px-4 py-3 mb-6">
            Couldn't reach the API at the configured URL. Confirm the FastAPI backend is running
            and VITE_API_URL is set correctly. ({error})
          </div>
        )}

        {tab === 'live' && (
          <>
            <div className="flex items-center justify-between mb-4">
              <p className="text-sm text-river/60">Forecast horizon</p>
              <HorizonToggle value={horizon} onChange={setHorizon} />
            </div>

            <div className="grid grid-cols-3 gap-3 mb-6">
              {predictionsAtHorizon.length > 0
                ? predictionsAtHorizon.map((p) => (
                    <StationCard
                      key={p.station}
                      prediction={p}
                      selected={selectedStation === p.station}
                      onSelect={setSelectedStation}
                    />
                  ))
                : STATIONS.map((s) => <StationCardSkeleton key={s.name} name={s.name} />)}
            </div>

            {predictionsAtHorizon.length > 0 ? (
              <div className="mb-6">
                <HotspotMap predictions={predictionsAtHorizon} />
              </div>
            ) : (
              <div className="mb-6 rounded-xl bg-card border border-river/10 h-[320px] flex items-center justify-center text-sm text-river/40">
                Map will appear once the API connects
              </div>
            )}

            {predictionsAtHorizon.length > 0 && <AugmentationPanel />}
          </>
        )}

        {tab === 'performance' && <PerformancePage />}
      </div>
    </div>
  )
}
