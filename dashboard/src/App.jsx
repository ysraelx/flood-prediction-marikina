import { useEffect, useState } from 'react'
import { fetchLatest, fetchHealth, fetchReplay } from './api'
import { STATIONS } from './data/stations'
import StationCard from './components/StationCard'
import StationCardSkeleton from './components/StationCardSkeleton'
import StationTable from './components/StationTable'
import HorizonToggle from './components/HorizonToggle'
import HotspotMap from './components/HotspotMap'
import AugmentationPanel from './components/AugmentationPanel'
import PerformancePage from './pages/PerformancePage'

// The data is "old" when its last reading is more than this many hours behind now.
const OLD_DATA_HOURS = 6
// Hours up to this time were used to build the models (LSTM training and validation, RF training).
const TRAINING_ENDS = new Date('2025-08-31T23:59:00')
// The evaluation period in the paper starts on 2026-07-01.
const EVALUATION_STARTS = new Date('2026-07-01T00:00:00')

const MODEL_TEXT = 'Augmented hybrid LSTM-Random Forest (M2)'

const NOTICE_END =
  'is not a validated operational early warning system and must not be used for evacuation or emergency decisions. Live predictions were not scored against later observations.'

// The notice must match what the backend is really doing.
function prototypeNotice(source) {
  if (source === 'live') {
    return `Research prototype for near-real-time flood prediction. It reads the published PAGASA readings every 10 minutes and makes a new forecast when a new complete hour is available. The data are about one to two hours behind the clock. It ${NOTICE_END}`
  }
  if (source === 'stored') {
    return `Research prototype. It runs on stored PAGASA data, not the live feed. It ${NOTICE_END}`
  }
  return `Research prototype for near-real-time flood prediction. It ${NOTICE_END}`
}

const CRITICAL_NOTE =
  'Critical is set to favour recall. In the evaluation, about 17% of Critical alarms were real Critical rows.'

const NEAR_REAL_TIME_NOTE =
  'Near-real-time here means the dashboard reads the live PAGASA feed every 10 minutes, makes a new forecast when a new complete hour of data arrives, and uses stored data when the feed fails. It does not mean instantaneous prediction.'

function formatTime(value) {
  if (!value) return null
  const d = new Date(value)
  if (Number.isNaN(d.getTime())) return String(value)
  return d.toLocaleString()
}

// Hours between the last data point and now. Returns null if the time cannot be read.
function dataAgeHours(value) {
  if (!value) return null
  const d = new Date(value)
  if (Number.isNaN(d.getTime())) return null
  return (Date.now() - d.getTime()) / 3600000
}

function formatAge(hours) {
  if (hours < 48) return `${Math.round(hours)} hours`
  return `${Math.round(hours / 24)} days`
}

export default function App() {
  const [tab, setTab] = useState('live') // 'live' | 'performance'
  const [horizon, setHorizon] = useState(1)
  const [selectedStation, setSelectedStation] = useState(null)
  const [latest, setLatest] = useState(null)
  const [health, setHealth] = useState(null)
  const [error, setError] = useState(null)

  // Replay: show what the models predicted when the data ended at a chosen past hour.
  const [replayInput, setReplayInput] = useState('') // value of the date-time box
  const [replay, setReplay] = useState(null) // null, or { asOf, data }
  const [replayLoading, setReplayLoading] = useState(false)
  const [replayError, setReplayError] = useState(null)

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
    // The dashboard re-reads the API every 10 minutes.
    const interval = setInterval(load, 10 * 60 * 1000)
    return () => {
      cancelled = true
      clearInterval(interval)
    }
  }, [])

  async function startReplay() {
    if (!replayInput) return
    const asOf = replayInput.replace('T', ' ')
    setReplayLoading(true)
    setReplayError(null)
    try {
      const data = await fetchReplay(asOf)
      setReplay({ asOf, data })
    } catch (e) {
      setReplayError(e.message)
    } finally {
      setReplayLoading(false)
    }
  }

  function backToLatest() {
    setReplay(null)
    setReplayError(null)
  }

  // What the page shows: the replay if one is active, otherwise the latest sweep.
  const active = replay ? replay.data : latest
  const predictionsAtHorizon = (active?.predictions ?? []).filter((p) => p.horizon === horizon)
  const staleCount = predictionsAtHorizon.filter((p) => p.is_stale === true).length
  const modelsOk = health && health.models_loaded === health.expected_models
  const asOfValues = (active?.predictions ?? []).map((p) => p.as_of).filter(Boolean).sort()
  const rawDataAsOf = active?.data_as_of ?? asOfValues[asOfValues.length - 1]
  const dataAsOf = formatTime(rawDataAsOf)
  const lastSweep = formatTime(latest?.last_updated)
  const ageHours = dataAgeHours(rawDataAsOf)
  const dataIsOld = !replay && ageHours !== null && ageHours > OLD_DATA_HOURS
  const replayDate = replay ? new Date(replay.asOf.replace(' ', 'T')) : null
  const replayInTraining = replayDate ? replayDate <= TRAINING_ENDS : false
  const replayInEvaluation = replayDate ? replayDate >= EVALUATION_STARTS : false
  const replaySkipped = replay?.data?.skipped?.length ?? 0
  // The replay box only accepts hours that the data can cover.
  const replayMax = latest?.data_as_of ? String(latest.data_as_of).slice(0, 16) : undefined

  return (
    <div className="min-h-screen bg-page text-[#16232B]">
      <div className="max-w-5xl mx-auto px-4 sm:px-6 py-6 sm:py-8">
        <header className="flex flex-wrap items-start justify-between gap-3 mb-4">
          <div>
            <h1 className="text-lg font-medium">
              Marikina River near-real-time flood prediction and hotspot mapping
            </h1>
            <p className="text-xs text-river/60 mt-1">{MODEL_TEXT}</p>
            <p className="text-xs text-river/50 mt-1 font-mono">
              {active
                ? [
                    replay
                      ? dataAsOf
                        ? `Replay: data as of ${dataAsOf}`
                        : 'Replay'
                      : dataAsOf
                        ? `Data as of ${dataAsOf}`
                        : null,
                    !replay && lastSweep ? `Last sweep ${lastSweep}` : null,
                    active.data_source ? `Source: ${active.data_source} data` : null,
                  ]
                    .filter(Boolean)
                    .join(' | ')
                : error
                  ? 'Unable to reach API'
                  : 'Loading...'}
            </p>
          </div>
          {health && (
            <span
              className={`text-xs px-2.5 py-1 rounded font-mono ${
                modelsOk ? 'bg-risk-normalBg text-risk-normal' : 'bg-risk-alertBg text-risk-alert'
              }`}
            >
              {health.models_loaded}/{health.expected_models} models loaded
            </span>
          )}
        </header>

        <div className="rounded-lg bg-risk-alertBg text-risk-alert text-xs px-4 py-3 mb-4">
          <p>{prototypeNotice(latest?.data_source)}</p>
          <p className="mt-2">{CRITICAL_NOTE}</p>
        </div>

        <p className="text-[11px] text-river/50 mb-4">{NEAR_REAL_TIME_NOTE}</p>

        {tab === 'live' && latest?.source_note && (
          <div className="rounded-lg bg-risk-alertBg text-risk-alert text-xs px-4 py-3 mb-4">
            {latest.source_note}
          </div>
        )}

        {tab === 'live' && dataIsOld && (
          <div className="rounded-lg bg-risk-alertBg text-risk-alert text-xs px-4 py-3 mb-4">
            The newest reading is {formatAge(ageHours)} old (data as of {dataAsOf}). These
            predictions describe that time, not the present.
          </div>
        )}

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

        {error && tab === 'live' && (
          <div className="rounded-lg bg-risk-criticalBg text-risk-critical text-sm px-4 py-3 mb-6">
            Could not reach the API. Check that the FastAPI backend is running and that VITE_API_URL
            is set correctly. ({error})
          </div>
        )}

        {tab === 'live' && (
          <>
            <div className="rounded-lg bg-card border border-river/10 px-4 py-3 mb-4">
              <div className="flex flex-wrap items-center gap-2">
                <label htmlFor="replay-at" className="text-sm text-river/60">
                  Replay a past hour
                </label>
                <input
                  id="replay-at"
                  type="datetime-local"
                  step="3600"
                  min="2024-07-02T00:00"
                  max={replayMax}
                  value={replayInput}
                  onChange={(e) => setReplayInput(e.target.value)}
                  className="text-xs font-mono border border-river/20 rounded px-2 py-1 bg-white"
                />
                <button
                  onClick={startReplay}
                  disabled={!replayInput || replayLoading}
                  className="text-xs px-3 py-1.5 rounded bg-river text-white disabled:opacity-40"
                >
                  {replayLoading ? 'Calculating...' : 'Show'}
                </button>
                {replay && (
                  <button
                    onClick={backToLatest}
                    className="text-xs px-3 py-1.5 rounded border border-river/30 text-river"
                  >
                    Back to latest
                  </button>
                )}
              </div>
              {replayError && <p className="text-xs text-risk-critical mt-2">{replayError}</p>}
            </div>

            {replay && (
              <div className="rounded-lg bg-risk-alertBg text-risk-alert text-xs px-4 py-3 mb-4">
                Replay mode. These are the predictions the models would have made when the data
                ended at {dataAsOf}. They are past results, not current conditions.
                {replayInTraining &&
                  ' This hour is inside the period used to build the models (up to 31 Aug 2025), so it is a demonstration only.'}
                {replayInEvaluation &&
                  ' This hour is inside the evaluation period of the paper (from 1 July 2026).'}
                {replaySkipped > 0 &&
                  ` ${replaySkipped} station-horizon combination(s) were skipped because the data had a gap.`}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <p className="text-sm text-river/60">Forecast horizon</p>
              <HorizonToggle value={horizon} onChange={setHorizon} />
            </div>
            <p className="text-[11px] text-river/50 mb-4">
              The forecast starts from the newest complete hour, which is about one to two hours
              behind the clock, so the real warning time is roughly the horizon minus this delay. The
              1-hour forecast is close to an estimate of the present time.
            </p>

            {staleCount > 0 && (
              <div className="rounded-lg bg-risk-alertBg text-risk-alert text-xs px-4 py-3 mb-4">
                {staleCount} station(s) show stale data (48 or more identical hourly readings). A
                stuck sensor can look like a flood. Do not trust those readings.
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 mb-6">
              {predictionsAtHorizon.length > 0
                ? predictionsAtHorizon.map((p) => (
                    <StationCard
                      key={p.station}
                      prediction={p}
                      selected={selectedStation === p.station}
                      onSelect={setSelectedStation}
                    />
                  ))
                : STATIONS.map((s) => <StationCardSkeleton key={s.name} name={s.label} />)}
            </div>

            {predictionsAtHorizon.length > 0 ? (
              <div className="mb-6 rounded-xl overflow-hidden border border-river/10">
                <HotspotMap predictions={predictionsAtHorizon} selected={selectedStation} />
              </div>
            ) : (
              <div className="mb-6 rounded-xl bg-card border border-river/10 h-[320px] flex items-center justify-center text-sm text-river/40">
                The map appears once the API connects
              </div>
            )}

            {predictionsAtHorizon.length > 0 && (
              <div className="mb-6">
                <StationTable predictions={predictionsAtHorizon} />
              </div>
            )}

            <AugmentationPanel />
          </>
        )}

        {tab === 'performance' && <PerformancePage />}
      </div>
    </div>
  )
}