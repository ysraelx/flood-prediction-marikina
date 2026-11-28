// All calls go through this one module so the API base URL is configured
// in exactly one place (see .env.example -> VITE_API_URL).
const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

async function get(path) {
  const res = await fetch(`${BASE_URL}${path}`)
  if (!res.ok) {
    const body = await res.text().catch(() => '')
    throw new Error(`${path} failed: ${res.status} ${body}`)
  }
  return res.json()
}

export function fetchHealth() {
  return get('/health')
}

// Returns { last_updated, data_as_of, data_source, count, predictions: [...] } — shape matches
// src/api/main.py's GET /latest.
export function fetchLatest() {
  return get('/latest')
}

// Predictions as if the data ended at one past hour. asOf looks like "2025-10-01 12:00".
// Same shape as fetchLatest, with mode "replay" and a "skipped" list.
export async function fetchReplay(asOf) {
  const res = await fetch(`${BASE_URL}/replay?as_of=${encodeURIComponent(asOf)}`)
  if (!res.ok) {
    let detail = ''
    try {
      const body = await res.json()
      detail = body.detail || ''
    } catch {
      detail = await res.text().catch(() => '')
    }
    throw new Error(detail || `Replay failed (${res.status})`)
  }
  return res.json()
}

export function fetchPredict(station, horizon) {
  return fetch(`${BASE_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ station, horizon }),
  }).then((res) => {
    if (!res.ok) throw new Error(`predict failed: ${res.status}`)
    return res.json()
  })
}