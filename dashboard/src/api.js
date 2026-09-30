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

// Returns { last_updated, count, predictions: [...] } — shape matches
// src/api/main.py's GET /latest exactly.
export function fetchLatest() {
  return get('/latest')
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
