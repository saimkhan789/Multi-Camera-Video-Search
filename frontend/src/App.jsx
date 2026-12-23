import { useEffect, useState } from 'react'

const mmss = (s) => {
  const t = Math.floor(s)
  return `${String(Math.floor(t / 60)).padStart(2, '0')}:${String(t % 60).padStart(2, '0')}`
}

function StatusBar({ status }) {
  if (!status) return <span className="status">Connecting to backend…</span>
  if (status.error) return <span className="status bad">Backend error: {status.error}</span>
  if (!status.models_ready) return <span className="status">Loading AI models…</span>
  if (status.indexing_done) return <span className="status ok">Indexing complete · {status.frames} frames · {status.people} people</span>
  return <span className="status">Indexing: {status.progress}% · {status.frames} frames · {status.people} people</span>
}

function CameraGrid({ cameras }) {
  const cols = Math.max(1, Math.ceil(Math.sqrt(cameras.length)))
  if (cameras.length === 0) return <p className="empty">No videos found. Put video files in the footage/ folder and restart the backend.</p>
  return (
    <div className="grid" style={{ gridTemplateColumns: `repeat(${cols}, 1fr)` }}>
      {cameras.map((c) => (
        <div className="tile" key={c.name}>
          <video src={c.url} autoPlay loop muted playsInline preload="auto" />
          <span className="label">{c.name}</span>
        </div>
      ))}
    </div>
  )
}

function Results({ data, error, loading }) {
  if (loading) return <p className="empty">Searching…</p>
  if (error) return <p className="empty bad">{error}</p>
  if (!data) return null
  if (data.results.length === 0) return <p className="empty">No matches found for “{data.query}”.</p>
  return (
    <div className="results">
      {data.results.map((r, i) => (
        <figure className="result" key={i}>
          <div className="frame">
            <img src={r.frame_url} alt="" />
            <div className="box" style={{ left: `${r.box.x * 100}%`, top: `${r.box.y * 100}%`, width: `${r.box.w * 100}%`, height: `${r.box.h * 100}%` }} />
          </div>
          <figcaption>
            <b>{r.camera}</b> · {mmss(r.timestamp)} · score {r.score.toFixed(3)}
            {(r.colors.upper || r.colors.lower) && <div className="also">top: {r.colors.upper || '?'} · bottom: {r.colors.lower || '?'}</div>}
            {r.also_on.length > 0 && (
              <div className="also">also on {r.also_on.length} other camera{r.also_on.length > 1 ? 's' : ''}: {r.also_on.join(', ')}</div>
            )}
          </figcaption>
        </figure>
      ))}
    </div>
  )
}

export default function App() {
  const [cameras, setCameras] = useState([])
  const [status, setStatus] = useState(null)
  const [query, setQuery] = useState('')
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    const load = () => fetch('/api/cameras').then((r) => r.json()).then((list) => {
      if (list.length) {
        setCameras(list)
        clearInterval(id)
      }
    }).catch(() => {})
    const id = setInterval(load, 2000)
    load()
    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    const poll = () => fetch('/api/status').then((r) => r.json()).then(setStatus).catch(() => setStatus(null))
    poll()
    const id = setInterval(poll, 2000)
    return () => clearInterval(id)
  }, [])

  const search = async (e) => {
    e.preventDefault()
    if (!query.trim()) return
    setLoading(true); setError(null)
    try {
      const res = await fetch(`/api/search?q=${encodeURIComponent(query)}`)
      if (!res.ok) throw new Error((await res.json()).detail || 'Search failed')
      setData(await res.json())
    } catch (err) {
      setData(null); setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <header>
        <h1>Video Intelligence</h1>
        <StatusBar status={status} />
      </header>
      <form className="search" onSubmit={search}>
        <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder='Search people, e.g. "man wearing a red cap"' />
        <button type="submit" disabled={loading}>Search</button>
      </form>
      <Results data={data} error={error} loading={loading} />
      <CameraGrid cameras={cameras} />
    </div>
  )
}
