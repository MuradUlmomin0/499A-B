import { useEffect, useState } from 'react'
import { CircleAlert, CircleCheck, Eye, Pause, Play, RotateCcw } from 'lucide-react'
import { errorMessage, request } from './api'
import { trafficName } from './labels'

type Run = { run_id: string; total: number; model: string }
type Decision = { index: number; class_name: string; alert: boolean }
type Scores = { labels: string[]; counts: { caught: number; missed: number; false_alarms: number; normal_accepted: number } }

export function AutomaticReplay() {
  const [run, setRun] = useState<Run | null>(null)
  const [rows, setRows] = useState<Decision[]>([])
  const [playing, setPlaying] = useState(false)
  const [busy, setBusy] = useState(false)
  const [scores, setScores] = useState<Scores | null>(null)
  const [error, setError] = useState('')
  const complete = run !== null && rows.length === run.total

  useEffect(() => {
    if (!playing || !run || complete) return
    let cancelled = false
    const timer = window.setTimeout(async () => {
      try {
        const result = await request<Decision>('automatic-replay/next', { run_id: run.run_id, index: rows.length })
        if (!cancelled) setRows(previous => [...previous, result])
      } catch (error) {
        if (!cancelled) {
          setPlaying(false)
          setError(errorMessage(error))
        }
      }
    }, 150)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [playing, run, complete, rows.length])

  async function start() {
    setBusy(true)
    setPlaying(false)
    setRun(null)
    setRows([])
    setScores(null)
    setError('')
    try {
      setRun(await request<Run>('automatic-replay/start', {}))
      setPlaying(true)
    } catch (error) {
      setError(errorMessage(error))
    } finally {
      setBusy(false)
    }
  }

  async function reveal() {
    if (!run) return
    setBusy(true)
    setError('')
    try {
      setScores(await request<Scores>('automatic-replay/reveal', { run_id: run.run_id }))
    } catch (error) {
      setError(errorMessage(error))
    } finally {
      setBusy(false)
    }
  }

  const alerts = rows.filter(row => row.alert).length
  const status = complete ? 'Complete' : playing ? 'Playing' : busy ? 'Working…' : run ? 'Paused' : 'Ready'
  return <div className="automatic-replay">
    <header className="page-header cockpit-header">
      <div><h2>Automatic replay</h2><p>See the model flag recorded traffic, then reveal the recorded answers.</p></div>
      <div className={'pill ' + (playing && !complete ? 'ok' : '')} role="status"><span className="indicator" />{status}</div>
    </header>
    <section className="toolbar" aria-label="Replay controls">
      {!run ? <button className="primary" disabled={busy} onClick={() => void start()}><Play size={16} />Start replay</button>
        : !complete && <button className="primary" onClick={() => {
          setError('')
          setPlaying(value => !value)
        }}>{playing ? <Pause size={16} /> : <Play size={16} />}{playing ? 'Pause' : 'Resume'}</button>}
      {complete && !scores && <button className="primary" disabled={busy}
        onClick={() => void reveal()}><Eye size={16} />Reveal results</button>}
      {run && (complete || !playing) && <button onClick={() => void start()}
        disabled={busy}><RotateCcw size={16} />Start over</button>}
    </section>
    {error && <p className="error" role="alert">{error}</p>}
    {run && <section className="panel replay-stream">
      <div className="panel-head"><h2>Model decisions</h2><span>{rows.length} of {run.total} checked</span></div>
      <progress aria-label="Traffic records checked" value={rows.length} max={run.total} />
      <div className="replay-ticks" aria-hidden="true">
        {Array.from({ length: run.total }, (_, i) => <span key={i}
          className={rows[i] ? rows[i].alert ? 'tick-alert' : 'tick-normal' : ''} />)}
      </div>
      <div className="replay-decisions">
        <span><CircleCheck size={17} />{rows.length - alerts} no alert</span>
        <span><CircleAlert size={17} />{alerts} alerts</span>
      </div>
    </section>}
    {scores && <section className="panel replay-results" aria-label="Revealed replay results">
      <div className="panel-head"><h2>Results</h2><span>48 records in this demo</span></div>
      <dl>
        <div><dt>Attacks caught</dt><dd>{scores.counts.caught}</dd></div>
        <div><dt>Attacks missed</dt><dd>{scores.counts.missed}</dd></div>
        <div><dt>False alarms</dt><dd>{scores.counts.false_alarms}</dd></div>
        <div><dt>Normal traffic accepted</dt><dd>{scores.counts.normal_accepted}</dd></div>
      </dl>
    </section>}
    <details className="panel ops-technical"><summary>Technical details</summary>
      <p>The saved FedAvg model reads 46 prepared measurements and predicts one of 34 traffic categories.</p>
    </details>
    {!!rows.length && <section className="panel">
      <div className="panel-head"><h2>Traffic records</h2></div>
      <div className="table-wrap replay-records"><table>
        <thead><tr><th scope="col">Record</th><th scope="col">Prediction</th><th scope="col">Decision</th>
          {scores && <th scope="col">Recorded label</th>}</tr></thead>
        <tbody>{[...rows].reverse().map(row => <tr key={row.index}>
          <td>#{row.index + 1}</td><td>{trafficName(row.class_name)}</td>
          <td className={row.alert ? 'replay-alert' : ''}>{row.alert ? 'Alert' : 'No alert'}</td>
          {scores && <td>{trafficName(scores.labels[row.index])}</td>}
        </tr>)}</tbody>
      </table></div>
    </section>}
  </div>
}
