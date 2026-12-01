import { useCallback, useEffect, useRef, useState } from 'react'
import { Pause, Play, RotateCcw, SkipForward } from 'lucide-react'
import { trafficName } from './labels'
import { errorMessage, request, type Bootstrap, type RecordPrediction } from './api'

const WAIT_MS = 850

export function Replay({ bootstrap, bootstrapError }: { bootstrap: Bootstrap | null; bootstrapError: string }) {
  const [model, setModel] = useState('')
  const [rows, setRows] = useState<RecordPrediction[]>([])
  const [selected, setSelected] = useState(0)
  const [running, setRunning] = useState(false)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const inFlight = useRef(false)
  const generation = useRef(0)
  const activeModel = model || bootstrap?.models[0]?.key || ''
  const total = bootstrap?.records ?? 0
  const complete = rows.length >= total

  const advance = useCallback(async () => {
    if (!activeModel || complete || inFlight.current) return
    inFlight.current = true
    setPending(true)
    setError('')
    const revision = generation.current
    try {
      const result = await request<RecordPrediction>('replay', { model: activeModel, index: rows.length })
      if (revision !== generation.current) return
      setRows(previous => [...previous, result])
      if (rows.length + 1 >= total) setRunning(false)
    } catch (error) {
      if (revision !== generation.current) return
      setError(errorMessage(error))
      setRunning(false)
    } finally {
      inFlight.current = false
      setPending(false)
    }
  }, [activeModel, complete, rows.length, total])

  useEffect(() => {
    if (!running || pending) return
    const timer = window.setTimeout(() => void advance(), WAIT_MS)
    return () => window.clearTimeout(timer)
  }, [running, pending, advance])

  function reset() {
    generation.current++
    setRunning(false)
    setRows([])
    setSelected(0)
    setError('')
  }

  const prediction = rows[selected]
  const flagged = rows.filter(row => row.category !== 'BenignTraffic').length
  const message = bootstrapError || error || (bootstrap && !activeModel ? 'No saved model is available.' : '')
  return <>
    <header className="page-header">
      <div><h1>Traffic samples</h1><p>Recorded examples without answer labels</p></div>
      {bootstrap && <div className="pill"><span className="indicator" />
        {complete && total ? 'Complete' : running ? 'Playing' : rows.length ? 'Paused' : 'Ready'} · {rows.length}/{total} records
      </div>}
    </header>
    <section className="toolbar" aria-label="Replay controls">
      <label className="field model-field">Saved model
        <select value={activeModel} onChange={event => { reset(); setModel(event.target.value) }} disabled={!activeModel}>
          {bootstrap?.models.map(choice => <option value={choice.key} key={choice.key}>{choice.label}</option>)}
        </select>
      </label>
      {!complete && <button className="primary" disabled={!activeModel || (pending && !running)} onClick={() => {
        if (running) {
          generation.current++
          setRunning(false)
          return
        }
        setRunning(true)
        void advance()
      }}>{running ? <Pause size={16} /> : <Play size={16} />}{running ? 'Pause replay' : 'Start replay'}</button>}
      {!running && !complete && <button disabled={!activeModel || pending} onClick={() => void advance()}>
        <SkipForward size={16} />Next record
      </button>}
      {rows.length > 0 && !running && <button className="quiet" onClick={reset}><RotateCcw size={15} />Reset</button>}
    </section>
    {message && <p className="error" role="alert">{message}</p>}
    <div className="main-grid">
      <section className="panel">
        <div className="panel-head"><h2>Predictions</h2><span className="tag">{flagged} alerts</span></div>
        {rows.length ? <div className="table-wrap"><table><thead>
          <tr><th>Record</th><th>Prediction</th><th>Time to predict</th></tr>
        </thead><tbody>{[...rows].reverse().map((row) =>
          <tr key={row.index} className={rows[selected]?.index === row.index ? 'selected-row' : ''}>
            <td><button onClick={() => setSelected(rows.indexOf(row))} className="record-button" aria-label={'Inspect record ' + (row.index + 1)}>#{row.index + 1}</button></td>
            <td>{trafficName(row.category)}{row.category !== 'BenignTraffic' && <span className="row-flag">Flagged</span>}</td>
            <td>{row.elapsed_ms.toFixed(2)} ms</td>
          </tr>
        )}</tbody></table></div> : <div className="empty"><Play size={24} /><h3>Ready to replay</h3></div>}
      </section>
      <section className="panel inspector">
        <div className="panel-head"><h2>Prediction details</h2></div>
        {prediction ? <div className="inspect-content">
          <h3>{trafficName(prediction.category)}</h3>
          <p>Record #{prediction.index + 1} · Top scores</p>
          {prediction.testing_only && <p className="error">This example is for software testing only.</p>}
          <div className="score-list">{prediction.top.map(score => <div key={score.category}>
            <div><span>{trafficName(score.category)}</span><span>{(score.score * 100).toFixed(1)}%</span></div>
            <meter min={0} max={1} value={score.score} aria-label={trafficName(score.category) + ' model score'} />
          </div>)}</div>
          <details><summary>Measurements the model used</summary><div className="table-wrap features">
            <table><thead><tr><th>Measurement</th><th>Value</th></tr></thead>
              <tbody>{prediction.inputs.map(row => <tr key={row.feature}><td>{row.feature}</td><td>{row.value}</td></tr>)}</tbody>
            </table>
          </div></details>
        </div> : <div className="empty"><h3>No record selected</h3></div>}
      </section>
    </div>
  </>
}
