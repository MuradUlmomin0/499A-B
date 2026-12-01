import { useCallback, useEffect, useRef, useState } from 'react'
import { CircleAlert, Clock3, Eye, Layers3, Pause, Play, RotateCcw, SkipForward } from 'lucide-react'
import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { errorMessage, request } from './api'

type Scene = 'starts' | 'peak'
type Info = {
  total: number
  thresholds: { packets: number; bytes: number }
}
type Window = { index: number; packets: number; bytes: number; alert: boolean; triggers: string[]; end_second: number }
type Start = { second: number; offset: number; within_second_us: number; category: string }

const playbackInterval = 170
const number = new Intl.NumberFormat('en-US')
const time = (second: number) => new Date(second * 1000).toISOString().slice(11, 19)

export function PacketReplay() {
  const [measure, setMeasure] = useState<'bytes' | 'packets'>('bytes')
  const [scene, setScene] = useState<Scene>('starts')
  const [info, setInfo] = useState<Info | null>(null)
  const [windows, setWindows] = useState<Window[]>([])
  const [labels, setLabels] = useState<Start[] | null>(null)
  const [running, setRunning] = useState(false)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const generation = useRef(0)
  const inFlight = useRef(false)
  const complete = info !== null && windows.length === info.total

  useEffect(() => {
    let current = true
    request<Info>('packet-info?' + new URLSearchParams({ scene }))
      .then(data => { if (current) setInfo(data) })
      .catch(error => { if (current) setError(errorMessage(error)) })
    return () => { current = false }
  }, [scene])

  const advance = useCallback(async () => {
    if (!info || complete || inFlight.current) return
    const revision = generation.current
    inFlight.current = true
    setPending(true)
    setError('')
    try {
      const window = await request<Window>('packet-window', { scene, index: windows.length })
      if (generation.current !== revision) return
      setWindows(previous => [...previous, window])
      if (window.index + 1 === info.total) setRunning(false)
    } catch (error) {
      if (generation.current !== revision) return
      setRunning(false)
      setError(errorMessage(error))
    } finally {
      inFlight.current = false
      setPending(false)
    }
  }, [complete, info, scene, windows.length])

  useEffect(() => {
    if (!running || pending) return
    const timer = setTimeout(() => void advance(), playbackInterval)
    return () => clearTimeout(timer)
  }, [advance, pending, running])

  function reset() {
    generation.current++
    setRunning(false)
    setWindows([])
    setLabels(null)
    setError('')
  }

  async function reveal() {
    const revision = generation.current
    setPending(true)
    setError('')
    try {
      const result = await request<{ starts: Start[] }>('packet-labels?' + new URLSearchParams({ scene }))
      if (revision === generation.current) setLabels(result.starts)
    } catch (error) {
      if (revision === generation.current) setError(errorMessage(error))
    } finally {
      setPending(false)
    }
  }

  const alerts = windows.filter(window => window.alert)
  const latest = windows.at(-1)
  const observed = alerts[0] ?? latest
  const marked = labels?.filter(start => windows[start.offset]?.alert).length ?? 0
  const status = complete ? 'Complete' : running ? 'Playing' : windows.length ? 'Paused' : 'Ready'
  const truthOffsets = new Set(labels?.map(label => label.offset))
  return <>
    <header className="page-header">
      <div><h1>Packet replay</h1><p>IoT-23 recording</p></div>
      {info && <span className="pill">{status} · {windows.length}/{info.total} seconds checked</span>}
    </header>
    <section className="toolbar" aria-label="Packet controls">
      <label className="field">Recording
        <select value={scene} onChange={event => {
          reset()
          setInfo(null)
          setScene(event.target.value as Scene)
        }}>
          <option value="starts">Recorded attack starts</option>
          <option value="peak">Busiest part of the recording</option>
        </select>
      </label>
      {!complete && <button className="primary" disabled={!info || (pending && !running)} onClick={() => {
        if (running) { generation.current++; setRunning(false); return }
        setRunning(true)
        void advance()
      }}>{running ? <Pause size={16} /> : <Play size={16} />}{running ? 'Pause replay' : 'Start packet replay'}</button>}
      {!running && !complete && <button disabled={!info || pending} onClick={() => void advance()}>
        <SkipForward size={16} />Next second
      </button>}
      {complete && !labels && <button className="primary" disabled={pending} onClick={() => void reveal()}>
        <Eye size={16} />Show recorded attack starts
      </button>}
      {windows.length > 0 && !running && <button className="quiet" onClick={reset}><RotateCcw size={15} />Reset</button>}
    </section>
    {error && <p role="alert" className="error">{error}</p>}
    <div className="stat-strip">
      <div><Layers3 size={18} /><span>Seconds checked</span><strong>{windows.length}</strong></div>
      <div><CircleAlert size={18} /><span>Traffic alerts</span><strong>{alerts.length}</strong></div>
      <div><Clock3 size={18} /><span>First alert</span><strong>{alerts[0] ? '+' + (alerts[0].index + 1) + 's' : '—'}</strong></div>
    </div>
    <div className="main-grid">
      <section className="panel">
        <div className="panel-head"><h2>Traffic by second</h2><span className="tag">One bar per second</span></div>
        {windows.length && info ? <>
          <div className="chart" role="img" aria-label={(measure === 'bytes' ? 'Traffic size (bytes)' : 'Packet count') + ' by recorded second. Amber bars indicate alerts.'}>
            <label className="field chart-label">Measure
              <select value={measure} onChange={event => setMeasure(event.target.value as 'bytes' | 'packets')}>
                <option value="bytes">Traffic size (bytes)</option>
                <option value="packets">Packets checked</option>
              </select>
            </label>
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={windows} margin={{ top: 20, right: 12, bottom: 0, left: 0 }}>
                <XAxis dataKey="index" axisLine={false} tickLine={false} stroke="var(--muted)" tick={{ fontSize: 11 }} />
                <YAxis width={56} domain={[0, (max: number) => Math.max(max, info.thresholds[measure] + 1)]} axisLine={false} tickLine={false} stroke="var(--muted)" tick={{ fontSize: 11 }} />
                <Tooltip labelFormatter={value => 'Second +' + value + 's'} />
                <ReferenceLine y={info.thresholds[measure]} stroke="var(--chart-alert)" strokeDasharray="4 5" />
                <Bar dataKey={measure} name={measure === 'bytes' ? 'Frame bytes' : 'Packets'} isAnimationActive={false}>
                  {windows.map(window => <Cell key={window.index}
                    fill={window.alert ? 'var(--chart-alert)' : truthOffsets.has(window.index) ? 'var(--chart-guide)' : 'var(--chart-normal)'} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="inspect-content">
            <details><summary>Show measurements by second</summary>
              <div className="table-wrap features"><table><thead>
                <tr><th>Time in recording</th><th>Packets</th><th>Bytes</th><th>Decision</th></tr>
              </thead><tbody>{windows.map(window => <tr key={window.index}>
                <td>+{window.index}s</td><td>{window.packets}</td><td>{number.format(window.bytes)}</td>
                <td>{window.alert ? 'Traffic alert' : 'No alert'}</td>
              </tr>)}</tbody></table></div>
            </details>
          </div>
        </> : <div className="empty"><Play size={24} /><h3>Ready to replay</h3></div>}
      </section>
      <section className="panel inspector">
        <div className="panel-head"><h2>Traffic limits and alerts</h2></div>
        <div className="inspect-content">
          {info && <>
            <h3>{alerts.length ? 'First alert' : latest ? 'Latest second' : 'Alert limits'}</h3>
            <dl className="evidence">
              <div><dt>Packet limit</dt><dd>{number.format(info.thresholds.packets)} packets</dd></div>
              <div><dt>Traffic size limit</dt><dd>{number.format(info.thresholds.bytes)} bytes</dd></div>
              {observed && <>
                <div><dt>Recorded time</dt><dd>{time(observed.end_second)} UTC</dd></div>
                <div><dt>What arrived</dt><dd>{observed.packets} packets · {number.format(observed.bytes)} bytes</dd></div>
                <div><dt>Decision</dt><dd>{observed.alert ? 'Traffic alert' : 'No alert'}</dd></div>
                {observed.alert && <div><dt>Exceeded</dt><dd>{observed.triggers.map(key => key === 'bytes' ? 'Traffic size limit' : 'Packet limit').join(', ')}</dd></div>}
              </>}
            </dl>
          </>}
        </div>
      </section>
    </div>
    {labels && <section className="panel feed">
      <div className="panel-head"><h2>Recorded attack starts</h2>
        <span className="tag">{marked} of {labels.length} alerted that second</span></div>
      {labels.length ? <div className="table-wrap"><table><thead>
        <tr><th>Time in recording</th><th>Recorded label</th><th>Alert at the start?</th><th>Time to alert</th></tr>
      </thead><tbody>{labels.map((label, i) => <tr key={i}>
        <td>+{(label.offset + label.within_second_us / 1e6).toFixed(3)}s</td><td>{label.category}</td>
        <td>{windows[label.offset]?.alert ? 'Yes, same second' : 'No alert that second'}</td>
        <td>{windows[label.offset]?.alert ? (1 - label.within_second_us / 1e6).toFixed(3) + ' s' : '—'}</td>
      </tr>)}</tbody></table></div> : <p className="table-note">No recorded attack starts in this clip.</p>}
      <p className="table-note">The recording labels when attacks started.</p>
    </section>}
  </>
}
