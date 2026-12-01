import { lazy, Suspense, useState } from 'react'
import { ArrowUpRight, CircleAlert, Gauge, Layers3 } from 'lucide-react'
import data from './nbaiot.json'
import { BenchmarkDetails } from './BenchmarkDetails'

type Score = keyof typeof data.scorers
const CalibrationReview = lazy(() => import('./CalibrationReview').then(module => ({ default: module.CalibrationReview })))
const scores = Object.keys(data.scorers) as Score[]
const whole = new Intl.NumberFormat('en-US')
const percent = (rate: number) => `${(rate * 100).toFixed(2)}%`
const target = data.target * 100
const rate = (alerts: number, benign: number) => alerts / benign

export function Benchmark() {
  const [device, setDevice] = useState(8)
  const [seed, setSeed] = useState(data.seeds[0])
  const [score, setScore] = useState<Score>('prior_adjusted')
  const cases = data.cases.filter(item => item.seed === seed)
  const selected = cases[device]
  const point = selected.scores[score]
  const observed = rate(point.falseAlerts, point.benignRows)
  const exceeds = observed > data.target
  const maxRate = Math.max(...cases.map(row => rate(row.scores[score].falseAlerts, row.scores[score].benignRows)))
  const axisMax = Math.max(5, Math.ceil(100 * maxRate / 5) * 5)

  return <div className="benchmark-view">
    <header className="page-header cockpit-header">
      <div><h2>N-BaIoT results</h2><p>See what happens when the detector meets a device it has never seen before.</p></div>
      <a className="subtle-link" href="https://doi.org/10.24432/C5RC8J" target="_blank" rel="noreferrer">View dataset <ArrowUpRight size={15} /></a>
    </header>

    <section className="benchmark-controls" aria-label="Benchmark filters">
      <label>Device tested<select value={device} onChange={event => setDevice(Number(event.target.value))}>
        {data.deviceNames.map((name, index) => <option key={name} value={index}>{name}</option>)}
      </select></label>
      <label>Detection method<select value={score} onChange={event => setScore(event.target.value as Score)}>
        {scores.map(id => <option key={id} value={id}>{data.scorers[id]}</option>)}
      </select></label>
      <label>Training run<select value={seed} onChange={event => setSeed(Number(event.target.value))}>
        {data.seeds.map(value => <option key={value} value={value}>{value}</option>)}
      </select></label>
    </section>

    <Suspense fallback={<p role="status">Loading calibration comparison…</p>}>
      <CalibrationReview device={device} seed={seed} score={score} />
    </Suspense>
    <details className="panel ops-technical">
      <summary>Technical details and original benchmark</summary>
    <section className="benchmark-summary panel" aria-label="Source calibration and held-out outcomes">
      <div className="benchmark-focus">
        <div className="benchmark-kicker"><Gauge size={16} aria-hidden="true" />False alarms on a different device</div>
        <div className="benchmark-rates">
          <div className="benchmark-stat">
            <span>Original false-alarm target</span><strong>{percent(data.target)}</strong>
            <small>{whole.format(point.sourceFalseAlerts)} false alarms out of {whole.format(point.sourceBenignRows)} normal records</small>
          </div>
          <div className={'benchmark-stat benchmark-observed' + (exceeds ? ' above-target' : '')} aria-live="polite">
            <span>False alarms on this device</span><strong>{percent(observed)}</strong>
            <small>{whole.format(point.falseAlerts)} false alarms out of {whole.format(point.benignRows)} normal records</small>
          </div>
        </div>
        <div className={'benchmark-status' + (exceeds ? ' above-target' : '')}>
          {exceeds ? <CircleAlert size={16} aria-hidden="true" /> : <span className="indicator" />}
          {exceeds ? 'Above the original target' : 'Within the original target'}
        </div>
      </div>
      <div className="benchmark-recall">
        <div><span>Attacks caught</span><strong>{percent(rate(point.attackAlerts, point.attackRows))}</strong>
          <small>{whole.format(point.attackAlerts)} flagged out of {whole.format(point.attackRows)} attack records</small></div>
        <div><span>Less common attacks caught</span><strong>{point.lowSupportRecall === null ? '—' : percent(point.lowSupportRecall)}</strong>
          <small>Up to three of the least common attack types in training.</small></div>
      </div>
    </section>

    <div className="benchmark-grid">
      <section className="panel benchmark-device-chart" aria-label="False alarms by held-out device">
        <div className="panel-head"><h2>False alarms by device</h2></div>
        <div className="benchmark-chart-head"><span>{data.scorers[score]} · Run {seed}</span><span><i />{target}% target</span></div>
        <div className="benchmark-bars">
          {cases.map(item => {
            const reading = item.scores[score]
            const value = rate(reading.falseAlerts, reading.benignRows)
            return <div className="benchmark-bar-row" key={item.device} aria-current={item.device === device || undefined}>
              <span>{data.deviceShortNames[item.device]}</span>
              <span className="benchmark-track" aria-hidden="true">
                <i className={value > data.target ? 'bar-overrun' : ''} style={{ width: `${value * 10000 / axisMax}%` }} />
                <b style={{ left: `${target * 100 / axisMax}%` }} />
              </span>
              <strong>{percent(value)}</strong>
            </div>
          })}
          <div className="benchmark-chart-axis" aria-hidden="true"><span>0%</span><span>{axisMax}%</span></div>
        </div>
      </section>
      <div className="benchmark-side">
        <section className="panel benchmark-score-panel" aria-label="Compare false alarms by method">
          <div className="panel-head"><h2>False alarms by method</h2></div>
          <div className="benchmark-score-list">
            {scores.map(id => {
              const candidate = selected.scores[id]
              const actual = rate(candidate.falseAlerts, candidate.benignRows)
              return <div className="benchmark-score-row" key={id} aria-current={score === id || undefined}>
                <span>{data.scorers[id]}</span><strong className={actual > data.target ? 'above-target' : ''}>{percent(actual)}</strong>
              </div>
            })}
          </div>
        </section>
        <section className="panel benchmark-overlap">
          <Layers3 aria-hidden="true" size={20} /><div><h2>Repeated measurements</h2>
            <p><strong>{percent(data.overlap.sharedAttackRows / data.overlap.attackRows)}</strong> of attack records are duplicate readings across devices.</p>
          </div>
        </section>
      </div>
    </div>
    <BenchmarkDetails device={device} seed={seed} score={score} />
    </details>
  </div>
}
