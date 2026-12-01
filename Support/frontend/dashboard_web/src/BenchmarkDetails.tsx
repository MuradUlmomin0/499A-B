import { useState } from 'react'
import { CartesianGrid, Line, LineChart, ReferenceDot, ResponsiveContainer, XAxis, YAxis } from 'recharts'
import snapshot from './nbaiot.json'
import detail from './nbaiot_details.json'
import { trafficName } from './labels'

type Score = keyof typeof snapshot.scorers
type Case = (typeof detail.cases)[keyof typeof detail.cases]
const counts = new Intl.NumberFormat('en-US')
const pct = (rate: number) => `${(100 * rate).toFixed(2)}%`
const wholePercent = (rate: number) => `${(100 * rate).toFixed(0)}%`
const axisLabels = [0, .25, .5, .75, 1]

export function BenchmarkDetails({ device, seed, score }: { device: number; seed: number; score: Score }) {
  const [curve, setCurve] = useState<'pr' | 'roc'>('pr')
  const current = (detail.cases as Record<string, Case>)[`${device}-${seed}`]
  const saved = current.scores[score]
  const [benign, ...attacks] = current.support
  const [fp, ...flagged] = saved.alerted
  const tp = flagged.reduce((total, count) => total + count, 0)
  const fn = attacks.reduce((total, count) => total + count, 0) - tp
  const tn = benign - fp
  const precision = tp + fp ? tp / (tp + fp) : null
  const recall = tp / (tp + fn)
  const f1 = (2 * tp) / (2 * tp + fn + fp)
  const isPR = curve === 'pr'
  const points = saved[curve].map(([x, y]) => ({ x, y }))
  const xLabel = isPR ? 'Attacks caught' : 'False-alarm rate'
  const yLabel = isPR ? 'Alerts that were right' : 'Attacks caught'
  const point = isPR ? precision === null ? null : { x: recall, y: precision } : { x: fp / benign, y: recall }

  return <div className="evaluation-details">
    <section className="panel">
      <div className="panel-head"><h2>How the detector performed at its original setting</h2></div>
      <dl className="binary-metrics" aria-label="Binary alert metrics">
        <div><dt title="Precision">Alerts that were right</dt><dd>{precision === null ? '—' : pct(precision)}</dd></div>
        <div><dt title="Recall">Attacks caught</dt><dd>{pct(recall)}</dd></div>
        <div><dt title="Balances correct alerts and attacks caught">F1 score</dt><dd>{pct(f1)}</dd></div>
      </dl>
      <div className="table-wrap binary-matrix">
        <table>
          <caption>Predictions compared with recorded labels</caption>
          <thead><tr><th scope="col">Actual</th><th scope="col">No alert</th><th scope="col">Alert</th></tr></thead>
          <tbody>
            <tr><th scope="row">Normal traffic</th><td>{counts.format(tn)}</td><td>{counts.format(fp)}</td></tr>
            <tr><th scope="row">Attack</th><td>{counts.format(fn)}</td><td>{counts.format(tp)}</td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <section className="panel threshold-curves">
      <div className="panel-head"><h2>What changes at other alert settings</h2>
        <div className="curve-controls" aria-label="Curve type">
          <button aria-pressed={isPR} onClick={() => setCurve('pr')}>PR</button>
          <button aria-pressed={!isPR} onClick={() => setCurve('roc')}>ROC</button>
        </div>
      </div>
      <div className="curve-body">
        <p><strong>{isPR ? 'Average precision' : 'ROC AUC'} {pct(isPR ? saved.averagePrecision : saved.rocAuc)}</strong></p>
        <p className="curve-axis">{yLabel}</p>
        <div className="curve-chart" role="img" aria-label={`${yLabel} versus ${xLabel} across thresholds on the held-out device`}>
          <ResponsiveContainer width="100%" height={190} minWidth={0}>
            <LineChart data={points} margin={{ left: 4, right: 18, top: 8, bottom: 2 }}>
              <CartesianGrid stroke="var(--border)" />
              <XAxis dataKey="x" type="number" domain={[0, 1]} ticks={axisLabels} tickFormatter={wholePercent} tick={{ fill: 'var(--muted)', fontSize: 11 }} />
              <YAxis type="number" domain={[0, 1]} ticks={axisLabels} width={43} tickFormatter={wholePercent} tick={{ fill: 'var(--muted)', fontSize: 11 }} />
              <Line dataKey="y" dot={false} stroke="var(--chart-line)" strokeWidth={2} isAnimationActive={false} />
              {point && <ReferenceDot x={point.x} y={point.y} r={4} fill="var(--chart-alert)" stroke="var(--surface)" />}
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="curve-axis curve-axis-x">{xLabel}</p>
        {point && <p className="curve-note"><span className="indicator" aria-hidden="true" />Original alert setting</p>}
      </div>
    </section>

    <section className="panel class-detail">
      <div className="panel-head"><h2>Attacks caught by type</h2></div>
      <div className="table-wrap"><table>
        <thead><tr><th scope="col">Attack type</th><th scope="col">Flagged</th><th scope="col">Rows</th><th scope="col">Recall</th></tr></thead>
        <tbody>{detail.classes.slice(1).map((name, index) =>
          <tr key={name}><th scope="row">{trafficName(name)}</th><td>{counts.format(flagged[index])}</td>
            <td>{counts.format(attacks[index])}</td><td>{attacks[index] ? pct(flagged[index] / attacks[index]) : '—'}</td></tr>
        )}</tbody>
      </table></div>
    </section>
  </div>
}
