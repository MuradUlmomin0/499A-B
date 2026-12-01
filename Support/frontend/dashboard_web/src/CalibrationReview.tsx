import { useState } from 'react'
import { Area, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import snapshot from './nbaiot.json'
import data from './nbaiot_calibration_review.json'

type Score = keyof typeof snapshot.scorers
type Summary = [number, number, number]
type Point = {
  calibrationRows: Summary
  sourceFpr: Summary
  deviceFpr: Summary
  sourceRecall: Summary
  deviceRecall: Summary
  sourceThreshold: number
  deviceThreshold: Summary
  histogram: { edges: number[]; normal: number[]; attack: number[]; sourceCutoff: number; deviceCutoff: number }
}
const cases = data.cases as unknown as Record<string, Record<Score, Record<number, Point>>>
const pct = (value: number) => `${(value * 100).toFixed(2)}%`
const axisPct = (value: number) => `${(value * 100).toFixed(0)}%`
const count = (value: number) => Math.round(value).toLocaleString('en-US')
const numeric = (value: number) => value.toFixed(3)

function RateCell({ value }: { value: Summary }) {
  return <td>{pct(value[0])}<small>{pct(value[1])}–{pct(value[2])}</small></td>
}

export function CalibrationReview({ device, seed, score }: { device: number; seed: number; score: Score }) {
  const [size, setSize] = useState(20)
  const [dailyRecords, setDailyRecords] = useState(1000)
  const deviceCases = cases[`${device}-${seed}`][score]
  const point = deviceCases[size]
  const originalBenchmark = snapshot.cases.find(item => item.device === device && item.seed === seed)!.scores[score]
  const histogram = point.histogram
  const [low, high] = [histogram.edges[0], histogram.edges.at(-1)!]
  const maxBar = Math.max(...histogram.normal, ...histogram.attack)
  const threshold = (value: number) => `${100 * (value - low) / (high - low)}%`
  const curve = data.fractions.map(fraction => {
    const [, lower, upper] = deviceCases[fraction].deviceFpr
    return { size: fraction + '%', mean: deviceCases[fraction].deviceFpr[0], range: [lower, upper] }
  })
  return <section className="panel calibration-review" aria-labelledby="calibration-heading">
    <div className="panel-head"><h2 id="calibration-heading">Calibrating for each device</h2></div>
    <div className="calibration-body">
      <p className="calibration-banner">Offline follow-up on recorded data with unverified capture order.</p>
      <div className="calibration-selection">
        <p>{snapshot.deviceNames[device]} · {snapshot.scorers[score]} · Training run {seed}</p>
        <label>Normal records for calibration
          <select value={size} onChange={event => setSize(Number(event.target.value))}>
            {data.fractions.map(fraction => <option key={fraction} value={fraction}>{fraction}%</option>)}
          </select>
        </label>
      </div>
      <dl className="calibration-comparison">
        <div><dt>False alarms with original setting</dt><dd>{pct(point.sourceFpr[0])}</dd></div>
        <div>
          <dt>False alarms with device setting</dt>
          <dd>
            {pct(point.deviceFpr[0])}
            <small>{pct(point.deviceFpr[1])}–{pct(point.deviceFpr[2])} across 20 splits</small>
          </dd>
        </div>
        <div><dt>Attacks caught, original → device</dt><dd>{pct(point.sourceRecall[0])} → {pct(point.deviceRecall[0])}</dd></div>
      </dl>
      <details className="calibration-method ops-budget">
        <summary>What would this mean in a day?</summary>
        <label>Expected normal records checked per day
          <input type="number" min="1" max="1000000000" value={dailyRecords || ''}
            onChange={event => setDailyRecords(Math.max(0, Math.min(1000000000, Math.floor(Number(event.target.value)))))} />
        </label>
        <p>At this volume, the measured rates project approximately <strong>{count(dailyRecords * point.sourceFpr[0])}</strong> false alerts per day with the original cutoff and <strong>{count(dailyRecords * point.deviceFpr[0])}</strong> with the device cutoff.</p>
        <p>This estimate multiplies the selected rates by your normal record count. When real attacks are rare, false alerts can outnumber real ones even at a low false-alarm rate.</p>
      </details>
      <details className="calibration-method ops-technical">
        <summary>See score charts and results by device</summary>
      <div className="calibration-figures">
        <figure>
          <figcaption>Score distribution · Split 0 · Share of each class</figcaption>
          <div className="calibration-histogram" role="img" aria-label={`Distribution of normal and attack scores. Original setting ${numeric(histogram.sourceCutoff)} and device setting ${numeric(histogram.deviceCutoff)}.`}>
            <div className="calibration-bins" aria-hidden="true">
              {histogram.normal.map((value, index) => <div key={index}>
                <span style={{ height: `${100 * value / maxBar}%` }} />
                <b style={{ height: `${100 * histogram.attack[index] / maxBar}%` }} />
              </div>)}
            </div>
            <i className="calibration-old-line" style={{ left: threshold(histogram.sourceCutoff) }} aria-hidden="true" />
            <i className="calibration-new-line" style={{ left: threshold(histogram.deviceCutoff) }} aria-hidden="true" />
          </div>
          <div className="calibration-axis"><span>{numeric(low)}</span><span>Alert score</span><span>{numeric(high)}</span></div>
          <div className="calibration-legend"><span>Normal records</span><span>Attack records</span>
            <span>Original setting {numeric(histogram.sourceCutoff)}</span><span>Device setting {numeric(histogram.deviceCutoff)}</span>
          </div>
        </figure>
        <figure>
          <figcaption>False alarms by calibration size</figcaption>
          <div role="img" aria-label="Mean device-calibrated false alarms with the lowest and highest values over 20 splits">
            <ResponsiveContainer width="100%" height={166} minWidth={0}>
              <ComposedChart data={curve} margin={{ top: 10, right: 9, bottom: 2, left: 4 }}>
                <XAxis dataKey="size" stroke="var(--muted)" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, (max: number) => Math.max(.025, max)]} stroke="var(--muted)" tickFormatter={axisPct} width={45} tick={{ fontSize: 11 }} />
                <Tooltip formatter={value => Array.isArray(value) ? value.map(Number).map(pct).join(' – ') : pct(Number(value))} />
                <ReferenceLine y={.01} stroke="var(--chart-alert)" strokeDasharray="4 4" />
                <Area dataKey="range" name="Lowest to highest" stroke="none" fill="var(--chart-line)" fillOpacity={.16} isAnimationActive={false} />
                <Line dataKey="mean" name="Average" stroke="var(--chart-line)" strokeWidth={2} isAnimationActive={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <div className="calibration-axis"><span>Shaded band shows the 20-split range.</span><span>Dashed line: 1% target</span></div>
        </figure>
      </div>
      <div className="table-wrap calibration-table"><table>
        <caption>Results by held-out device · Average and range over 20 splits</caption>
        <thead><tr><th>Device</th><th>Calibration records</th><th>Original setting</th><th>Device setting</th>
          <th>False alarms before</th><th>False alarms after</th><th>Attacks caught before</th><th>Attacks caught after</th></tr></thead>
        <tbody>{snapshot.deviceNames.map((name, index) => {
          const row = cases[`${index}-${seed}`][score][size]
          return <tr key={name} aria-current={index === device || undefined}>
            <th scope="row">{name}</th><td>{count(row.calibrationRows[0])}</td>
            <td>{numeric(row.sourceThreshold)}</td><td>{numeric(row.deviceThreshold[0])}</td>
            <RateCell value={row.sourceFpr} /><RateCell value={row.deviceFpr} />
            <RateCell value={row.sourceRecall} /><RateCell value={row.deviceRecall} />
          </tr>
        })}</tbody>
      </table></div>
      </details>
      <details className="calibration-method">
        <summary>How the comparison was run</summary>
        <p>The original benchmark used all the device's normal records and measured {pct(originalBenchmark.falseAlerts / originalBenchmark.benignRows)} false alarms. The matched comparison averages false-alarm rates on the records left after setting aside calibration data.</p>
        <p>Twenty splits reserve 5%, 10%, 20%, or 50% of each held-out device’s normal records for calibration. Identical inputs stay together. The device setting uses the score cutoff that keeps calibration alerts at or below 1%. Both settings score the same remaining normal records and every attack record.</p>
        <p>The original cutoff and trained model stay fixed. Split ranges describe this archive. Capture order and near-duplicate independence are unverified. The saved predictions cover held-out devices. Training-device comparisons need separate test records.</p>
      </details>
    </div>
  </section>
}
