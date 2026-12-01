import { useEffect, useState } from 'react'
import { Download, Eye, SlidersHorizontal, Split } from 'lucide-react'
import { errorMessage, request, type RecordPrediction } from './api'
import { trafficName } from './labels'
import { saveEvidenceReport, type EvidenceReport } from './report'

type Decision = Omit<RecordPrediction, 'inputs'> & { model_name: string; artifact_sha256: string }
type InputGroups = { key: string; label: string }[]
type Probe = NonNullable<EvidenceReport['probe']>
const percent = (value: number) => (100 * value).toFixed(2) + '%'
const delta = (before: number, after: number) =>
  new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: 'exceptZero' })
    .format(100 * (after - before)) + ' pp'
type Comparison = {
  index: number
  inputs: RecordPrediction['inputs']
  fedavg: Decision
  fedmade: Decision
}
type Answer = { row_index: number; true_class_name: string }

function DecisionCard({ model, output, answer }: {
  model: string; output: Decision; answer: Answer | null;
}) {
  const flagged = output.category !== 'BenignTraffic'
  return <section className="panel comparison-decision">
    <div className="panel-head"><h2>{model}</h2><span className={'pill ' + (flagged ? 'warning' : 'ok')}>
      {flagged ? 'Attack alert' : 'No attack alert'}
    </span></div>
    <div className="inspect-content">
      <h3>{trafficName(output.category)}</h3>
      {answer && <p className={'outcome ' + (output.category === answer.true_class_name ? 'pass' : 'miss')}>
        {output.category === answer.true_class_name ? 'Matches the recorded label' : 'Different from the recorded label'}
      </p>}
      <p className="decision-time">Time to predict · {output.elapsed_ms.toFixed(2)} ms</p>
      {output.testing_only && <p className="error">This example is for software testing only.</p>}
      <dl className="score-list">
        {output.top.map(item => <div key={item.category}><dt>{trafficName(item.category)}</dt><dd>{(item.score * 100).toFixed(1)}%</dd></div>)}
      </dl>
    </div>
  </section>
}

function SensitivityResult({ result }: { result: Probe }) {
  return <div className="sensitivity-result" aria-live="polite">
    <p>Score for <strong>{trafficName(result.target)}</strong></p>
    <div className="table-wrap"><table>
      <thead><tr><th>Model</th><th>Score before</th><th>Score after</th><th>Change</th><th>Prediction after the change</th></tr></thead>
      <tbody>{result.models.map(model => <tr key={model.name}>
        <td>{model.name}</td><td>{percent(model.score_before)}</td><td>{percent(model.score_after)}</td>
        <td>{delta(model.score_before, model.score_after)}</td><td>{trafficName(model.adjusted_class)}</td>
      </tr>)}</tbody>
    </table></div>
    <details><summary>Changed measurements</summary>
      <div className="table-wrap"><table><thead><tr><th>Measurement</th><th>Before</th><th>After</th></tr></thead>
        <tbody>{result.features.map(feature => <tr key={feature.name}>
          <td>{feature.name}</td><td>{feature.original}</td><td>{feature.adjusted}</td>
        </tr>)}</tbody>
      </table></div>
    </details>
  </div>
}

export function Compare({ initialExample = 0 }: { initialExample?: number }) {
  const [groups, setGroups] = useState<InputGroups>([])
  const [group, setGroup] = useState('')
  const [target, setTarget] = useState('')
  const [probe, setProbe] = useState<Probe | null>(null)
  const [total, setTotal] = useState<number | null>(null)
  const [index, setIndex] = useState(initialExample)
  const [result, setResult] = useState<Comparison | null>(null)
  const [answer, setAnswer] = useState<Answer | null>(null)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    request<{ records: number; groups: InputGroups }>('faculty')
      .then(data => {
        setTotal(data.records)
        setIndex(data.records > initialExample ? initialExample : 0)
        setGroups(data.groups)
        setGroup(data.groups[0]?.key ?? '')
      })
      .catch(error => setError(errorMessage(error)))
  }, [initialExample])

  async function run() {
    setPending(true)
    setResult(null)
    setAnswer(null)
    setProbe(null)
    setError('')
    try {
      const prediction = await request<Comparison>('faculty/compare', { index })
      setResult(prediction)
      setTarget(prediction.fedmade.category)
    } catch (error) {
      setError(errorMessage(error))
    } finally {
      setPending(false)
    }
  }

  async function reveal() {
    setPending(true)
    setError('')
    try {
      setAnswer(await request<Answer>('faculty/answer', { index }))
    } catch (error) {
      setError(errorMessage(error))
    } finally {
      setPending(false)
    }
  }

  async function checkSensitivity() {
    setPending(true)
    setProbe(null)
    setError('')
    try {
      setProbe(await request<Probe>('faculty/sensitivity', { index, group, target }))
    } catch (error) {
      setError(errorMessage(error))
    } finally {
      setPending(false)
    }
  }

  function download() {
    if (!result) return
    const reportModel = (name: string, decision: Decision) => ({
      name,
      category: decision.category,
      score: decision.score,
      modelName: decision.model_name,
      sha256: decision.artifact_sha256,
    })
    saveEvidenceReport({
      example: index + 1,
      actualLabel: answer?.true_class_name ?? null,
      models: [reportModel('FedAvg', result.fedavg), reportModel('Adapted FedMADE', result.fedmade)],
      probe,
    })
  }

  return <>
    <header className="page-header"><div>
      <h2>Compare models</h2><p>Give two saved models the same recorded traffic and compare their answers.</p>
    </div></header>
    <section className="toolbar" aria-label="Comparison controls">
      <label className="field">Traffic example
        <select value={index} disabled={pending || !total} onChange={event => {
          setIndex(Number(event.target.value))
          setResult(null)
          setAnswer(null)
          setProbe(null)
          setError('')
        }}>
          {Array.from({ length: total ?? 0 }, (_, i) => <option key={i} value={i}>Example {i + 1}</option>)}
        </select>
      </label>
      <button className="primary" onClick={() => void run()} disabled={pending || !total}><Split size={16} />Run both models</button>
      {result && !answer && <button onClick={() => void reveal()} disabled={pending}><Eye size={16} />Show recorded label</button>}
      {result && <button onClick={download} disabled={pending}><Download size={16} />Download report</button>}
    </section>
    {error && <p role="alert" className="error">{error}</p>}
    {pending && <p className="muted" role="status">Working…</p>}
    {answer && <div className="truth-strip" role="status"><span>Recorded label</span><strong>{trafficName(answer.true_class_name)}</strong></div>}
    {result ? <>
      <div className="comparison-grid">
        <DecisionCard model="FedAvg" output={result.fedavg} answer={answer} />
        <DecisionCard model="Adapted FedMADE" output={result.fedmade} answer={answer} />
      </div>
      <section className="panel feed" aria-labelledby="sensitivity-heading">
        <div className="panel-head"><h2 id="sensitivity-heading">What changes the prediction?</h2></div>
        <div className="inspect-content">
          <div className="toolbar probe-controls">
            <label className="field">Measurements
              <select value={group} disabled={pending} onChange={event => { setGroup(event.target.value); setProbe(null) }}>
                {groups.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}
              </select>
            </label>
            <label className="field">Traffic type to track
              <select value={target} disabled={pending} onChange={event => { setTarget(event.target.value); setProbe(null) }}>
                {[...new Set([result.fedmade.category, result.fedavg.category])].map(category =>
                  <option key={category} value={category}>{trafficName(category)}</option>)}
              </select>
            </label>
            <button disabled={pending || !group || !target} onClick={() => void checkSensitivity()}>
              <SlidersHorizontal size={16} />Try typical values
            </button>
          </div>
          {probe && <SensitivityResult result={probe} />}
        </div>
      </section>
      <section className="panel feed">
        <div className="panel-head"><h2>Measurements both models used</h2><span className="tag">{result.inputs.length} total</span></div>
        <div className="inspect-content">
          <details><summary>Show measurements</summary>
            <div className="table-wrap features"><table><thead><tr><th>Measurement</th><th>Value</th></tr></thead>
              <tbody>{result.inputs.map(row => <tr key={row.feature}><td>{row.feature}</td><td>{row.value}</td></tr>)}</tbody>
            </table></div>
          </details>
        </div>
      </section>
    </> : !pending && <section className="panel empty">
      <Split size={26} /><h2>Ready to compare</h2>
    </section>}
  </>
}
