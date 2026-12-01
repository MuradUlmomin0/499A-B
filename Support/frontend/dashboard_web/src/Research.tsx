import { useEffect, useState } from 'react'
import { errorMessage, request, type Research, type ResearchRow } from './api'

const columnTitles: Record<string, string> = {
  'Attack records flagged (%)': 'Attacks caught (%)',
  'Benign records flagged (%)': 'False alarms (%)',
  'Clean macro F1': 'F1 with unchanged labels',
  'Poisoned macro F1': 'F1 with tampered labels',
  'Target recall drop (pp)': 'Drop in detection for the targeted attack (percentage points)',
}

function ResultsTable({ rows }: { rows: ResearchRow[] }) {
  const columns = Object.keys(rows[0] ?? {}).filter(key => key !== 'method')
  return <div className="table-wrap"><table>
    <thead><tr>{columns.map(key => <th key={key}>{columnTitles[key] ?? key}</th>)}</tr></thead>
    <tbody>{rows.map(row => <tr key={row.Model}>
      {columns.map(key => {
        const value = row[key]
        return <td key={key}>{typeof value === 'number' ? value.toFixed(key.includes('F1') ? 4 : 2) : value}</td>
      })}
    </tr>)}</tbody>
  </table></div>
}

export function ResearchView() {
  const [partition, setPartition] = useState('dirichlet')
  const [labels, setLabels] = useState('poisoned')
  const [result, setResult] = useState<Research | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let current = true
    setResult(null)
    setError('')
    request<Research>('research?' + new URLSearchParams({ partition, labels }))
      .then(data => { if (current) setResult(data) })
      .catch(error => { if (current) setError(errorMessage(error)) })
    return () => { current = false }
  }, [partition, labels])

  return <>
    <header className="page-header"><div>
      <h1>Earlier results</h1><p>Final test · Average of three runs</p>
    </div></header>
    <section className="toolbar" aria-label="Experiment filters">
      <label className="field">Data across clients
        <select value={partition} onChange={event => setPartition(event.target.value)}>
          <option value="dirichlet">Different across clients</option><option value="iid">Similar across clients</option>
        </select>
      </label>
      <label className="field">Training labels
        <select value={labels} onChange={event => setLabels(event.target.value)}>
          <option value="poisoned">Tampered</option><option value="clean">Unchanged</option>
        </select>
      </label>
    </section>
    {error && <p role="alert" className="error">{error}</p>}
    {!result && !error && <p role="status" className="muted">Loading saved results…</p>}
    {result && <>
      <section className="panel research-panel">
        <div className="panel-head"><h2>Attack alerts and false alarms</h2></div>
        <ResultsTable rows={result.alerts} />
      </section>
      <section className="panel research-panel">
        <div className="panel-head"><h2>Results across 34 traffic types</h2></div>
        <ResultsTable rows={result.comparisons} />
      </section>
    </>}
  </>
}
