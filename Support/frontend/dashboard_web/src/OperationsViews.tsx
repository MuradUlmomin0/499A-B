import { useEffect, useState } from 'react'
import { ClipboardList, Download } from 'lucide-react'
import { errorMessage, request } from './api'
import { DeviceStatus } from './AutonomousLab'
import { eventLabels, formatTime, modeLabels, symptoms, type FleetState, type Incident, type Mode, type Settings } from './fleet'
import { downloadIncident } from './report'

export function Incidents() {
  const [rows, setRows] = useState<Incident[] | null>(null)
  const [error, setError] = useState('')
  const [selected, setSelected] = useState('')
  useEffect(() => {
    let active = true
    let timer: number | undefined
    const controller = new AbortController()
    async function refresh() {
      try {
        const result = await request<{ incidents: Incident[] }>('incidents', undefined, controller.signal)
        if (active) {
          setRows(result.incidents)
          setError('')
        }
      } catch (error) {
        if (active) setError(errorMessage(error))
      } finally {
        if (active) timer = window.setTimeout(() => void refresh(), 2000)
      }
    }
    void refresh()
    return () => {
      active = false
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [])
  const incident = rows?.find(row => row.id === selected)

  return <>
    <header className="page-header operations-heading"><div><h1>Incidents</h1><p>Review confirmed alerts, isolation decisions, and how each device recovered.</p></div></header>
    {error && <p className="ops-error" role="alert">{error}</p>}
    {rows === null && !error && <p role="status">Loading incident history…</p>}
    {rows && !rows.length && <section className="panel empty"><ClipboardList size={24} aria-hidden="true" />
      <h2>No incidents yet</h2><p>Confirmed alerts will appear here and stay available after a restart.</p></section>}
    {!!rows?.length && <section className="panel">
      <div className="panel-head"><h2>Recent alerts</h2><span>Up to 100 incidents</span></div>
      <div className="table-wrap"><table><thead><tr>
        <th scope="col">Device</th><th scope="col">Symptoms</th><th scope="col">Confirmed at</th>
        <th scope="col">Warning to alert</th><th scope="col">Approved by</th><th scope="col">Outcome</th>
      </tr></thead><tbody>{rows.map(row => <tr key={row.id} className={row.id === selected ? 'selected-row' : undefined}>
        <td><button className="record-button" aria-label={`Inspect ${row.device_name} incident at ${row.confirmed_at}`}
          onClick={() => setSelected(row.id)}>{row.device_name}</button></td>
        <td>{row.checks.map(check => symptoms[check.kind].title).join(' · ')}</td>
        <td>{new Date(row.confirmed_at).toLocaleString()}</td><td>{row.confirmation_seconds.toFixed(1)} s</td>
        <td>{row.approved_by ?? '—'}</td><td>{row.outcome}</td>
      </tr>)}</tbody></table></div>
    </section>}
    {incident && <section className="panel ops-detail">
      <div className="panel-head"><h2>{incident.device_name}</h2><button onClick={() => downloadIncident(incident)}><Download size={16} />Download incident report</button></div>
      <p>{incident.operation === 'presenter' ? 'Presenter scenario' : incident.operation === 'demo' ? 'Demo scenario' : 'Monitoring'} · {incident.outcome}</p>
      <h3>Action history</h3>
      <ol>{incident.events.map((event, index) =>
        <li key={index}>{new Date(event.at).toLocaleString()} · {eventLabels[event.name]} · {event.actor}</li>)}</ol>
      <p className="muted">The time in the table starts at the gateway’s first warning. Actions are labeled by their local source.</p>
    </section>}
  </>
}

function SettingsForm({ fleetState, initial }: { fleetState: FleetState; initial: Settings }) {
  const [mode, setMode] = useState<Mode>(initial.mode)
  const [critical, setCritical] = useState<string[]>(initial.critical)
  const [saved, setSaved] = useState(false)
  const { fleet } = fleetState
  const disabled = fleetState.busy || fleetState.disconnected || !fleet || fleet.operation === 'presenter'
  const unchanged = mode === initial.mode && critical.length === initial.critical.length &&
    critical.every(key => initial.critical.includes(key))
  return <form className="panel ops-detail" onSubmit={async event => {
    event.preventDefault()
    setSaved(await fleetState.action('settings', { mode, critical }))
  }}>
    <h2>Settings</h2>
    <p>Set the response for new alerts. Critical devices require approval before isolation.</p>
    {fleet?.operation === 'presenter' && <p>Switch to Monitoring or Demo mode to edit these settings.</p>}
    <fieldset disabled={disabled}>
      <label className="field">Response mode<select value={mode} onChange={event => { setMode(event.target.value as Mode); setSaved(false) }}>
        {Object.entries(modeLabels).map(([key, label]) => <option value={key} key={key}>{label}</option>)}
      </select></label>
      <div className="ops-checks" aria-label="Critical devices">{fleet?.devices.map(device => <label key={device.key}>
        <input type="checkbox" checked={critical.includes(device.key)} onChange={event => {
          setCritical(event.target.checked ? [...critical, device.key] : critical.filter(key => key !== device.key))
          setSaved(false)
        }} /> {device.name} is critical</label>)}</div>
      <button type="submit" disabled={unchanged}>Save settings</button>
    </fieldset>
    {saved && unchanged && <p role="status">Settings saved.</p>}
  </form>
}

export function Inventory({ state }: { state: FleetState }) {
  const { fleet, status } = state
  return <>
    <header className="page-header operations-heading"><div><h1>Devices</h1><p>See when each device last reported, what it does, and the limits it learned.</p></div></header>
    {!status && !state.disconnected && <p role="status">Loading devices…</p>}
    {status && !fleet && <section className="panel empty"><h2>No devices reporting yet</h2><p>Start monitoring from Live monitor.</p></section>}
    {fleet && <section className="panel">
      <div className="panel-head"><h2>Device inventory</h2><span>{fleet.devices.length} devices</span></div>
      <div className="table-wrap"><table><thead><tr>
        <th scope="col">Device</th><th scope="col">Role</th><th scope="col">Last seen</th><th scope="col">Critical</th>
        <th scope="col">Learned limits</th><th scope="col">Status</th>
      </tr></thead><tbody>{fleet.devices.map(device => <tr key={device.key}>
        <td>{device.room}</td><td>{device.role}</td><td>{formatTime(device.last_seen)}</td><td>{device.critical ? 'Yes' : 'No'}</td>
        <td>{device.packet_limit === null ? 'Learning' : `${device.packet_limit} readings / 2 s · ${device.size_limit} bytes`}</td>
        <td><DeviceStatus status={device.status} seconds={device.learning_remaining} /></td>
      </tr>)}</tbody></table></div>
    </section>}
    {status && <SettingsForm fleetState={state} initial={status.settings} />}
  </>
}
