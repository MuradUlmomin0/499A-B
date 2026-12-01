import { useState } from 'react'
import { Activity, Bell, Camera, CircleAlert, CircleCheck, Clock3, Cpu, Droplet, Hourglass, Lightbulb, Lock, Plug, Radio, ShieldCheck, Thermometer } from 'lucide-react'
import { eventLabels, formatTime, modeLabels, statusLabels, symptoms, type Device, type FleetState, type Incident, type Operation } from './fleet'
import './fleet.css'

const deviceIcons: Record<string, typeof Activity> = {
  thermostat: Thermometer, camera: Camera, doorbell: Bell, light: Lightbulb, plug: Plug, water: Droplet,
}
const statusIcons: Record<Device['status'], typeof Activity> = {
  waiting: Radio, learning: Hourglass, healthy: CircleCheck, suspicious: CircleAlert,
  confirmed: CircleAlert, quarantined: Lock, probation: Clock3,
}

export function DeviceStatus({ status, seconds }: { status: Device['status']; seconds?: number }) {
  const Icon = statusIcons[status]
  const remaining = Math.ceil(seconds ?? 0)
  const countdown = `${Math.floor(remaining / 60)}:${String(remaining % 60).padStart(2, '0')}`
  return <span className={`device-status ${status}`}><Icon size={15} aria-hidden="true" />
    {statusLabels[status]}{status === 'learning' && remaining > 0 ? ` (${countdown})` : ''}
  </span>
}

function DeviceCard({ device, measure }: { device: Device; measure: 'packets' | 'bytes' }) {
  const Icon = deviceIcons[device.key] ?? Activity
  const limit = measure === 'packets' ? device.packet_limit : device.size_limit
  const ceiling = Math.max(1, (limit ?? 0) * 1.3, ...device.history.map(sample => sample[measure]))
  const newest = device.history.at(-1)?.[measure]
  return <article className={`fleet-device ${device.status}`}>
    <div className="fleet-device-icon"><Icon size={21} aria-hidden="true" /></div>
    <h3>{device.name}</h3><p>{device.room}{device.critical ? ' · Critical' : ''}</p>
    <DeviceStatus status={device.status} seconds={device.learning_remaining} />
    <div className="fleet-spark" role="img" aria-label={`Last check ${newest ?? 'awaiting readings'}. Limit ${limit ?? 'learning'}.`}>
      {limit !== null && <i style={{ bottom: `${limit / ceiling * 100}%` }} />}
      {device.history.map((sample, index) => <span key={index} className={limit !== null && sample[measure] > limit ? 'over' : ''}
        style={{ height: `${Math.max(3, sample[measure] / ceiling * 100)}%` }} />)}
    </div>
    <dl><div><dt>Accepted</dt><dd>{device.accepted}</dd></div><div><dt>Blocked</dt><dd>{device.blocked}</dd></div></dl>
  </article>
}

function IncidentDetails({ incident, device, state }: { incident: Incident; device: Device; state: FleetState }) {
  const confirmed = incident.timeline.find(event => event.name === 'confirmed')?.seconds
  const isolated = incident.timeline.find(event => event.name === 'isolated')?.seconds
  const disabled = state.busy || state.disconnected
  return <div className="fleet-evidence">
    <div className="alert-title"><CircleAlert size={21} aria-hidden="true" /><h3>{symptoms[incident.category].title}</h3></div>
    <p className="fleet-affected">{device.name} · {device.room}</p>
    <dl className="evidence">
      {incident.checks.map(check => <div key={check.kind}>
        <dt>{check.kind === 'large_payload' ? 'Largest message' : 'Readings in 2 seconds'}</dt>
        <dd>{check.observed} {check.kind === 'large_payload' ? 'bytes' : 'readings'} · limit {check.limit}</dd>
      </div>)}
      <div><dt>Confirmed after warning</dt><dd>{incident.confirmation_seconds.toFixed(1)} s</dd></div>
      {isolated !== undefined && confirmed !== undefined && <div><dt>Isolated after confirmation</dt><dd>{(isolated - confirmed).toFixed(1)} s</dd></div>}
    </dl>
    <h3>Possible causes</h3>
    <ul>{incident.checks.map(check => <li key={check.kind}>{symptoms[check.kind].causes}</li>)}</ul>
    <h3>Timeline</h3>
    <ol className="fleet-timeline">{incident.timeline.map((event, index) =>
      <li key={index}><span>{eventLabels[event.name]}</span><time>+{event.seconds.toFixed(1)} s</time></li>)}</ol>
    <h3>How to fix it</h3>
    {incident.checks.map(check => <ol key={check.kind}>{symptoms[check.kind].steps.map(step => <li key={step}>{step}</li>)}</ol>)}
    {device.status === 'confirmed' && incident.approval_required && <div className="fleet-release">
      <button disabled={disabled} onClick={() => void state.action('approve-isolation', { id: incident.id })}>Approve isolation</button>
      <p>{device.critical ? 'Critical device. Isolation needs approval.' : 'The gateway is waiting for approval.'}</p>
    </div>}
    {device.status === 'confirmed' && incident.response_mode === 'monitor' && <p>Monitor only. Readings are still being accepted.</p>}
    {device.status === 'quarantined' && <div className="fleet-release">
      {device.can_release && state.fleet?.operation !== 'presenter' && <button disabled={disabled}
        onClick={() => void state.action('release', { id: incident.id })}>Confirm fix and reconnect</button>}
      <p>{device.can_release ? 'Readings are back within the limit.' : 'Waiting for readings to return to normal.'}</p>
    </div>}
    {device.status === 'probation' && <p>{device.review_remaining} more normal checks needed.</p>}
  </div>
}

export function AutonomousLab({ state, onEvaluate }: { state: FleetState; onEvaluate: () => void }) {
  const [measure, setMeasure] = useState<'packets' | 'bytes'>('packets')
  const [selected, setSelected] = useState('')
  const { fleet, status } = state
  const ready = fleet?.devices.filter(device => device.status === 'healthy').length
  const learning = fleet?.devices.some(device => device.status === 'learning')
  const warning = fleet?.devices.some(device => device.status === 'suspicious')
  const activeIncidents = fleet?.incidents.filter(row => row.outcome !== 'Recovered') ?? []
  const incident = activeIncidents.find(row => row.id === selected) ?? activeIncidents.at(-1) ?? fleet?.incident
  const device = fleet?.devices.find(node => node.key === incident?.device_key)
  const step = device?.status === 'quarantined'
    ? (device.can_release ? '5 of 6 · Simulating the fix' : '4 of 6 · Device isolated')
    : device?.status === 'probation' ? '5 of 6 · Checking recovery'
    : incident?.outcome === 'Recovered' ? '6 of 6 · Device recovered'
    : device?.status === 'confirmed' ? '3 of 6 · Alert confirmed'
    : warning ? '2 of 6 · Warning'
    : learning ? 'Getting ready · Learning normal readings'
    : '1 of 6 · Normal activity'

  return <div className="fleet-view">
    <header className="monitor-hero">
      <div className="monitor-title">
        <span className="ops-badge"><Activity aria-hidden="true" size={15} />Simulation</span>
        <h1>Live monitor</h1>
        <p>Monitor six simulated devices and see how the gateway responds to unusual activity.</p>
      </div>
      <div className="fleet-preview">
        <h2>Fleet status</h2>
        <dl className="ops-stats">
          <div><dt><Cpu size={16} aria-hidden="true" />Devices</dt><dd>{fleet?.devices.length ?? (status ? '0' : '—')}</dd></div>
          <div><dt><CircleCheck size={16} aria-hidden="true" />Reporting normally</dt><dd>{ready ?? '—'}</dd></div>
          <div><dt><Bell size={16} aria-hidden="true" />Incidents today</dt><dd>{status?.counts.today ?? '—'}</dd></div>
          <div><dt><Clock3 size={16} aria-hidden="true" />Last alert</dt><dd>{formatTime(status?.counts.last_alert ?? null)}</dd></div>
        </dl>
      </div>
    </header>
    <section className="toolbar ops-controls" aria-label="Monitoring controls">
      <label className="field">Operating mode
        <select value={fleet?.operation === 'demo' || fleet?.operation === 'presenter' ? fleet.operation : 'monitoring'}
          disabled={state.busy || state.disconnected || !status}
          onChange={event => void state.action('operation', { operation: event.target.value as Operation })}>
          <option value="monitoring">Monitoring</option><option value="demo">Demo mode</option>
          <option value="presenter">Presenter mode</option>
        </select>
      </label>
      <span>{fleet?.operation === 'presenter' ? 'Presenter uses automatic isolation for noncritical devices.' :
        fleet ? modeLabels[fleet.mode] : 'Waiting for the gateway'}</span>
      {status && (!fleet || fleet.error) && <button disabled={state.busy || state.disconnected}
        onClick={() => void state.action('operation', { operation: 'monitoring' })}>Restart monitoring</button>}
    </section>
    {fleet?.operation === 'presenter' && <p className="ops-presenter" role="status"><strong>{step}</strong>
      <span>This run uses a short warm-up and stages recovery for the presentation.</span></p>}
    {fleet?.error && <p className="ops-error" role="alert">{fleet.error}</p>}

    {!fleet && !status && !state.disconnected && <div className="ops-skeleton" role="status"><span>Loading the fleet…</span><i /><i /><i /></div>}
    {fleet && <div className="fleet-layout">
      <section className="panel fleet-network" aria-label="Virtual devices">
        <div className="panel-head"><h2>Devices</h2><span>{ready} of {fleet.devices.length} reporting normally</span></div>
        <label className="fleet-chart-control">Traffic chart
          <select value={measure} onChange={event => setMeasure(event.target.value as 'packets' | 'bytes')}>
            <option value="packets">Readings every 2 seconds</option><option value="bytes">Largest reading (bytes)</option>
          </select>
        </label>
        <div className="fleet-devices">{fleet.devices.map(node => <DeviceCard key={node.key} device={node} measure={measure} />)}</div>
        <div className="ops-legend" aria-label="Device status legend">
          {(['learning', 'healthy', 'suspicious', 'confirmed', 'quarantined', 'probation'] as const).map(status =>
            <DeviceStatus key={status} status={status} />)}
        </div>
      </section>
      <section className="panel fleet-incident" aria-label="Incident details">
        <div className="panel-head"><h2>Incident</h2></div>
        {activeIncidents.length > 1 && <label className="field ops-incident-select">Open incident
          <select value={incident?.id} onChange={event => setSelected(event.target.value)}>
            {activeIncidents.map(row => <option key={row.id} value={row.id}>{row.device_name}</option>)}
          </select></label>}
        {incident && device ? <IncidentDetails incident={incident} device={device} state={state} />
          : <div className="fleet-clear"><ShieldCheck size={27} aria-hidden="true" />
            <p>{warning ? 'Checking unusual readings' : 'No incidents yet'}</p>
            <small>{learning ? 'Devices are learning their usual activity.' : 'Confirmed alerts will appear here.'}</small></div>}
      </section>
    </div>}
    {fleet && <details className="review-process">
      <summary>How this run is separated</summary>
      <p>Simulator process {fleet.generator_pid} sends local readings. Gateway process {fleet.gateway_pid} checks the timing and size independently.</p>
    </details>}
    <section className="ops-evidence" aria-label="Evaluation highlights">
      <div>
        <strong>False alarms fell from 49.98% to 0.88% on average.</strong>
        <span>After calibration, the rate ranged from 0.27% to 1.53% across 20 splits.</span>
        <span>Attack recall changed from 99.99% to 99.95%. Offline test on recorded data from one device.</span>
      </div>
      <button onClick={onEvaluate}>View evaluation</button>
    </section>
  </div>
}
