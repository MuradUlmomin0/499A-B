import { lazy, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { BarChart3, BookOpen, ClipboardList, Cpu, ShieldCheck, Unplug } from 'lucide-react'
import { AutonomousLab } from './AutonomousLab'
import { AutomaticReplay } from './AutomaticReplay'
import { request, errorMessage, type Bootstrap } from './api'
import { Compare } from './Compare'
import { Incidents, Inventory } from './OperationsViews'
import { useFleet } from './fleet'
import { version } from '../package.json'
import { PacketReplay } from './PacketReplay'
import { Replay } from './Replay'
import { ResearchView } from './Research'
import './styles.css'
import './cockpit.css'
import './visitor.css'
import './review.css'
import './operations.css'
import './theme.css'

const Benchmark = lazy(() => import('./Benchmark').then(module => ({ default: module.Benchmark })))

const views = [
  { id: 'live', title: 'Live monitor', icon: ShieldCheck },
  { id: 'incidents', title: 'Incidents', icon: ClipboardList },
  { id: 'devices', title: 'Devices', icon: Cpu },
  { id: 'evaluation', title: 'Evaluation', icon: BarChart3 },
  { id: 'research', title: 'Research / About', icon: BookOpen },
] as const
const evaluations = ['Automatic replay', 'Compare models', 'N-BaIoT results'] as const

function Evaluation({ initial = 'Automatic replay' }: { initial?: (typeof evaluations)[number] }) {
  const [view, setView] = useState<(typeof evaluations)[number]>(initial)
  const [showSamples, setShowSamples] = useState(false)
  const [bootstrap, setBootstrap] = useState<Bootstrap | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!showSamples || bootstrap) return
    let active = true
    request<Bootstrap>('bootstrap').then(value => { if (active) setBootstrap(value) })
      .catch(error => { if (active) setError(errorMessage(error)) })
    return () => { active = false }
  }, [showSamples, bootstrap])

  return <>
    <header className="page-header operations-heading"><div><h1>Evaluation</h1><p>Saved-model predictions and held-out benchmark results.</p></div></header>
    <nav className="review-switch" aria-label="Evaluation views">
      {evaluations.map(name => <button key={name} aria-current={name === view ? 'page' : undefined}
        onClick={() => setView(name)}>{name}</button>)}
    </nav>
    {view === 'Automatic replay' && <AutomaticReplay />}
    {view === 'Compare models' && <>
      <Compare />
      <details className="panel review-appendix" onToggle={event => setShowSamples(event.currentTarget.open)}>
        <summary>Inspect additional traffic samples</summary>
        {showSamples && <Replay bootstrap={bootstrap} bootstrapError={error} />}
      </details>
    </>}
    {view === 'N-BaIoT results' && <Suspense fallback={<p role="status">Loading results…</p>}><Benchmark /></Suspense>}
  </>
}

function Research() {
  const [open, setOpen] = useState<string[]>([])
  return <>
    <header className="page-header operations-heading"><div><h1>Research / About</h1><p>Research methods, results, and limitations.</p></div></header>
    <section className="panel review-overview">
      <h2>About PRIVATE SHIELD</h2>
      <p>PRIVATE SHIELD studies how federated IoT detectors respond to corrupted training labels and how alert thresholds transfer to held-out devices.</p>
      <p>Federated learning combines model updates from clients that train on their own data. Evaluation runs saved models on recorded traffic. The live gateway monitors and isolates devices in a simulated fleet.</p>
      <div className="review-links">
        <a href="/PRIVATE_SHIELD_NBaIoT_Manuscript.pdf">Research paper</a>
        <a href="https://github.com/MuradUlmomin0/499A-B">GitHub</a>
      </div>
    </section>
    <section className="panel ops-detail">
      <h2>Known limitations</h2>
      <ul>
        <li>The simulator and gateway run on one computer. The gateway identifies virtual devices by assigned local sockets.</li>
        <li>The live detector learns limits for two behaviors, frequent readings and oversized messages. The saved models use a different set of traffic measurements and run on recorded data.</li>
        <li>Isolation blocks readings inside the simulation. The dashboard is intended for local use.</li>
        <li>In the earlier fixed-limit lab check, a firmware-like change and gradual message-size drift each triggered one false alert.</li>
        <li>The calibration study used recorded normal readings with unverified capture timing.</li>
        <li>The packet-volume rule missed all three labeled starts in the first IoT-23 clip.</li>
      </ul>
    </section>
    {[['results', 'Earlier experiments'], ['packets', 'Packet replay and its limitations']].map(([key, title]) =>
      <details className="panel review-appendix" key={key} onToggle={event => {
        const visible = event.currentTarget.open
        setOpen(previous => visible ? [...previous, key] : previous.filter(item => item !== key))
      }}><summary>{title}</summary>
        {open.includes(key) && (key === 'results' ? <ResearchView /> : <PacketReplay />)}
      </details>
    )}
  </>
}

function Dashboard() {
  const [view, setView] = useState<(typeof views)[number]['id']>('live')
  const [initialEvidence, setInitialEvidence] = useState<(typeof evaluations)[number]>('Automatic replay')
  const state = useFleet()

  function navigate(next: (typeof views)[number]['id']) {
    setView(next)
    window.scrollTo(0, 0)
  }

  return <div className="shell">
    <aside className="sidebar">
      <div className="brand"><span className="brand-mark"><ShieldCheck size={21} /></span><strong>PRIVATE SHIELD</strong></div>
      <nav aria-label="Dashboard views">
        {views.map(({ id, title, icon: Icon }) =>
          <button key={id} aria-current={view === id ? 'page' : undefined} onClick={() => { setInitialEvidence('Automatic replay'); navigate(id) }}>
            <Icon size={17} aria-hidden="true" />{title}
          </button>
        )}
      </nav>
    </aside>
    <main className="workspace">
      {state.disconnected && <p role="alert" className="ops-error"><Unplug size={18} aria-hidden="true" /><strong>Backend disconnected</strong> Trying to reconnect. Any readings on screen may be out of date.</p>}
      {state.error && <p role="alert" className="ops-error">{state.error}</p>}
      {view === 'live' && <AutonomousLab state={state} onEvaluate={() => { setInitialEvidence('N-BaIoT results'); navigate('evaluation') }} />}
      {view === 'incidents' && <Incidents />}
      {view === 'devices' && <Inventory state={state} />}
      {view === 'evaluation' && <Evaluation key={initialEvidence} initial={initialEvidence} />}
      {view === 'research' && <Research />}
      <footer className="ops-footer">PRIVATE SHIELD v{version}</footer>
    </main>
  </div>
}

createRoot(document.getElementById('root')!).render(<Dashboard />)
