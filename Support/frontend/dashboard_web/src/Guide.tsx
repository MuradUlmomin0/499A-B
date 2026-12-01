import { useEffect, useRef, useState, type ReactNode } from 'react'
import { BookOpen, X } from 'lucide-react'

const terms = [
  ['Baseline', 'The usual activity of a device, measured from the readings it sends during setup.'],
  ['Threshold', 'The cutoff the system uses to decide whether a measurement or score is unusual.'],
  ['False alarm', 'An alert on normal traffic.'],
  ['Recall', 'The share of actual attack records that the detector flagged.'],
  ['Isolation', 'The gateway blocks a device’s readings in this simulation while the other devices keep reporting.'],
  ['Probation', 'The short check after reconnecting, when the gateway looks for several normal intervals before marking recovery.'],
]

const stops = [
  ['Devices', 'Watch a device card report its usual activity. During warm-up, the gateway is learning how often the device reports and how large its readings are.'],
  ['Incident', 'In Demo or Presenter mode, an unusual reading pattern appears on its own. The incident panel shows the measurement and the limit it crossed.'],
  ['Isolation', 'After two abnormal checks, the response mode decides whether to isolate now, ask the operator, or continue monitoring.'],
  ['Fix and reconnect', 'Read the possible causes and recovery steps. In Demo mode, an operator reconnects the device once it is ready. Presenter mode stages that action.'],
  ['Evaluation', 'See trained models score recorded data. Open the calibration example to see the effect of choosing an alert setting for each device.'],
]

function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const element = dialog.current
    element?.showModal()
    return () => element?.close()
  }, [])
  return <dialog ref={dialog} className="ops-dialog" aria-label={title} onCancel={event => { event.preventDefault(); onClose() }}>
    <header><h2>{title}</h2><button onClick={onClose} aria-label="Close"><X size={19} /></button></header>
    {children}
  </dialog>
}

export function Glossary({ onClose }: { onClose: () => void }) {
  return <Modal title="Glossary" onClose={onClose}><dl>{terms.map(([term, meaning]) =>
    <div key={term}><dt>{term}</dt><dd>{meaning}</dd></div>)}</dl></Modal>
}

export function Tour({ onClose, onNavigate }: { onClose: () => void; onNavigate: (page: 'live' | 'evaluation') => void }) {
  const [step, setStep] = useState(0)
  const last = step === stops.length - 1
  return <Modal title="Dashboard tour" onClose={onClose}>
    <p>Step {step + 1} of {stops.length}</p><h3>{stops[step][0]}</h3><p>{stops[step][1]}</p>
    <div className="toolbar"><button disabled={step === 0} onClick={() => setStep(step - 1)}>Back</button>
      <button className="primary" onClick={() => {
        if (last) onClose()
        else {
          setStep(step + 1)
          onNavigate(step === 3 ? 'evaluation' : 'live')
        }
      }}>{last ? 'Finish tour' : 'Next'}</button></div>
  </Modal>
}

export function HelpLink({ onClick, label }: { onClick: () => void; label: string }) {
  return <button className="ops-help" onClick={onClick}><BookOpen size={15} aria-hidden="true" />{label}</button>
}
