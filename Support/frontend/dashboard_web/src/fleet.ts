import { useCallback, useEffect, useState } from 'react'
import { errorMessage, request } from './api'

export type DeviceState = 'waiting' | 'learning' | 'healthy' | 'suspicious' | 'confirmed' | 'quarantined' | 'probation'
export type Device = {
  key: string; name: string; role: string; room: string; status: DeviceState
  accepted: number; blocked: number; packet_limit: number | null; size_limit: number | null
  review_remaining: number; learning_remaining: number; critical: boolean; can_release: boolean
  last_seen: string | null; history: { packets: number; bytes: number }[]
}
export type Mode = 'monitor' | 'approval' | 'auto'
export type Operation = 'monitoring' | 'demo' | 'presenter'
export type Settings = { mode: Mode; critical: string[] }
type EventName = 'approved' | 'warning' | 'confirmed' | 'isolated' | 'released' | 'resolved' | 'ended'
export type Symptom = 'reporting_burst' | 'large_payload'
export type Incident = {
  id: string; device_key: string; device_name: string; category: Symptom
  checks: { kind: Symptom; observed: number; limit: number }[]
  approval_required: boolean; approved_by: string | null; confirmed_at: string
  confirmation_seconds: number; operation: string; response_mode: Mode; outcome: string
  timeline: { name: EventName; seconds: number }[]
  events: { name: EventName; at: string; actor: string }[]
}
type Fleet = {
  mode: Mode; operation: Operation; gateway_pid: number; generator_pid: number
  devices: Device[]; incident: Incident | null; incidents: Incident[]; error: string | null
}
type Common = { counts: { today: number; last_alert: string | null }; settings: Settings }
type Status = Common & ({ active: false } | ({ active: true } & Fleet))

export const modeLabels: Record<Mode, string> = {
  monitor: 'Monitor only', approval: 'Ask before isolation', auto: 'Isolate automatically',
}
export const statusLabels: Record<DeviceState, string> = {
  waiting: 'Connecting', learning: 'Learning baseline', healthy: 'Reporting normally',
  suspicious: 'Unusual readings', confirmed: 'Alert confirmed', quarantined: 'Isolated',
  probation: 'Checking after reconnecting',
}
export const eventLabels: Record<EventName, string> = {
  approved: 'Operator approved isolation', warning: 'Unusual readings noticed', confirmed: 'Alert confirmed',
  isolated: 'Device isolated', released: 'Device reconnected', resolved: 'Normal readings verified',
  ended: 'Run ended before recovery',
}
export const operationLabels: Record<Operation, string> = {
  monitoring: 'Monitoring', demo: 'Scenario', presenter: 'Automatic scenario',
}

export const symptoms = {
  reporting_burst: {
    title: 'Readings arrived too often',
    causes: 'A retry loop, a reporting setting, or excessive traffic.',
  },
  large_payload: {
    title: 'Messages were too large',
    causes: 'A software update, unexpected fields, or a message format change.',
  },
}

export function incidentOperationLabel(operation: string) {
  return operation === 'single' ? operationLabels.demo : operationLabels[operation as Operation] ?? operation
}

export function incidentEvents(incident: Incident) {
  return incident.events.map(event => (
    incident.operation === 'presenter' && event.name === 'released' && event.actor !== 'Local operator'
      ? { ...event, actor: 'Scenario controller' }
      : event
  ))
}

export function formatTime(time: string | null) {
  return time ? new Date(time).toLocaleTimeString() : '—'
}

export function useFleet() {
  const [status, setStatus] = useState<Status | null>(null)
  const [busy, setBusy] = useState(false)
  const [disconnected, setDisconnected] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    if (busy) return
    let active = true
    let timer: number | undefined
    const controller = new AbortController()
    async function poll() {
      let wait = 450
      try {
        const result = await request<Status>('autonomous-lab', undefined, controller.signal)
        if (active) {
          setStatus(result)
          setDisconnected(false)
        }
      } catch {
        wait = 1500
        if (active) setDisconnected(true)
      } finally {
        if (active) timer = window.setTimeout(() => void poll(), wait)
      }
    }
    void poll()
    return () => {
      active = false
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [busy])

  const action = useCallback(async (operation: 'operation' | 'settings' | 'release' | 'approve-isolation', body: object) => {
    setBusy(true)
    setError('')
    try {
      setStatus(await request<Status>(`autonomous-lab/${operation}`, body))
      return true
    } catch (error) {
      setError(errorMessage(error))
      return false
    } finally {
      setBusy(false)
    }
  }, [])

  return { status, fleet: status?.active ? status : null, busy, disconnected, error, action }
}

export type FleetState = ReturnType<typeof useFleet>
