export type Model = { key: string; label: string }
export type Bootstrap = { models: Model[]; records: number }

export type RecordPrediction = {
  index: number
  category: string
  score: number
  elapsed_ms: number
  top: { category: string; score: number }[]
  inputs: { feature: string; value: number }[]
  testing_only: boolean
}

export type ResearchRow = Record<string, string | number>
export type Research = { alerts: ResearchRow[]; comparisons: ResearchRow[] }

export async function request<T>(path: string, body?: object, signal?: AbortSignal): Promise<T> {
  const deadline = AbortSignal.timeout(5000)
  const requestSignal = signal ? AbortSignal.any([signal, deadline]) : deadline
  const response = await fetch('/api/' + path, body === undefined ? { signal: requestSignal } : {
    signal: requestSignal,
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const result = await response.json()
  if (!response.ok) throw new Error(result.error ?? 'The local service could not complete the request.')
  return result as T
}

export function errorMessage(error: unknown) {
  if (error instanceof TypeError) return 'Couldn’t connect to the dashboard. Try again.'
  return error instanceof Error ? error.message : 'Something went wrong. Try again.'
}
