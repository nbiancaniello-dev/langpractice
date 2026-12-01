import { mockGetHealth, mockSendMessage } from './mock.js'

const BASE = '/api'

/** True when the UI runs against canned answers (`VITE_MOCK_API=true` at build/dev time). */
export const MOCK_API = import.meta.env.VITE_MOCK_API === 'true'

/**
 * Error thrown by the API client. `kind` lets the UI pick a message:
 * - `network`: the request never reached the server
 * - `unconfigured`: 503, the API is up but Gemini or its database is not available (`message` says which)
 * - `unavailable`: 404, the chat endpoint does not exist yet
 * - `server`: any other non-2xx answer
 *
 * `traceId` is the API's `X-Trace-Id` header: the LangSmith run id of the turn
 * (and the id in the API logs), shown under the error so it can be looked up.
 */
export class ApiError extends Error {
  constructor(kind, message, status, traceId = null) {
    super(message)
    this.name = 'ApiError'
    this.kind = kind
    this.status = status
    this.traceId = traceId
  }
}

async function readDetail(res) {
  try {
    const body = await res.json()
    return typeof body?.detail === 'string' ? body.detail : ''
  } catch {
    return ''
  }
}

export async function getHealth() {
  if (MOCK_API) return mockGetHealth()
  const res = await fetch(`${BASE}/health`)
  return res.json()
}

/** Send a chat message: `POST /api/chat` -> `{ answer, intent, sources }`. */
export async function sendMessage({ threadId, role, message }) {
  if (MOCK_API) return mockSendMessage({ role, message })

  let res
  try {
    res = await fetch(`${BASE}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ thread_id: threadId, role, message }),
    })
  } catch (err) {
    throw new ApiError('network', err?.message ?? 'Network error')
  }

  if (res.ok) return res.json()

  const detail = await readDetail(res)
  const traceId = res.headers.get('X-Trace-Id')
  if (res.status === 503) throw new ApiError('unconfigured', detail, 503, traceId)
  if (res.status === 404) throw new ApiError('unavailable', detail, 404, traceId)
  throw new ApiError('server', detail, res.status, traceId)
}
