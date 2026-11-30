const BASE = '/api'

export async function getHealth() {
  const res = await fetch(`${BASE}/health`)
  return res.json()
}

/**
 * Send a chat message. The endpoint arrives in milestone 3;
 * until then this throws and the UI shows a friendly notice.
 */
export async function sendMessage({ threadId, role, message }) {
  const res = await fetch(`${BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ thread_id: threadId, role, message }),
  })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json() // { answer, intent, sources }
}
