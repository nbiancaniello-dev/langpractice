/**
 * Persist chats per role in localStorage so a reload keeps the conversation
 * (and its LangGraph thread id, which is what the backend checkpointer keys on).
 * Every access is wrapped in try/catch: storage can be full, disabled or corrupt.
 */

const KEY = 'almacen-chat:v1'
const ROLES = ['cliente', 'dueno']

export const newThreadId = () =>
  globalThis.crypto?.randomUUID?.() ?? `t-${Date.now()}-${Math.random().toString(16).slice(2)}`

export function emptyState() {
  return {
    threads: Object.fromEntries(ROLES.map((r) => [r, newThreadId()])),
    conversations: Object.fromEntries(ROLES.map((r) => [r, []])),
  }
}

export function loadState() {
  const fresh = emptyState()
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? 'null')
    if (!saved || typeof saved !== 'object') return fresh
    for (const r of ROLES) {
      if (typeof saved.threads?.[r] === 'string') fresh.threads[r] = saved.threads[r]
      if (Array.isArray(saved.conversations?.[r])) fresh.conversations[r] = saved.conversations[r]
    }
  } catch {
    // Corrupt or unavailable storage: start fresh.
  }
  return fresh
}

export function saveState(state) {
  try {
    localStorage.setItem(KEY, JSON.stringify(state))
  } catch {
    // Quota exceeded or storage disabled: the chat still works in memory.
  }
}
