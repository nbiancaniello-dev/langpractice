import { useEffect, useRef, useState } from 'react'
import { getHealth, MOCK_API, sendMessage } from './api.js'
import Mensaje, { Escribiendo } from './components/Mensaje.jsx'
import { errorMessage } from './labels.js'
import { demoConversations } from './mock.js'
import { emptyState, loadState, newThreadId, saveState } from './storage.js'

const ROLES = {
  cliente: {
    label: 'Cliente',
    hint: 'Consultá horarios, envíos, devoluciones o el estado de tu pedido.',
    sugerencias: [
      '¿Hasta qué hora abren los sábados?',
      '¿Cuánto cuesta el envío a Caballito?',
      '¿Dónde está mi pedido P-1038? Mi email es valentina.diaz@example.com',
    ],
  },
  dueno: {
    label: 'Dueño',
    hint: 'Consultá stock, ventas y las políticas de la tienda.',
    sugerencias: [
      '¿Qué productos están por debajo del stock mínimo?',
      '¿Cuáles fueron los productos más vendidos este mes?',
      '¿Cuál es nuestra política de devoluciones para frescos?',
    ],
  },
}

const demoParam = () =>
  MOCK_API ? new URLSearchParams(window.location.search).get('demo') : null

/** Initial state: saved chats, or sample chats with `?demo` in mock mode. */
function initialState() {
  if (demoParam() !== null) {
    return { ...emptyState(), conversations: demoConversations() }
  }
  return loadState()
}

export default function App() {
  const [role, setRole] = useState(() => (demoParam() === 'dueno' ? 'dueno' : 'cliente'))
  const [{ threads, conversations }, setChat] = useState(initialState)
  const [input, setInput] = useState('')
  const [pendingRole, setPendingRole] = useState(null)
  const [health, setHealth] = useState(null)
  const endRef = useRef(null)
  const inputRef = useRef(null)

  const messages = conversations[role]
  const loading = pendingRole !== null

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth({ status: 'down' }))
  }, [])

  useEffect(() => {
    saveState({ threads, conversations })
  }, [threads, conversations])

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, pendingRole])

  const append = (forRole, msg) =>
    setChat((s) => ({
      ...s,
      conversations: { ...s.conversations, [forRole]: [...s.conversations[forRole], msg] },
    }))

  async function submit(text, { retry = false } = {}) {
    const message = text.trim()
    if (!message || loading) return
    // The answer goes to the role that asked, even if the user switches tabs meanwhile.
    const forRole = role
    if (retry) {
      // Drop the error bubble; the user message is already in the chat.
      setChat((s) => ({
        ...s,
        conversations: { ...s.conversations, [forRole]: s.conversations[forRole].slice(0, -1) },
      }))
    } else {
      setInput('')
      append(forRole, { from: 'user', text: message })
    }
    setPendingRole(forRole)
    try {
      const res = await sendMessage({ threadId: threads[forRole], role: forRole, message })
      append(forRole, {
        from: 'bot',
        text: res.answer ?? '',
        intent: res.intent,
        sources: res.sources ?? [],
      })
    } catch (err) {
      append(forRole, {
        from: 'bot',
        error: true,
        text: errorMessage(err),
        retryText: message,
        traceId: err?.traceId ?? null,
      })
    } finally {
      setPendingRole(null)
      inputRef.current?.focus()
    }
  }

  function nuevaConversacion() {
    setChat((s) => ({
      threads: { ...s.threads, [role]: newThreadId() },
      conversations: { ...s.conversations, [role]: [] },
    }))
    setInput('')
    inputRef.current?.focus()
  }

  const last = messages[messages.length - 1]

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>Almacén La Esquina</h1>
          <p className="subtitle">Asistente con LangChain + LangGraph + Gemini</p>
        </div>
        <EstadoServicio health={health} />
      </header>

      <div className="toolbar">
        <div className="roles" role="tablist" aria-label="Rol">
          {Object.entries(ROLES).map(([key, r]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={role === key}
              aria-controls="chat"
              className={role === key ? 'active' : ''}
              onClick={() => setRole(key)}
            >
              {r.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="link"
          onClick={nuevaConversacion}
          disabled={messages.length === 0 || pendingRole === role}
        >
          Nueva conversación
        </button>
      </div>

      <main
        id="chat"
        className="chat"
        role="log"
        aria-live="polite"
        aria-relevant="additions"
        aria-busy={pendingRole === role}
        aria-label={`Conversación como ${ROLES[role].label}`}
      >
        {messages.length === 0 ? (
          <div className="empty">
            <p>{ROLES[role].hint}</p>
            <div className="sugerencias">
              {ROLES[role].sugerencias.map((s) => (
                <button type="button" key={s} onClick={() => submit(s)} disabled={loading}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((m, i) => (
            <Mensaje
              key={i}
              msg={m}
              onRetry={
                m.error && m === last && m.retryText && !loading
                  ? () => submit(m.retryText, { retry: true })
                  : undefined
              }
            />
          ))
        )}
        {pendingRole === role && <Escribiendo />}
        <div ref={endRef} />
      </main>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault()
          submit(input)
        }}
      >
        <input
          ref={inputRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Escribí tu consulta…"
          aria-label="Mensaje"
          maxLength={2000}
          autoComplete="off"
          enterKeyHint="send"
        />
        <button type="submit" disabled={loading || !input.trim()}>
          Enviar
        </button>
      </form>
      <p className="thread">
        {MOCK_API && <span className="demo">Modo demo: respuestas de prueba</span>}
        <span>Conversación {threads[role].slice(0, 8)}</span>
      </p>
    </div>
  )
}

function EstadoServicio({ health }) {
  if (!health) return <span className="badge">Conectando…</span>
  if (health.status === 'ok') {
    return (
      <span className={`badge ${health.gemini_configured ? 'ok' : 'warn'}`}>
        {health.gemini_configured ? 'Servicio activo' : 'Falta GOOGLE_API_KEY'}
      </span>
    )
  }
  return <span className="badge down">Servicio no disponible</span>
}
