import { useEffect, useRef, useState } from 'react'
import { getHealth, sendMessage } from './api.js'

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

const newThreadId = () => crypto.randomUUID()

export default function App() {
  const [role, setRole] = useState('cliente')
  const [threads, setThreads] = useState({ cliente: newThreadId(), dueno: newThreadId() })
  const [conversations, setConversations] = useState({ cliente: [], dueno: [] })
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [health, setHealth] = useState(null)
  const endRef = useRef(null)

  const messages = conversations[role]

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth({ status: 'down' }))
  }, [])

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const append = (msg) =>
    setConversations((c) => ({ ...c, [role]: [...c[role], msg] }))

  async function submit(text) {
    const message = text.trim()
    if (!message || loading) return
    setInput('')
    append({ from: 'user', text: message })
    setLoading(true)
    try {
      const res = await sendMessage({ threadId: threads[role], role, message })
      append({ from: 'bot', text: res.answer, intent: res.intent, sources: res.sources ?? [] })
    } catch {
      append({
        from: 'bot',
        error: true,
        text: 'El asistente todavía no está disponible. El chat se conecta en el hito 3 del proyecto.',
      })
    } finally {
      setLoading(false)
    }
  }

  function nuevaConversacion() {
    setThreads((t) => ({ ...t, [role]: newThreadId() }))
    setConversations((c) => ({ ...c, [role]: [] }))
  }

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
              role="tab"
              aria-selected={role === key}
              className={role === key ? 'active' : ''}
              onClick={() => setRole(key)}
            >
              {r.label}
            </button>
          ))}
        </div>
        <button className="link" onClick={nuevaConversacion}>
          Nueva conversación
        </button>
      </div>

      <main className="chat">
        {messages.length === 0 ? (
          <div className="empty">
            <p>{ROLES[role].hint}</p>
            <div className="sugerencias">
              {ROLES[role].sugerencias.map((s) => (
                <button key={s} onClick={() => submit(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((m, i) => <Mensaje key={i} msg={m} />)
        )}
        {loading && <div className="msg bot typing">Pensando…</div>}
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
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Escribí tu consulta…"
          aria-label="Mensaje"
        />
        <button type="submit" disabled={loading || !input.trim()}>
          Enviar
        </button>
      </form>
      <p className="thread">Conversación: {threads[role].slice(0, 8)}</p>
    </div>
  )
}

function Mensaje({ msg }) {
  return (
    <div className={`msg ${msg.from}${msg.error ? ' error' : ''}`}>
      <div className="text">{msg.text}</div>
      {msg.intent && <span className="intent">intención: {msg.intent}</span>}
      {msg.sources?.length > 0 && (
        <div className="sources">
          Fuentes: {msg.sources.join(', ')}
        </div>
      )}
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
