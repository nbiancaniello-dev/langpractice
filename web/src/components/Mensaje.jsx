import { intentLabel, prettySource } from '../labels.js'
import Markdown from './Markdown.jsx'

export default function Mensaje({ msg, onRetry }) {
  if (msg.from === 'user') {
    return (
      <div className="msg user">
        <span className="sr-only">Vos: </span>
        {msg.text}
      </div>
    )
  }

  if (msg.error) {
    return (
      <div className="msg bot error" role="alert">
        <p>{msg.text}</p>
        {msg.traceId && (
          <p className="trace-id">
            ID de traza: <code>{msg.traceId}</code>
          </p>
        )}
        {onRetry && (
          <button type="button" className="retry" onClick={onRetry}>
            Reintentar
          </button>
        )}
      </div>
    )
  }

  const sources = msg.sources ?? []
  return (
    <div className="msg bot">
      <span className="sr-only">Asistente: </span>
      <div className="md">
        <Markdown>{msg.text}</Markdown>
      </div>
      {(msg.intent || sources.length > 0) && (
        <div className="meta">
          {msg.intent && (
            <span className={`intent intent-${msg.intent}`} title={`Intención detectada: ${msg.intent}`}>
              {intentLabel(msg.intent)}
            </span>
          )}
          {sources.length > 0 && (
            <ul className="sources" aria-label="Fuentes">
              {sources.map((s) => (
                <li key={s} className="chip" title={s}>
                  {prettySource(s)}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  )
}

export function Escribiendo() {
  return (
    <div className="msg bot typing" role="status" aria-label="El asistente está escribiendo">
      <span className="dot" />
      <span className="dot" />
      <span className="dot" />
    </div>
  )
}
