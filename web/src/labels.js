/** Friendly Spanish labels for the classifier's intents. */
export const INTENT_LABELS = {
  faq: 'Preguntas frecuentes',
  order_status: 'Estado de pedido',
  inventory: 'Stock',
  sales: 'Ventas',
  other: 'Otra consulta',
}

export const intentLabel = (intent) => INTENT_LABELS[intent] ?? 'Otra consulta'

// File names are ASCII slugs; put back accents for words that need them.
const ACCENTS = { envios: 'envíos', politica: 'política', informacion: 'información' }

/** "data/docs/envios-y-retiros.md" -> "Envíos y retiros". */
export function prettySource(source) {
  const file = String(source).split(/[\\/]/).pop().replace(/\.md$/i, '')
  const words = file
    .split(/[-_]+/)
    .filter(Boolean)
    .map((w) => ACCENTS[w.toLowerCase()] ?? w)
    .join(' ')
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : String(source)
}

/** Message shown for each ApiError kind. */
export function errorMessage(err) {
  switch (err?.kind) {
    case 'network':
      return 'No pudimos conectarnos con el servidor. Revisá tu conexión y volvé a intentar.'
    case 'unconfigured':
      // 503 covers both a missing key and an unreachable database; the API says which.
      if (err.message) return err.message
      return 'Falta configurar la clave de Gemini (GOOGLE_API_KEY) en el servidor. Agregala en el archivo .env y reiniciá la API.'
    case 'unavailable':
      return 'El chat todavía no está disponible en este servidor. Se habilita cuando la API publique /chat.'
    default:
      // 429 (Gemini quota), 504 (Gemini too slow) and 500 come with a Spanish detail from the API.
      if (err?.message) return err.message
      if (err?.status === 504) return 'El asistente tardó demasiado en responder. Probá de nuevo en unos segundos.'
      return 'El asistente tuvo un problema al responder. Probá de nuevo en unos segundos.'
  }
}
