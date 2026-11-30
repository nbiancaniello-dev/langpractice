/**
 * Dev-only mock of the API, enabled with `VITE_MOCK_API=true`.
 * It lets the UI be demoed without the backend: answers are canned and
 * picked by keyword, after a short delay so the typing indicator shows.
 */

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

const CANNED = [
  {
    match: /horario|abren|cierran|sábado|domingo/i,
    answer: {
      intent: 'faq',
      sources: ['sobre-la-tienda.md'],
      answer:
        'Los **sábados** abrimos de **9 a 14 h**. De lunes a viernes, de 8:30 a 20:30. Los domingos el local está cerrado.',
    },
  },
  {
    match: /env[ií]o|caballito|retiro/i,
    answer: {
      intent: 'faq',
      sources: ['envios-y-retiros.md', 'preguntas-frecuentes.md'],
      answer:
        'El envío a **Caballito** cuesta **$2.500** y llega en el día si pedís antes de las 13 h.\n\n- Compras de más de $40.000: envío gratis.\n- También podés retirar por el local sin cargo.',
    },
  },
  {
    match: /pedido|P-\d+/i,
    answer: {
      intent: 'order_status',
      sources: [],
      answer:
        'Tu pedido **P-1038** está **enviado**. Salió hoy a las 11:20 y debería llegar antes de las 18 h.',
    },
  },
  {
    match: /stock|mínimo|faltante/i,
    answer: {
      intent: 'inventory',
      sources: [],
      answer:
        'Hay **6 productos** por debajo del stock mínimo:\n\n| Producto | Stock | Mínimo |\n|---|---:|---:|\n| Yerba mate 1 kg | 4 | 10 |\n| Dulce de leche 400 g | 3 | 8 |\n| Leche entera 1 L | 6 | 20 |\n| Pan lactal | 2 | 6 |\n| Queso cremoso (kg) | 1 | 3 |\n| Aceite de girasol 1,5 L | 5 | 12 |',
    },
  },
  {
    match: /vend|ventas|factur/i,
    answer: {
      intent: 'sales',
      sources: [],
      answer:
        'Los más vendidos de noviembre:\n\n1. **Yerba mate 1 kg**: 48 unidades\n2. **Leche entera 1 L**: 41 unidades\n3. **Pan lactal**: 33 unidades',
    },
  },
  {
    match: /devoluci|cambio|fresco/i,
    answer: {
      intent: 'faq',
      sources: ['cambios-y-devoluciones.md'],
      answer:
        'Los productos **frescos** se pueden devolver solo si llegaron en mal estado, avisando dentro de las **24 h** de recibidos.',
    },
  },
]

const FALLBACK = {
  intent: 'other',
  sources: [],
  answer:
    'Esto es una respuesta de prueba (modo demo). Probá preguntar por horarios, envíos, un pedido, stock o ventas.',
}

export async function mockGetHealth() {
  await delay(150)
  return { status: 'ok', gemini_configured: true, mock: true }
}

export async function mockSendMessage({ role, message }) {
  await delay(900 + Math.random() * 600)
  const hit = CANNED.find((c) => c.match.test(message))?.answer ?? FALLBACK
  // Mirror the backend rule: customers never get owner answers.
  if (role === 'cliente' && (hit.intent === 'inventory' || hit.intent === 'sales')) {
    return {
      intent: hit.intent,
      sources: [],
      answer: 'Esa información es solo para el dueño de la tienda. ¿Te ayudo con otra cosa?',
    }
  }
  return hit
}

/**
 * Sample conversations used by `?demo` in mock mode, so screenshots and demos
 * can start from a filled chat.
 */
export function demoConversations() {
  const turn = (q) => {
    const hit = CANNED.find((c) => c.match.test(q)).answer
    return [
      { from: 'user', text: q },
      { from: 'bot', text: hit.answer, intent: hit.intent, sources: hit.sources },
    ]
  }
  return {
    cliente: [
      ...turn('¿Hasta qué hora abren los sábados?'),
      ...turn('¿Cuánto cuesta el envío a Caballito?'),
    ],
    dueno: [
      ...turn('¿Qué productos están por debajo del stock mínimo?'),
      ...turn('¿Cuáles fueron los productos más vendidos este mes?'),
    ],
  }
}
