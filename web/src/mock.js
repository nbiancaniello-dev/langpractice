/**
 * Dev-only mock of the API, enabled with `VITE_MOCK_API=true`.
 * It lets the UI be demoed without the backend: answers are canned and
 * picked by keyword, after a short delay so the typing indicator shows.
 */

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

// Canned answers mirror the seed data (db/init/02_seed.sql) and data/docs/,
// so the demo shows the same facts the real assistant would find.
const CANNED = [
  {
    match: /horario|abren|cierran|sábado|domingo/i,
    answer: {
      intent: 'faq',
      sources: ['sobre-la-tienda.md'],
      answer:
        'Los **sábados** abrimos de **9:00 a 14:00**. De lunes a viernes, de 8:30 a 20:30. Domingos y feriados el local está cerrado.',
    },
  },
  {
    match: /env[ií]o|caballito|retiro/i,
    answer: {
      intent: 'faq',
      sources: ['envios-y-retiros.md'],
      answer:
        'El envío a **Caballito** cuesta **$2.500**.\n\n- Es **gratis** en compras desde $40.000.\n- Si confirmás el pedido antes de las 14:00, llega en el día.\n- También podés retirarlo por el local sin cargo.',
    },
  },
  {
    match: /pedido|P-\d+/i,
    answer: {
      intent: 'order_status',
      sources: [],
      answer:
        'Tu pedido **P-1038** está **enviado**: ya salió del local con el repartidor.\n\n- 3 × Yogur natural 1 kg ($3.100 c/u)\n- Código de seguimiento: **CA563102056AR**',
    },
  },
  {
    match: /stock|mínimo|faltante/i,
    answer: {
      intent: 'inventory',
      sources: [],
      answer:
        'Hay **6 productos** por debajo del stock mínimo:\n\n| Producto | Stock | Mínimo |\n|---|---:|---:|\n| Arroz largo fino 1 kg | 4 | 12 |\n| Avena arrollada 1 kg | 0 | 8 |\n| Café molido 500 g | 3 | 8 |\n| Papel higiénico x4 | 5 | 10 |\n| Almendras 250 g | 2 | 5 |\n| Jugo de naranja 1 L | 9 | 10 |\n\nLa avena está **sin stock**.',
    },
  },
  {
    match: /vend|ventas|factur/i,
    answer: {
      intent: 'sales',
      sources: [],
      answer:
        'Los más vendidos de noviembre (sin pedidos cancelados):\n\n1. **Yogur natural 1 kg**: 19 unidades ($58.900)\n2. **Harina de almendras 500 g**: 12 unidades ($105.600)\n3. **Avena arrollada 1 kg**: 8 unidades ($19.200)\n4. **Arroz largo fino 1 kg**: 8 unidades ($15.200)\n5. **Granola sin azúcar 500 g**: 7 unidades ($37.800)',
    },
  },
  {
    match: /devoluci|cambio|fresco/i,
    answer: {
      intent: 'faq',
      sources: ['cambios-y-devoluciones.md'],
      answer:
        'Para los **productos frescos** (lácteos, quesos, fiambres) solo aceptamos reclamos dentro de las **24 horas**, y únicamente si el producto llegó en mal estado o vencido.',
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
