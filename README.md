# Asistente de Tienda: LangChain + LangGraph + Gemini

A practice project that shows how **LangChain** and **LangGraph** work together, using a small store assistant as the example. The store is fictional: *Almacén La Esquina*, a grocery shop in Buenos Aires. Store owners and customers both chat with the same assistant. A LangGraph graph classifies each message and sends it to the right branch: answers from the store's documents (RAG), order lookup for customers, or stock and sales tools for the owner.

The UI and the seed data are in Spanish. The code and docs are in English.

## Architecture

```
┌────────────┐   /api/*   ┌──────────────────────────────┐        ┌───────────────────────┐
│  web       │ ─────────► │  api (FastAPI)               │ ─────► │  db (Postgres +       │
│  React +   │   nginx    │  LangChain + LangGraph       │        │  pgvector)            │
│  Vite      │   proxy    │  Gemini (chat + embeddings)  │        │  store data, vectors, │
└────────────┘            └──────────────────────────────┘        │  graph checkpoints    │
                                                                  └───────────────────────┘
```

Planned graph:

```
classify_intent ─► route (role + intent)
                    ├─ faq           ─► rag_answer      (both roles)
                    ├─ order_status  ─► order_agent     (customer only)
                    ├─ inventory/sales ─► owner_agent   (owner only)
                    └─ other         ─► fallback
```

The role comes from the request and the routing code enforces it, not the LLM. A customer can never reach the owner's tools.

## Quick start

```bash
cp .env.example .env          # add your GOOGLE_API_KEY
docker compose up --build
```

- UI: http://localhost:8080
- API docs (Swagger): http://localhost:8000/docs
- Health: http://localhost:8000/health

The database schema and seed data load automatically the first time the `db` volume is created. To reset it, run `docker compose down -v`.

## Local development (without Docker for the app)

```bash
docker compose up -d db

cd api
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
uvicorn app.main:app --reload          # http://localhost:8000

cd ../web
npm install
npm run dev                             # http://localhost:5173 (proxies /api to :8000)
```

### UI demo mode (no backend)

To try the UI without the API or a Gemini key, set `VITE_MOCK_API=true`. `sendMessage` then returns canned Spanish answers after a short delay, and the UI shows a "Modo demo" note. The flag is read at build time, so it works for both the dev server and a built bundle:

```bash
cd web
VITE_MOCK_API=true npm run dev          # or: VITE_MOCK_API=true npm run build && npx vite preview
```

In demo mode, open `/?demo` (customer) or `/?demo=dueno` (owner) to start from a sample conversation. Never set the flag in the Docker build.

Chats and their thread ids are saved per role in the browser's `localStorage`, so a reload keeps the conversation. "Nueva conversación" clears the current role's chat and starts a new LangGraph thread.

## Project layout

```
api/            FastAPI app (LangChain/LangGraph code goes in app/)
  app/
    main.py     endpoints
    config.py   settings from environment variables
    db.py       Postgres helpers
    llm.py      Gemini chat model + embeddings factories
    rag.py      document ingestion, retriever and the RAG answer chain
    store_repo.py  read-only SQL for orders, stock and sales
    tools.py    LangChain @tools + CUSTOMER_TOOLS / OWNER_TOOLS
  tests/
web/            React (Vite) UI, served by nginx in Docker
db/init/        schema + seed SQL (products, customers, orders, `ventas` view)
data/docs/      store documents (Markdown) used by the RAG
```

## How RAG works here

The assistant answers store questions (hours, shipping, returns, payments) from the Markdown files in `data/docs/`. The code is in `api/app/rag.py`.

1. **Ingest** (`POST /ingest`). Each file is loaded as a LangChain `Document` with `source` set to its file name (`README.md` is skipped). `MarkdownHeaderTextSplitter` splits it by `#`/`##`/`###` headers and keeps them as metadata (`h1`, `h2`, `h3`), then `RecursiveCharacterTextSplitter` cuts long sections to about 1000 characters. Gemini (`gemini-embedding-001`, 768 dimensions) embeds each chunk, and `PGVector` stores it in Postgres in the `store_docs` collection. Ingesting again drops and rebuilds the collection, so nothing is duplicated.
2. **Retrieve**. The vector store becomes a retriever that returns the 4 chunks closest to the question (cosine distance).
3. **Answer**. An LCEL chain fills a Spanish prompt with the chunks and the question and sends it to the Gemini chat model. The prompt tells the model to answer only from that context and to say so when the answer isn't there. The chain keeps the retrieved chunks, so the response lists their file names as `sources`.

```
question ─► retriever ─► chunks ─► prompt(context, question) ─► Gemini ─► answer
                           └──────────────────────────────────────────► sources
```

After editing the documents, re-index them:

```bash
curl -X POST http://localhost:8000/ingest      # {"documents": 5, "chunks": 19}
```

`POST /ingest` returns 503 if `GOOGLE_API_KEY` is not set. The tests use LangChain's fake embeddings and chat models, so they never call Gemini.

## Seed data

- 22 products across 5 categories. Six are below their minimum stock, so the owner's low-stock tool has something to find.
- 8 customers and 40 orders (Oct–Nov 2026) in every status: `pendiente`, `preparando`, `enviado`, `entregado`, `cancelado`.
- 5 policy documents: store info and hours, shipping and pickup, returns, payment methods, FAQ.

Sample questions:

| Role | Question |
|---|---|
| Cliente | ¿Hasta qué hora abren los sábados? |
| Cliente | ¿Dónde está mi pedido P-1038? Mi email es valentina.diaz@example.com |
| Dueño | ¿Qué productos están por debajo del stock mínimo? |
| Dueño | ¿Cuáles fueron los productos más vendidos este mes? |

## Tools

`api/app/tools.py` wraps the read-only queries in `api/app/store_repo.py` as LangChain `@tool`s. The LLM reads each tool's name, Spanish docstring and argument descriptions, and gets compact JSON back.

| Tool | Arguments | Returns |
|---|---|---|
| `consultar_pedido` | `numero`, `email` | Status, date, delivery method, tracking code, items and total. Only if the email matches the order's customer; otherwise "not found", without saying whether the order exists. |
| `productos_bajo_stock` | none | Products below `stock_minimo`, biggest shortfall first. |
| `productos_mas_vendidos` | `dias=30`, `limite=5` | Best sellers by units, then revenue (from the `ventas` view). |
| `resumen_de_ventas` | `dias=30` | Revenue, order count, average ticket, revenue by category. |

Two explicit lists decide who gets what: `CUSTOMER_TOOLS = [consultar_pedido]` and `OWNER_TOOLS` with the other three. The graph binds a list based on the request's role, so a customer's agent never has the owner tools bound and can't call them, whatever the prompt says. All queries are parameterized, cancelled orders are excluded from sales, and dates use the store's time zone (Buenos Aires).

## Roadmap

- [x] 1. Scaffold: docker compose, `/health`, seed data, UI skeleton
- [x] 2. Document ingestion + RAG answers with sources
- [ ] 3. Intent classifier + routed LangGraph graph + Postgres checkpointer (`POST /chat`)
- [x] 4. Order lookup and owner tools (stock, sales)
- [x] 5. UI wired to the chat: Markdown answers, intent and sources per answer, chats saved per role, demo mode
- [ ] 6. Tests + architecture notes

Later: human-in-the-loop approval for refunds, long-term memory, streaming, LangSmith tracing.
