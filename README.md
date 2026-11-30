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

The graph:

```
classify_intent ─► route (role + intent)
                    ├─ faq           ─► rag_answer      (both roles)
                    ├─ order_status  ─► order_agent     (customer only)
                    ├─ inventory/sales ─► owner_agent   (owner only)
                    └─ other         ─► fallback
```

The role comes from the request and the routing code enforces it, not the LLM. A customer can never reach the owner's tools. See [How the graph works](#how-the-graph-works).

## Quick start

```bash
cp .env.example .env          # add your GOOGLE_API_KEY
docker compose up --build
```

That's all: the first chat message indexes the store documents if the vector store is empty, so there is no manual ingest step. Without a key the app still starts, and `POST /chat` answers 503 (the UI shows a "missing key" message).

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
    graph.py    LangGraph StateGraph: classifier, routing, agents, fallback
  tests/
web/            React (Vite) UI, served by nginx in Docker
db/init/        schema + seed SQL (products, customers, orders, `ventas` view)
data/docs/      store documents (Markdown) used by the RAG
```

## How RAG works here

The assistant answers store questions (hours, shipping, returns, payments) from the Markdown files in `data/docs/`. The code is in `api/app/rag.py`.

1. **Ingest** (automatically on the first chat, or `POST /ingest`). Each file is loaded as a LangChain `Document` with `source` set to its file name (`README.md` is skipped). `MarkdownHeaderTextSplitter` splits it by `#`/`##`/`###` headers and keeps them as metadata (`h1`, `h2`, `h3`), then `RecursiveCharacterTextSplitter` cuts long sections to about 1000 characters. Gemini (`gemini-embedding-001`, 768 dimensions) embeds each chunk, and `PGVector` stores it in Postgres in the `store_docs` collection. Ingesting again drops and rebuilds the collection, so nothing is duplicated.
2. **Retrieve**. The vector store becomes a retriever that returns the 4 chunks closest to the question (cosine distance).
3. **Answer**. An LCEL chain fills a Spanish prompt with the chunks and the question and sends it to the Gemini chat model. The prompt tells the model to answer only from that context and to say so when the answer isn't there. The chain keeps the retrieved chunks, so the response lists their file names as `sources`.

```
question ─► retriever ─► chunks ─► prompt(context, question) ─► Gemini ─► answer
                           └──────────────────────────────────────────► sources
```

The API indexes the documents automatically on the first `POST /chat` when the `store_docs` collection is empty (`rag.ensure_ingested`). It does this on first use rather than at startup, so the API boots fast and a missing or invalid key never blocks startup. After editing the documents, re-index them:

```bash
curl -X POST http://localhost:8000/ingest      # {"documents": 5, "chunks": 19}
```

`POST /ingest` returns 503 if `GOOGLE_API_KEY` is not set. The tests use LangChain's fake embeddings and chat models, so they never call Gemini.

## How the graph works

`api/app/graph.py` builds a LangGraph `StateGraph`. Every request runs one turn through it:

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	classify_intent(classify_intent)
	rag_answer(rag_answer)
	order_agent(order_agent)
	owner_agent(owner_agent)
	fallback(fallback)
	__end__([<p>__end__</p>]):::last
	__start__ --> classify_intent;
	classify_intent -.-> fallback;
	classify_intent -.-> order_agent;
	classify_intent -.-> owner_agent;
	classify_intent -.-> rag_answer;
	fallback --> __end__;
	order_agent --> __end__;
	owner_agent --> __end__;
	rag_answer --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

(Generated with `cd api && python -m app.graph`, which calls `graph.get_graph().draw_mermaid()`. Dotted arrows are conditional edges.)

**State.** `messages` (with the `add_messages` reducer, so nodes append), `role` (`cliente` or `dueno`, from the request), `intent` and `sources`.

**Nodes.**

1. `classify_intent`: the chat model with `.with_structured_output(IntentClassification)` returns one of `faq`, `order_status`, `inventory`, `sales`, `other`. It sees the last few messages, so a bare email after "¿Y tu email?" is still `order_status`. The classifier is not told the role.
2. `route`: a plain Python function over **role + intent** (a lookup in `ROUTES`). Combinations that aren't in the table go to `fallback`:

   | Role \ intent | `faq` | `order_status` | `inventory` | `sales` | `other` |
   |---|---|---|---|---|---|
   | `cliente` | `rag_answer` | `order_agent` | `fallback` | `fallback` | `fallback` |
   | `dueno` | `rag_answer` | `fallback` | `owner_agent` | `owner_agent` | `fallback` |

3. `rag_answer`: calls `rag.answer_question` (see [How RAG works here](#how-rag-works-here)). If the answer says the information isn't in the documents, `sources` is returned empty.
4. `order_agent`: a tool-calling agent from LangChain's `create_agent` with `CUSTOMER_TOOLS` only (`consultar_pedido`). Its prompt asks for the order number **and** the email if either is missing, and the tool itself only answers when both match.
5. `owner_agent`: a `create_agent` agent with `OWNER_TOOLS` only (low stock, best sellers, sales summary). Its prompt carries today's date (or `STORE_REFERENCE_DATE`).
6. `fallback`: a fixed Spanish answer, no LLM call. A customer asking about stock or sales gets a polite refusal and a list of what a customer can ask.

The agents run on a copy of the conversation; only their final answer is added to the graph state, so tool calls and raw tool results are not stored in the thread.

**Memory.** The graph is compiled with a `PostgresSaver` checkpointer (`langgraph-checkpoint-postgres`) on the app database. The FastAPI lifespan opens a `psycopg_pool.ConnectionPool`, runs `checkpointer.setup()` (creates or migrates the checkpoint tables) and closes the pool on shutdown. Each request passes `{"configurable": {"thread_id": ...}}`, so the same `thread_id` continues a conversation and a new one starts fresh. The UI keeps one thread id per role.

**`POST /chat`**

```bash
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"thread_id": "demo-1", "role": "cliente", "message": "¿Hasta qué hora abren los sábados?"}'
# {"answer": "...", "intent": "faq", "sources": ["informacion-de-la-tienda.md"]}
```

- `role` must be `cliente` or `dueno`; `message` is 1 to 2000 characters. Anything else is a 422.
- 503 when `GOOGLE_API_KEY` is not set (or the checkpointer could not be set up at startup).

**`STORE_REFERENCE_DATE`.** The seed orders end on 2026-11-30. `.env.example` pins "today" to that date so "best sellers of the last 30 days" has data in a demo. Leave it empty to use the real date.

**Tests.** `api/tests/test_graph.py` uses a scripted fake chat model (it supports `bind_tools` and structured output, and records which tools each agent binds), a fake retriever and LangGraph's `InMemorySaver`. It checks every role × intent route, that the customer agent never gets owner tools, the RAG "not found" case, per-thread memory and the `/chat` contract.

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
- [x] 3. Intent classifier + routed LangGraph graph + Postgres checkpointer (`POST /chat`)
- [x] 4. Order lookup and owner tools (stock, sales)
- [x] 5. UI wired to the chat: Markdown answers, intent and sources per answer, chats saved per role, demo mode
- [ ] 6. Tests + architecture notes

Later: human-in-the-loop approval for refunds, long-term memory, streaming, LangSmith tracing.
