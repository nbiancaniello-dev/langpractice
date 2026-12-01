# Asistente de Tienda: LangChain + LangGraph + Gemini

[![CI](https://github.com/nbiancaniello-dev/langpractice/actions/workflows/ci.yml/badge.svg)](https://github.com/nbiancaniello-dev/langpractice/actions/workflows/ci.yml)

A small, runnable project that shows how **LangChain** and **LangGraph** fit together. It is a chat assistant for a fictional grocery shop in Buenos Aires, *Almacén La Esquina*. Customers ask about store hours, shipping and their orders; the owner asks about stock and sales. One LangGraph graph classifies every message and routes it, by role and intent, to RAG over the store's documents, a customer order agent, an owner agent with read-only SQL tools, or a fixed refusal.

It runs with one `docker compose up` (FastAPI + React + Postgres/pgvector) and uses Google Gemini as the LLM. The UI and the seed data are in Spanish; the code and docs are in English.

| Customer (`cliente`) | Owner (`dueno`) |
|---|---|
| ![Customer chat: store hours and shipping answered from the documents, with sources](docs/screenshot-cliente.png) | ![Owner chat: low-stock table and best sellers from the SQL tools](docs/screenshot-dueno.png) |

*Screenshots from the UI's demo mode (canned answers, see [UI demo mode](#ui-demo-mode-no-backend)).*

## Features

- **Two roles, one assistant.** The role comes with each request and the graph's routing code enforces it: a customer never reaches the owner's tools or data.
- **RAG with sources.** Answers about hours, shipping, returns and payments come from Markdown documents stored in pgvector, and each answer lists the files it used.
- **Order lookup** that needs the order number *and* the customer's email, and never says whether an order exists under another email.
- **Owner tools** over SQL: products below minimum stock, best sellers, sales summary. Read-only and parameterized.
- **Conversation memory** per thread, saved in Postgres by a LangGraph checkpointer, so a follow-up like "mi email es ..." continues the previous turn.
- **Chat UI** (React): Markdown answers with tables, the detected intent and the sources under each answer, one saved chat per role, and a demo mode that needs no backend.
- **Tracing with LangSmith (optional).** Two environment variables send every turn to LangSmith: graph nodes, prompts, tool calls, latency and tokens, grouped by conversation. Every chat response carries an `X-Trace-Id`, and the UI shows it under errors.
- **Tests without an API key**: every LLM and embedding call in the test suite uses fakes. CI runs them on every push.

## What this demonstrates

| LangChain concept | Where |
|---|---|
| Chat model and embeddings factories (Gemini), injected everywhere so tests use fakes | [`api/app/llm.py`](api/app/llm.py) |
| `Document`, `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` | [`api/app/rag.py`](api/app/rag.py) (`load_documents`, `split_documents`) |
| Vector store (`PGVector`) and retriever (`as_retriever`) | [`api/app/rag.py`](api/app/rag.py) (`get_vector_store`, `build_retriever`) |
| LCEL: `ChatPromptTemplate \| model \| StrOutputParser`, `RunnablePassthrough.assign` | [`api/app/rag.py`](api/app/rag.py) (`build_answer_chain`) |
| Tools with `@tool`, schemas from type hints and docstrings | [`api/app/tools.py`](api/app/tools.py) |
| Structured output (`with_structured_output` + Pydantic) | [`api/app/graph.py`](api/app/graph.py) (`IntentClassification`, `classify_intent`) |
| Model fallbacks (`with_fallbacks`, `ModelFallbackMiddleware`) | [`api/app/graph.py`](api/app/graph.py) (`build_graph`), [`api/app/llm.py`](api/app/llm.py) |
| Tool-calling agents (`create_agent`) with a fixed tool list each | [`api/app/graph.py`](api/app/graph.py) (`build_graph`) |
| Fake chat models and embeddings for tests | [`api/tests/test_graph.py`](api/tests/test_graph.py) (`ScriptedChatModel`), [`api/tests/test_rag.py`](api/tests/test_rag.py) |

| LangGraph concept | Where |
|---|---|
| `StateGraph` with a `TypedDict` state and the `add_messages` reducer | [`api/app/graph.py`](api/app/graph.py) (`ChatState`) |
| Nodes and conditional edges (routing in plain Python on role + intent) | [`api/app/graph.py`](api/app/graph.py) (`ROUTES`, `route`) |
| An agent (itself a compiled graph) used inside a node, keeping tool calls out of the parent state | [`api/app/graph.py`](api/app/graph.py) (`run_agent`) |
| Checkpointer (`PostgresSaver`) and `thread_id` for conversation memory | [`api/app/main.py`](api/app/main.py) (`lifespan`, `init_checkpointer`), [`api/app/graph.py`](api/app/graph.py) (`thread_config`) |
| `InMemorySaver` for tests | [`api/tests/test_graph.py`](api/tests/test_graph.py) |
| Drawing the graph (`get_graph().draw_mermaid()`) | [`api/app/graph.py`](api/app/graph.py) (`python -m app.graph`) |

| LangSmith concept | Where |
|---|---|
| Automatic tracing of LangChain/LangGraph runs from env vars | [`.env.example`](.env.example) |
| Run name, tags and `thread_id` metadata per turn (Threads view) | [`api/app/tracing.py`](api/app/tracing.py) (`turn_config`), [`api/app/graph.py`](api/app/graph.py) (`ask`) |
| Own run id per turn returned as `X-Trace-Id` | [`api/app/main.py`](api/app/main.py) (`chat`) |
| `@traceable` for code outside LangChain (document indexing) | [`api/app/rag.py`](api/app/rag.py) (`ingest_documents`) |
| Flushing queued traces on shutdown (`wait_for_all_tracers`) | [`api/app/tracing.py`](api/app/tracing.py) (`flush`) |

## Architecture

> **Deeper docs:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has UML diagrams (component, deployment, class, state machine, sequence, activity, ER). [docs/TECH-STACK.md](docs/TECH-STACK.md) explains why LangChain, LangGraph and the rest were chosen, LangSmith, how this compares with Google ADK, and likely interview questions.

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

You need Docker (Docker Desktop on Mac or Windows) and a Gemini API key.

1. **Get a Gemini API key.** Open [Google AI Studio](https://aistudio.google.com/), sign in with a Google account and click **Get API key** (then **Create API key**). The free tier is enough for this project.
2. **Put it in `.env` at the repo root:**

   ```bash
   cp .env.example .env
   # edit .env and set GOOGLE_API_KEY=your-key
   ```

3. **Start everything:**

   ```bash
   docker compose up --build
   ```

That's all: the first chat message indexes the store documents if the vector store is empty, so there is no manual ingest step. Without a key (or without a `.env` file) the app still starts, and `POST /chat` answers 503 (the UI shows a "missing key" message). After adding the key later, run `docker compose up -d api` so the API picks it up.

- UI: http://localhost:8080
- API docs (Swagger): http://localhost:8000/docs
- Health: http://localhost:8000/health

The database schema and seed data load automatically the first time the `db` volume is created. To reset it, run `docker compose down -v`.

### Smoke test

With the stack running and a key in `.env`, check the whole flow from a terminal (needs only bash and curl; on Windows use Git Bash or WSL):

```bash
scripts/smoke_test.sh
# or through the web container's nginx proxy:
API_URL=http://localhost:8080/api scripts/smoke_test.sh
```

It calls `/health`, then asks: a customer FAQ, a customer order lookup (P-1038 with valentina.diaz@example.com), a customer stock question (must be refused), an owner low-stock question, and a two-turn conversation on one `thread_id` (order number first, email second) to check memory. It prints each answer with its intent and a PASS/FAIL hint. Answers come from Gemini, so the hints are keyword checks: read the answers too. Without a key it stops at the first 503 and tells you what to fix.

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
    tracing.py  LangSmith run names, thread metadata, trace ids, flush
  tests/
web/            React (Vite) UI, served by nginx in Docker
db/init/        schema + seed SQL (products, customers, orders, `ventas` view)
data/docs/      store documents (Markdown) used by the RAG
scripts/        smoke_test.sh (end-to-end check against a running stack)
docs/           architecture (UML), tech-stack rationale, screenshots
.github/        CI workflow (pytest, web lint + build, docker compose build)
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

**Memory.** The graph is compiled with a `PostgresSaver` checkpointer (`langgraph-checkpoint-postgres`) on the app database. The FastAPI lifespan opens a `psycopg_pool.ConnectionPool`, runs `checkpointer.setup()` (creates or migrates the checkpoint tables) and closes the pool on shutdown. If Postgres isn't reachable at startup, the next `POST /chat` tries the setup again. Each request runs with `{"configurable": {"thread_id": "<role>:<thread_id>"}}`, so the same `thread_id` continues a conversation and a new one starts fresh. The role is part of the checkpoint key on purpose: a customer who sends the `thread_id` of an owner's conversation gets a new, empty customer thread, never the owner's history. The UI keeps one random thread id per role.

**`POST /chat`**

```bash
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"thread_id": "demo-1", "role": "cliente", "message": "¿Hasta qué hora abren los sábados?"}'
# {"answer": "...", "intent": "faq", "sources": ["sobre-la-tienda.md"]}
```

- `role` must be `cliente` or `dueno`; `message` is 1 to 2000 characters. Anything else is a 422.
- 503 when `GOOGLE_API_KEY` is not set or the checkpoint database can't be reached. `detail` says which, in Spanish, and the UI shows it.
- 500 with a JSON `detail` when the turn itself fails (for example Gemini rejects the key or a quota is exceeded). The API log has the traceback.

**Gemini timeouts and fallback.** Each Gemini call gives up after `GEMINI_TIMEOUT_SECONDS` (25) with at most `GEMINI_MAX_RETRIES` (2) attempts, so a busy model fails fast instead of hanging. If the main model (`GEMINI_CHAT_MODEL`) fails, for example with "503 UNAVAILABLE: high demand", the graph retries the same step with `GEMINI_FALLBACK_MODEL` (`gemini-3.5-flash-lite`). Quota, invalid key, unknown model and timeout errors reach the UI as clear Spanish messages (429/503/504).

**`STORE_REFERENCE_DATE`.** The seed orders end on 2026-11-30. `.env.example` pins "today" to that date so "best sellers of the last 30 days" has data in a demo. Leave it empty to use the real date.

**Tests.** `api/tests/test_graph.py` uses a scripted fake chat model (it supports `bind_tools` and structured output, and records which tools each agent binds), a fake retriever and LangGraph's `InMemorySaver`. It checks every role × intent route, that the customer agent never gets owner tools, that a customer can't load an owner's thread, the RAG "not found" case, per-thread memory and the `/chat` contract with its 422/503/500 errors. `api/tests/test_store_tools.py` and `api/tests/test_rag.py` run against the seeded Postgres (skipped if it isn't running).

**CI.** `.github/workflows/ci.yml` runs on every push and pull request: `api` (Python 3.12, a `pgvector/pgvector:pg17` service loaded with `db/init/*.sql`, then `pytest`; no Gemini key needed), `web` (`npm ci`, `oxlint`, `npm run build`) and `docker` (`docker compose build`).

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

Two explicit lists decide who gets what: `CUSTOMER_TOOLS = [consultar_pedido]` and `OWNER_TOOLS` with the other three. The graph binds a list based on the request's role, so a customer's agent never has the owner tools bound and can't call them, whatever the prompt says. All queries are fixed and parameterized (the LLM never writes SQL), the connections are opened read-only, cancelled orders are excluded from sales, and dates use the store's time zone (Buenos Aires).

## Tracing with LangSmith

LangSmith shows what happened inside each chat turn: which node ran, the exact prompts, what the classifier returned, every tool call with its arguments and result, retries, errors, latency and token counts. LangChain and LangGraph report to it on their own; the project only adds names, metadata and a trace id.

**Turn it on:**
1. Create a free account at [smith.langchain.com](https://smith.langchain.com), then go to **Settings → API Keys → Create API Key**.
2. In `.env`:
   ```
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=lsv2_...
   LANGSMITH_PROJECT=langpractice
   ```
   If your LangSmith account is in the EU region, also set `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`.
3. Restart the API: `docker compose up -d api`. The log says `LangSmith tracing is on: project=langpractice …`, and `/health` returns `"langsmith_tracing": true`.

**What you get:**
- **One trace per chat turn**, named `chat_turn`, tagged `role:cliente` or `role:dueno`. Inside it you see `classify_intent`, the chosen node, and the agent's model and tool calls.
- **Threads.** Every run carries `thread_id` metadata (`<role>:<thread_id>`), so the **Threads** tab shows whole conversations, turn by turn.
- **Indexing** of the store documents shows up as its own `ingest_documents` trace.

**Finding the trace of a problem:** every `/chat` response, errors included, has an `X-Trace-Id` header. The UI shows it under error messages (*ID de traza*), and the API log prints it with the traceback (`Chat turn failed (trace_id=…)`). In LangSmith, open the project and filter runs by that ID (it is the run ID of the `chat_turn` root run).

**Privacy:** traces contain the prompts and answers, which here include customer emails and order details. Set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true` to keep only the run tree, timings, metadata and errors. Tracing is off by default.

## Roadmap

- [x] 1. Scaffold: docker compose, `/health`, seed data, UI skeleton
- [x] 2. Document ingestion + RAG answers with sources
- [x] 3. Intent classifier + routed LangGraph graph + Postgres checkpointer (`POST /chat`)
- [x] 4. Order lookup and owner tools (stock, sales)
- [x] 5. UI wired to the chat: Markdown answers, intent and sources per answer, chats saved per role, demo mode
- [x] 6. Independent review, CI, smoke test and docs
- [x] 7. LangSmith tracing (optional, env vars)

## Next ideas

- **Question rewriting for follow-ups in RAG.** The RAG node only sends the last message to the retriever, so "¿y los domingos?" after a question about hours retrieves poorly. A small "condense question" step that rewrites the follow-up with the history would fix it.
- **Human-in-the-loop with `interrupt`.** For example, an owner action such as approving a refund pauses the graph with `interrupt()` and resumes with `Command(resume=...)` after a confirmation in the UI.
- **Streaming.** Stream tokens (`stream_mode="messages"`) to the UI over Server-Sent Events instead of waiting for the full answer.
- **LangSmith evaluations.** Tracing is in; the next step is a dataset of real questions with expected intents and answers, and evaluators run on every change.
- **Real auth instead of the role in the request.** Today the client says whether it is `cliente` or `dueno`. A real deployment would take the role from a login (for example a JWT) and tie customers to their own orders.

## License

[MIT](LICENSE)
