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

## Project layout

```
api/            FastAPI app (LangChain/LangGraph code goes in app/)
  app/
    main.py     endpoints
    config.py   settings from environment variables
    db.py       Postgres helpers
    llm.py      Gemini chat model + embeddings factories
    rag.py      document ingestion, retriever and the RAG answer chain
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

## Roadmap

- [x] 1. Scaffold: docker compose, `/health`, seed data, UI skeleton
- [x] 2. Document ingestion + RAG answers with sources
- [ ] 3. Intent classifier + routed LangGraph graph + Postgres checkpointer (`POST /chat`)
- [ ] 4. Order lookup and owner tools (stock, sales)
- [ ] 5. UI wired to the chat: intent and sources shown per answer
- [ ] 6. Tests + architecture notes

Later: human-in-the-loop approval for refunds, long-term memory, streaming, LangSmith tracing.
