import logging
import threading
from contextlib import asynccontextmanager
from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field, StringConstraints

from app import db, graph, llm, rag, tracing
from app.config import get_settings

logger = logging.getLogger("uvicorn.error")


def init_checkpointer(app: FastAPI, timeout: float = 10) -> PostgresSaver | None:
    """Create the LangGraph checkpointer on the app's pool and run its migrations.

    `PostgresSaver.setup()` is idempotent (it runs pending migrations only).
    Returns None (and logs why) if Postgres can't be reached. The lifespan calls
    this at startup, and `/chat` calls it again while it is still None, so the API
    recovers by itself when the database comes up after it.
    """
    pool = getattr(app.state, "pool", None)
    if pool is None:
        return None
    try:
        pool.open(wait=True, timeout=timeout)  # safe to call on an already open pool
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
    except Exception:
        logger.exception("Could not set up the LangGraph checkpointer; /chat will return 503")
        return None
    app.state.checkpointer = checkpointer
    logger.info("LangGraph checkpointer ready (PostgresSaver)")
    return checkpointer


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Own the Postgres pool used by the LangGraph checkpointer for the app's lifetime.

    The pool is opened at startup and closed on shutdown. If the database is
    unreachable the API still starts; /chat answers 503 until it can connect.
    """
    app.state.pool = ConnectionPool(
        conninfo=get_settings().database_url,
        min_size=1,
        max_size=10,
        open=False,
        # Required by PostgresSaver: autocommit for setup(), dict rows for reads.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    app.state.checkpointer = None
    app.state.chat_graph = None
    tracing.log_status()
    init_checkpointer(app)
    try:
        yield
    finally:
        tracing.flush()  # send the LangSmith traces still queued
        app.state.pool.close()
        app.state.pool = None


app = FastAPI(
    title="Asistente de Tienda",
    description="LangChain + LangGraph practice project: a store assistant for owners and customers, powered by Gemini.",
    version="0.1.0",
    lifespan=lifespan,
)

# The React dev server runs on another port; in Docker, nginx proxies /api so CORS is not needed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Health(BaseModel):
    status: str
    database: str
    gemini_configured: bool
    langsmith_tracing: bool


@app.get("/health", response_model=Health)
def health(response: Response) -> Health:
    database_ok = db.check_database()
    if not database_ok:
        response.status_code = 503
    return Health(
        status="ok" if database_ok else "degraded",
        database="ok" if database_ok else "unreachable",
        gemini_configured=get_settings().gemini_configured,
        langsmith_tracing=tracing.tracing_enabled(),
    )


class IngestResult(BaseModel):
    documents: int
    chunks: int


@app.post("/ingest", response_model=IngestResult)
def ingest() -> IngestResult:
    """Re-index the Markdown files in DOCS_DIR into the vector store (replaces the old index)."""
    settings = get_settings()
    if not settings.gemini_configured:
        raise HTTPException(
            status_code=503,
            detail="GOOGLE_API_KEY is not set, so documents can't be embedded. Add it to .env and restart the API.",
        )
    try:
        counts = rag.ingest_documents(settings.docs_dir, llm.get_embeddings(settings), settings.database_url)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        known = llm.describe_gemini_error(exc)
        if known is None:
            raise
        logger.exception("Ingest failed")
        raise HTTPException(status_code=known[0], detail=known[1]) from exc
    return IngestResult(**counts)


# --- Chat ---------------------------------------------------------------------

_graph_lock = threading.Lock()


GraphProvider = Callable[[], CompiledStateGraph]


def load_chat_graph(app: FastAPI) -> CompiledStateGraph:
    """Build the compiled graph once, on first use, and keep it in `app.state`.

    The first call also indexes the documents if the vector collection is empty,
    so `docker compose up` works without a manual `POST /ingest`.
    Raises 503 when Gemini or the checkpointer isn't available.
    """
    settings = get_settings()
    if not settings.gemini_configured:
        raise HTTPException(
            status_code=503,
            detail="El asistente no está configurado: falta GOOGLE_API_KEY. Agregala en .env y reiniciá la API.",
        )
    checkpointer = getattr(app.state, "checkpointer", None)
    if checkpointer is None:
        with _graph_lock:
            checkpointer = getattr(app.state, "checkpointer", None) or init_checkpointer(app, timeout=3)
    if checkpointer is None:
        raise HTTPException(
            status_code=503,
            detail="La base de datos de conversaciones no está disponible. Revisá que Postgres esté corriendo y probá de nuevo.",
        )
    with _graph_lock:
        if getattr(app.state, "chat_graph", None) is None:
            embeddings = llm.get_embeddings(settings)
            logger.info("Preparing the chat graph (indexes the store documents if needed)...")
            indexed = rag.ensure_ingested(settings.docs_dir, embeddings, settings.database_url)
            if indexed:
                logger.info("Indexed store documents on first use: %s", indexed)
            retriever = rag.build_retriever(embeddings, settings.database_url)
            app.state.chat_graph = graph.build_graph(
                llm.get_chat_model(settings),
                retriever,
                checkpointer,
                fallback_model=llm.get_fallback_chat_model(settings),
            )
        return app.state.chat_graph


def get_graph_provider(request: Request) -> GraphProvider:
    """FastAPI dependency: a function that returns the graph.

    It is lazy on purpose: FastAPI resolves dependencies before it reports body
    validation errors, so loading the graph here would turn a 422 into a 503.
    Tests override this dependency with a graph built from fakes.
    """
    return lambda: load_chat_graph(request.app)


class ChatRequest(BaseModel):
    thread_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    role: Literal["cliente", "dueno"]
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class ChatResponse(BaseModel):
    answer: str
    intent: Literal["faq", "order_status", "inventory", "sales", "other"]
    sources: list[str] = Field(default_factory=list)


TRACE_HEADER = "X-Trace-Id"


@app.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    response: Response,
    graph_provider: Annotated[GraphProvider, Depends(get_graph_provider)],
) -> ChatResponse:
    """One chat turn. The conversation is kept per `thread_id` by the checkpointer.

    Every answer, error or not, carries an `X-Trace-Id` header: the LangSmith run id
    of the turn when tracing is on, and the id in the API logs either way.
    """
    trace_id = tracing.new_trace_id()
    trace_header = {TRACE_HEADER: str(trace_id)}
    response.headers.update(trace_header)
    try:
        chat_graph = graph_provider()  # 503 when Gemini or Postgres isn't available
        result = graph.ask(chat_graph, body.thread_id, body.role, body.message, trace_id=trace_id)
    except HTTPException as exc:
        exc.headers = {**(exc.headers or {}), **trace_header}
        raise
    except Exception as exc:
        # Gemini errors (invalid key, quota, timeouts, also while indexing the documents
        # on first use) or a database failure mid-turn.
        # Log the details and give the client a JSON error instead of a bare 500.
        logger.exception(
            "Chat turn failed (trace_id=%s, thread_id=%s, role=%s)", trace_id, body.thread_id, body.role
        )
        known = llm.describe_gemini_error(exc)
        if known:
            status, detail = known
            raise HTTPException(status_code=status, detail=detail, headers=trace_header) from exc
        raise HTTPException(
            status_code=500,
            detail="El asistente tuvo un problema al responder. Probá de nuevo en unos segundos.",
            headers=trace_header,
        ) from exc
    return ChatResponse(**result)
