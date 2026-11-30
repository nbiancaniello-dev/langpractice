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

from app import db, graph, llm, rag
from app.config import get_settings

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Open a Postgres pool for the LangGraph checkpointer and create its tables.

    `PostgresSaver.setup()` is idempotent (it runs pending migrations only). If the
    database is unreachable the API still starts; /chat answers 503 until a restart.
    """
    pool = ConnectionPool(
        conninfo=get_settings().database_url,
        min_size=1,
        max_size=10,
        open=False,
        # Required by PostgresSaver: autocommit for setup(), dict rows for reads.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    app.state.checkpointer = None
    app.state.chat_graph = None
    try:
        pool.open(wait=True, timeout=10)
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        app.state.checkpointer = checkpointer
        logger.info("LangGraph checkpointer ready (PostgresSaver)")
    except Exception:
        logger.exception("Could not set up the LangGraph checkpointer; /chat will return 503")
    try:
        yield
    finally:
        pool.close()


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


@app.get("/health", response_model=Health)
def health(response: Response) -> Health:
    database_ok = db.check_database()
    if not database_ok:
        response.status_code = 503
    return Health(
        status="ok" if database_ok else "degraded",
        database="ok" if database_ok else "unreachable",
        gemini_configured=get_settings().gemini_configured,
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
        raise HTTPException(
            status_code=503,
            detail="La base de datos de conversaciones no está disponible. Revisá que Postgres esté corriendo y reiniciá la API.",
        )
    with _graph_lock:
        if getattr(app.state, "chat_graph", None) is None:
            embeddings = llm.get_embeddings(settings)
            indexed = rag.ensure_ingested(settings.docs_dir, embeddings, settings.database_url)
            if indexed:
                logger.info("Indexed store documents on first use: %s", indexed)
            retriever = rag.build_retriever(embeddings, settings.database_url)
            app.state.chat_graph = graph.build_graph(
                llm.get_chat_model(settings), retriever, checkpointer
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


@app.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    graph_provider: Annotated[GraphProvider, Depends(get_graph_provider)],
) -> ChatResponse:
    """One chat turn. The conversation is kept per `thread_id` by the checkpointer."""
    chat_graph = graph_provider()
    return ChatResponse(**graph.ask(chat_graph, body.thread_id, body.role, body.message))
