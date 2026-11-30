from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app import db, llm, rag
from app.config import get_settings

app = FastAPI(
    title="Asistente de Tienda",
    description="LangChain + LangGraph practice project: a store assistant for owners and customers, powered by Gemini.",
    version="0.1.0",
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
