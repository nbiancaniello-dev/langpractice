from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app import db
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
