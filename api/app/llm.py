"""Factories for the real Gemini models.

The rest of the app takes a chat model or an embeddings object as a parameter
(dependency injection), so tests can pass LangChain's fake models instead and
never call the Gemini API. Only these two functions know about Gemini.
"""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.config import Settings, get_settings


class GeminiNotConfiguredError(RuntimeError):
    """Raised when a Gemini model is requested but GOOGLE_API_KEY is not set."""


def _require_api_key(settings: Settings) -> str:
    if not settings.gemini_configured:
        raise GeminiNotConfiguredError(
            "GOOGLE_API_KEY is not set. Add it to your .env file (see .env.example)."
        )
    return settings.google_api_key


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Build the Gemini chat model used for answers.

    Temperature is left unset on purpose: Gemini 3.6 Flash and later use fixed
    sampling and reject custom temperature values.
    """
    settings = settings or get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        google_api_key=_require_api_key(settings),
    )


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Build the Gemini embeddings model used to index and search documents.

    `output_dimensionality` shrinks the vectors (gemini-embedding-001 defaults
    to 3072). The vector store compares them with cosine distance, so the
    smaller vectors do not need to be normalized first.
    """
    settings = settings or get_settings()
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=_require_api_key(settings),
        output_dimensionality=settings.gemini_embedding_dimensions,
    )
