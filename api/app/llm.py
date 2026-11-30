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
        # The SDK defaults are 6 retries and no timeout, so a quota error or a
        # slow response could keep a request open for minutes.
        timeout=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
    )


def get_fallback_chat_model(settings: Settings | None = None) -> BaseChatModel | None:
    """The backup chat model (GEMINI_FALLBACK_MODEL), or None when it is disabled."""
    settings = settings or get_settings()
    name = settings.gemini_fallback_model.strip()
    if not name or name == settings.gemini_chat_model:
        return None
    return get_chat_model(settings.model_copy(update={"gemini_chat_model": name}))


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
        # httpx client options: seconds before an embedding request gives up.
        client_args={"timeout": settings.gemini_timeout_seconds},
    )


# --- Turning Gemini errors into clear API answers ---------------------------

_QUOTA_MARKERS = ("RESOURCE_EXHAUSTED", "429", "quota")
_AUTH_MARKERS = ("API key not valid", "API_KEY_INVALID", "PERMISSION_DENIED", "UNAUTHENTICATED")
_NOT_FOUND_MARKERS = ("NOT_FOUND", "is not found", "not supported for")
_TIMEOUT_MARKERS = ("timed out", "Timeout", "DEADLINE_EXCEEDED")
_OVERLOADED_MARKERS = ("UNAVAILABLE", "high demand", "overloaded", "503")


def _error_chain(exc: BaseException) -> list[BaseException]:
    chain, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    return chain


def describe_gemini_error(exc: BaseException, settings: Settings | None = None) -> tuple[int, str] | None:
    """Map a Gemini failure to (HTTP status, Spanish message), or None if it isn't one.

    Both the chat model (typed `Model*Error`s) and the embeddings (a generic error
    whose text holds Google's status) are covered, so we look at types and text.
    """
    settings = settings or get_settings()
    chain = _error_chain(exc)
    names = {type(e).__name__ for e in chain}
    text = " ".join(str(e) for e in chain)

    if "ModelRateLimitError" in names or any(m in text for m in _QUOTA_MARKERS):
        return 429, (
            "Gemini rechazó el pedido por límite de uso (cuota). Esperá un minuto y probá de nuevo. "
            "Si sigue pasando, revisá en Google AI Studio que tu clave tenga cuota para el modelo "
            f"'{settings.gemini_chat_model}' o cambiá GEMINI_CHAT_MODEL en .env."
        )
    if names & {"ModelAuthenticationError", "ModelPermissionDeniedError"} or any(m in text for m in _AUTH_MARKERS):
        return 503, "La clave de Gemini no es válida o no tiene permisos. Revisá GOOGLE_API_KEY en .env y reiniciá la API."
    if "ModelNotFoundError" in names or any(m in text for m in _NOT_FOUND_MARKERS):
        return 503, (
            f"Gemini no encontró el modelo '{settings.gemini_chat_model}' o '{settings.gemini_embedding_model}' "
            "para tu clave. Cambiá GEMINI_CHAT_MODEL o GEMINI_EMBEDDING_MODEL en .env."
        )
    if any(m in text for m in _OVERLOADED_MARKERS):
        return 503, (
            "Gemini está con mucha demanda en este momento y no pudo responder. "
            "Probá de nuevo en unos segundos. Si sigue pasando, cambiá GEMINI_CHAT_MODEL "
            "o GEMINI_FALLBACK_MODEL en .env."
        )
    if "ModelTimeoutError" in names or any(m in text for m in _TIMEOUT_MARKERS):
        return 504, "Gemini tardó demasiado en responder. Probá de nuevo en unos segundos."
    return None
