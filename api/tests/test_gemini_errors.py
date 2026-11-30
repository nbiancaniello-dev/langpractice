"""Gemini failures become clear, fast API answers instead of a hanging request."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.exceptions import ModelRateLimitError

from app import llm, main
from app.config import Settings

SETTINGS = Settings(google_api_key="test-key")
client = TestClient(main.app)


@pytest.mark.parametrize(
    ("exc", "status", "snippet"),
    [
        (RuntimeError("Error embedding content (RESOURCE_EXHAUSTED): 429 ..."), 429, "cuota"),
        (RuntimeError("400 INVALID_ARGUMENT. API key not valid. Please pass a valid API key."), 503, "clave"),
        (RuntimeError("404 NOT_FOUND. models/gemini-9 is not found for API version v1beta"), 503, "modelo"),
        (RuntimeError("The read operation timed out"), 504, "tardó"),
    ],
)
def test_describe_gemini_error(exc, status, snippet):
    assert llm.describe_gemini_error(exc, SETTINGS)[0] == status
    assert snippet in llm.describe_gemini_error(exc, SETTINGS)[1]


def test_typed_rate_limit_error_is_detected_through_the_cause_chain():
    try:
        try:
            raise ModelRateLimitError("slow down")
        except ModelRateLimitError as inner:
            raise RuntimeError("graph node failed") from inner
    except RuntimeError as outer:
        assert llm.describe_gemini_error(outer, SETTINGS)[0] == 429


def test_unrelated_errors_are_not_classified():
    assert llm.describe_gemini_error(ValueError("boom"), SETTINGS) is None


def test_chat_model_has_a_timeout_and_few_retries():
    model = llm.get_chat_model(SETTINGS)
    assert model.timeout == SETTINGS.gemini_timeout_seconds
    assert model.max_retries == SETTINGS.gemini_max_retries
    # Worst case for a turn (up to 3 Gemini calls) stays under nginx's 180 s proxy timeout.
    assert SETTINGS.gemini_timeout_seconds * SETTINGS.gemini_max_retries * 3 < 180


def test_embeddings_have_a_timeout():
    emb = llm.get_embeddings(SETTINGS)
    assert emb.client_args == {"timeout": SETTINGS.gemini_timeout_seconds}


class QuotaGraph:
    def invoke(self, *args, **kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED. Quota exceeded for metric generate_content_free_tier_requests, limit: 0")


def test_chat_returns_429_with_a_spanish_message_on_quota_errors():
    main.app.dependency_overrides[main.get_graph_provider] = lambda: (lambda: QuotaGraph())
    try:
        res = client.post("/chat", json={"thread_id": "t1", "role": "cliente", "message": "Hola"})
    finally:
        main.app.dependency_overrides.clear()
    assert res.status_code == 429
    assert "GEMINI_CHAT_MODEL" in res.json()["detail"]


def test_overloaded_model_maps_to_503():
    exc = RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
    status, detail = llm.describe_gemini_error(exc, SETTINGS)
    assert status == 503
    assert "demanda" in detail


def test_fallback_model_factory():
    assert llm.get_fallback_chat_model(SETTINGS).model.endswith("gemini-3.5-flash-lite")
    assert llm.get_fallback_chat_model(SETTINGS.model_copy(update={"gemini_fallback_model": ""})) is None
    same = SETTINGS.model_copy(update={"gemini_fallback_model": SETTINGS.gemini_chat_model})
    assert llm.get_fallback_chat_model(same) is None
