"""LangSmith tracing hooks: run metadata, trace ids, startup status and flushing.

No test talks to LangSmith: tracing stays off, and callbacks or monkeypatching
check what *would* be sent.
"""

import logging
import uuid

from fastapi.testclient import TestClient
from langchain_core.callbacks import BaseCallbackHandler

from app import graph, main, tracing
from tests.test_graph import ScriptedChatModel, make_graph

client = TestClient(main.app)


class MetadataRecorder(BaseCallbackHandler):
    """Records the run name, tags and metadata of every chain and chat-model run."""

    def __init__(self):
        self.chains: list[dict] = []
        self.model_calls: list[dict] = []

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        self.chains.append(
            {"name": kwargs.get("name"), "run_id": run_id, "parent": parent_run_id, "tags": tags, "metadata": metadata}
        )

    def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, metadata=None, **kwargs):
        self.model_calls.append({"metadata": metadata or {}})


def test_turn_config():
    trace_id = uuid.uuid4()
    config = tracing.turn_config("cliente", "cliente:abc", trace_id)
    assert config["run_name"] == "chat_turn"
    assert config["run_id"] == trace_id
    assert config["tags"] == ["role:cliente"]
    assert config["metadata"] == {"thread_id": "cliente:abc", "role": "cliente"}
    assert "run_id" not in tracing.turn_config("dueno", "dueno:x")


def test_ask_names_the_turn_and_uses_the_trace_id_as_root_run_id():
    recorder = MetadataRecorder()
    model = ScriptedChatModel(intents=["faq"], replies=["Abrimos de 9 a 14."])
    chat_graph = make_graph(model).with_config(callbacks=[recorder])
    trace_id = uuid.uuid4()

    graph.ask(chat_graph, "t-trace-1", "cliente", "¿Abren los sábados?", trace_id=trace_id)

    root = next(c for c in recorder.chains if c["parent"] is None)
    assert root["run_id"] == trace_id
    assert root["name"] == "chat_turn"
    assert "role:cliente" in root["tags"]


def test_thread_metadata_reaches_every_model_call():
    """LangSmith groups a thread only if `thread_id` is on all runs, child runs included."""
    recorder = MetadataRecorder()
    model = ScriptedChatModel(intents=["inventory"], replies=["Hay 6 productos para reponer."])
    chat_graph = make_graph(model).with_config(callbacks=[recorder])

    graph.ask(chat_graph, "t-trace-2", "dueno", "¿Qué falta reponer?")

    assert recorder.model_calls, "the owner agent should have called the model"
    for call in recorder.model_calls:
        assert call["metadata"]["thread_id"] == "dueno:t-trace-2"
        assert call["metadata"]["role"] == "dueno"


class EchoGraph:
    """Stands in for the compiled graph and records the config it was given."""

    def __init__(self):
        self.config = None

    def invoke(self, state, config=None):
        self.config = config
        return {"messages": [state["messages"][-1]], "intent": "faq", "sources": []}


def _post_chat(provider):
    main.app.dependency_overrides[main.get_graph_provider] = lambda: provider
    try:
        return client.post("/chat", json={"thread_id": "t1", "role": "cliente", "message": "Hola"})
    finally:
        main.app.dependency_overrides.clear()


def test_chat_returns_the_trace_id_it_used():
    fake = EchoGraph()
    res = _post_chat(lambda: fake)
    assert res.status_code == 200
    assert res.headers["X-Trace-Id"] == str(fake.config["run_id"])
    assert fake.config["metadata"]["thread_id"] == "cliente:t1"


def test_errors_carry_the_trace_id_too():
    class Broken:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("boom")

    res = _post_chat(lambda: Broken())
    assert res.status_code == 500
    uuid.UUID(res.headers["X-Trace-Id"])  # a valid id the logs also print


def test_503_from_the_graph_loader_carries_the_trace_id(monkeypatch):
    # No override: the real loader raises 503 because there is no Gemini key.
    monkeypatch.setattr(main.get_settings(), "google_api_key", "")
    res = client.post("/chat", json={"thread_id": "t1", "role": "cliente", "message": "Hola"})
    assert res.status_code == 503
    assert "X-Trace-Id" in res.headers


def test_health_reports_tracing(monkeypatch):
    monkeypatch.setattr(main.db, "check_database", lambda: True)
    monkeypatch.setattr(tracing, "tracing_is_enabled", lambda: False)
    assert client.get("/health").json()["langsmith_tracing"] is False
    monkeypatch.setattr(tracing, "tracing_is_enabled", lambda: True)
    assert client.get("/health").json()["langsmith_tracing"] is True


def test_log_status_warns_without_api_key(monkeypatch, caplog):
    monkeypatch.setattr(tracing, "tracing_is_enabled", lambda: True)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("LANGSMITH_HIDE_INPUTS", "true")
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        tracing.log_status()
    assert "LANGSMITH_API_KEY is empty" in caplog.text
    assert "hiding inputs" in caplog.text


def test_flush_only_when_enabled(monkeypatch):
    calls = []
    monkeypatch.setattr(tracing, "wait_for_all_tracers", lambda: calls.append(1))
    monkeypatch.setattr(tracing, "tracing_is_enabled", lambda: False)
    tracing.flush()
    assert calls == []
    monkeypatch.setattr(tracing, "tracing_is_enabled", lambda: True)
    tracing.flush()
    assert calls == [1]
