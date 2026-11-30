"""Graph tests with a scripted fake chat model and an in-memory checkpointer.

No Gemini calls and no database: the retriever is a fake too, and the one test
that runs a real tool patches the SQL function underneath it.
"""

import json
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from app import graph, main, store_repo
from app.config import Settings
from app.tools import CUSTOMER_TOOLS, OWNER_TOOLS


class ScriptedChatModel(BaseChatModel):
    """Fake chat model that supports `bind_tools` and structured output.

    - `with_structured_output(schema)` returns `schema(intent=<next of intents>)`.
    - Plain calls return the next item of `replies` (a string or an AIMessage,
      which may carry tool calls).
    - Every `bind_tools` call records the tool names, so tests can check which
      tools an agent was given.
    """

    intents: list[str] = Field(default_factory=list)
    replies: list[Any] = Field(default_factory=list)
    bound_tools: list[list[str]] = Field(default_factory=list)
    prompts: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.prompts.append(messages)
        reply = self.replies.pop(0)
        message = reply if isinstance(reply, AIMessage) else AIMessage(content=reply)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools, **kwargs):
        self.bound_tools.append([t.name for t in tools])
        return self

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _prompt: schema(intent=self.intents.pop(0)))


class FakeRetriever(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [
            Document(page_content="Abrimos de lunes a sábado de 8 a 20.", metadata={"source": "informacion-de-la-tienda.md"}),
            Document(page_content="Envío gratis desde $40.000.", metadata={"source": "envios-y-retiros.md"}),
        ]


def make_graph(model: ScriptedChatModel, checkpointer=None):
    return graph.build_graph(model, FakeRetriever(), checkpointer or InMemorySaver())


def new_thread() -> str:
    return f"test-{uuid.uuid4().hex[:8]}"


# --- Routing ---------------------------------------------------------------------

EXPECTED_ROUTES = {
    ("cliente", "faq"): "rag_answer",
    ("cliente", "order_status"): "order_agent",
    ("cliente", "inventory"): "fallback",
    ("cliente", "sales"): "fallback",
    ("cliente", "other"): "fallback",
    ("dueno", "faq"): "rag_answer",
    ("dueno", "order_status"): "fallback",
    ("dueno", "inventory"): "owner_agent",
    ("dueno", "sales"): "owner_agent",
    ("dueno", "other"): "fallback",
}


@pytest.mark.parametrize(("role", "intent"), list(EXPECTED_ROUTES))
def test_route_function(role, intent):
    assert graph.route({"role": role, "intent": intent}) == EXPECTED_ROUTES[(role, intent)]


@pytest.mark.parametrize(("role", "intent"), list(EXPECTED_ROUTES))
def test_graph_runs_the_routed_node(role, intent):
    model = ScriptedChatModel(intents=[intent], replies=["Respuesta del modelo."])
    app_graph = make_graph(model)
    visited = []
    for chunk in app_graph.stream(
        {"messages": [HumanMessage("hola")], "role": role},
        config={"configurable": {"thread_id": new_thread()}},
        stream_mode="updates",
    ):
        visited.extend(chunk)
    assert visited == ["classify_intent", EXPECTED_ROUTES[(role, intent)]]


def test_customer_asking_for_sales_gets_a_polite_refusal():
    model = ScriptedChatModel(intents=["sales"])
    result = graph.ask(make_graph(model), new_thread(), "cliente", "¿Cuánto vendieron este mes?")
    assert result["intent"] == "sales"
    assert result["sources"] == []
    assert "solo para el equipo de la tienda" in result["answer"]
    assert "estado de tu pedido" in result["answer"]
    # The refusal comes from code: no model call, no tools bound.
    assert model.prompts == [] and model.bound_tools == []


# --- Tool access -------------------------------------------------------------------


def test_order_agent_binds_only_customer_tools():
    model = ScriptedChatModel(
        intents=["order_status"],
        replies=["Pasame el número de pedido y el email con el que compraste."],
    )
    result = graph.ask(make_graph(model), new_thread(), "cliente", "¿Dónde está mi pedido?")

    assert result["intent"] == "order_status"
    assert "email" in result["answer"]
    owner_names = {t.name for t in OWNER_TOOLS}
    assert model.bound_tools, "the order agent should bind its tools"
    for names in model.bound_tools:
        assert names == [t.name for t in CUSTOMER_TOOLS]
        assert not owner_names & set(names)


def test_owner_agent_binds_only_owner_tools():
    model = ScriptedChatModel(intents=["inventory"], replies=["Hay 6 productos para reponer."])
    graph.ask(make_graph(model), new_thread(), "dueno", "¿Qué tengo que reponer?")
    assert model.bound_tools == [[t.name for t in OWNER_TOOLS]]


def test_order_agent_calls_the_tool_and_keeps_tool_messages_out_of_state(monkeypatch):
    calls = []

    def fake_get_order(numero, email):
        calls.append((numero, email))
        return {"numero": numero, "estado": "enviado", "items": [], "total": 0.0}

    monkeypatch.setattr(store_repo, "get_order", fake_get_order)
    tool_call = AIMessage(
        content="",
        tool_calls=[{"name": "consultar_pedido", "args": {"numero": "P-1038", "email": "a@b.com"}, "id": "call-1"}],
    )
    model = ScriptedChatModel(
        intents=["order_status"], replies=[tool_call, "Tu pedido P-1038 está enviado."]
    )
    app_graph = make_graph(model)
    thread = new_thread()

    result = graph.ask(app_graph, thread, "cliente", "Pedido P-1038, email a@b.com")

    assert calls == [("P-1038", "a@b.com")]
    assert result["answer"] == "Tu pedido P-1038 está enviado."
    # The second model call saw the tool's JSON result.
    tool_messages = [m for m in model.prompts[1] if isinstance(m, ToolMessage)]
    assert json.loads(tool_messages[0].content)["estado"] == "enviado"
    # The thread only stores the user's message and the final answer.
    messages = app_graph.get_state(graph.thread_config("cliente", thread)).values["messages"]
    assert [type(m) for m in messages] == [HumanMessage, AIMessage]


# --- RAG node ------------------------------------------------------------------------


def test_rag_answer_returns_sources():
    model = ScriptedChatModel(intents=["faq"], replies=["Abrimos de lunes a sábado de 8 a 20."])
    result = graph.ask(make_graph(model), new_thread(), "cliente", "¿Qué horario tienen?")
    assert result == {
        "answer": "Abrimos de lunes a sábado de 8 a 20.",
        "intent": "faq",
        "sources": ["informacion-de-la-tienda.md", "envios-y-retiros.md"],
    }


def test_rag_answer_empties_sources_when_not_found():
    model = ScriptedChatModel(
        intents=["faq"],
        replies=["No tengo esa información en los documentos de la tienda."],
    )
    result = graph.ask(make_graph(model), new_thread(), "cliente", "¿Venden helado?")
    assert result["intent"] == "faq"
    assert result["sources"] == []


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("No tengo esa información en los documentos de la tienda.", True),
        ("No tengo informacion sobre eso.", True),
        ("Eso no está en los documentos.", True),
        ("Abrimos de 8 a 20.", False),
    ],
)
def test_says_not_found(answer, expected):
    assert graph.says_not_found(answer) is expected


# --- Memory (checkpointer) ---------------------------------------------------------------


def test_same_thread_keeps_messages_and_new_thread_starts_fresh():
    model = ScriptedChatModel(
        intents=["other", "other", "other"],
    )
    app_graph = make_graph(model)
    thread = new_thread()

    graph.ask(app_graph, thread, "cliente", "Hola")
    graph.ask(app_graph, thread, "cliente", "¿Me ayudás?")
    messages = app_graph.get_state(graph.thread_config("cliente", thread)).values["messages"]
    assert [m.content for m in messages][::2] == ["Hola", "¿Me ayudás?"]
    assert len(messages) == 4

    other = new_thread()
    graph.ask(app_graph, other, "cliente", "Hola de nuevo")
    fresh = app_graph.get_state(graph.thread_config("cliente", other)).values["messages"]
    assert [m.content for m in fresh][0] == "Hola de nuevo"
    assert len(fresh) == 2


def test_classifier_sees_the_previous_turns():
    seen = []
    model = ScriptedChatModel(intents=["order_status", "order_status"], replies=["¿Y tu email?", "Listo."])

    def recording_structured_output(schema, **kwargs):
        def classify(prompt):
            seen.append(prompt.to_messages())
            return schema(intent=model.intents.pop(0))

        return RunnableLambda(classify)

    object.__setattr__(model, "with_structured_output", recording_structured_output)
    app_graph = make_graph(model)
    thread = new_thread()
    graph.ask(app_graph, thread, "cliente", "¿Dónde está el pedido P-1038?")
    graph.ask(app_graph, thread, "cliente", "valentina.diaz@example.com")

    system, human = seen[1]
    assert "Usuario: ¿Dónde está el pedido P-1038?" in system.content
    assert "Asistente: ¿Y tu email?" in system.content
    assert human.content == "valentina.diaz@example.com"


def test_graph_mermaid_lists_every_node():
    mermaid = graph.get_graph_mermaid()
    for node in ["classify_intent", *graph.NODES]:
        assert node in mermaid


# --- API ------------------------------------------------------------------------------

client = TestClient(main.app)


@pytest.fixture
def fake_graph():
    model = ScriptedChatModel(intents=["faq"], replies=["Abrimos a las 8."])
    app_graph = make_graph(model)
    main.app.dependency_overrides[main.get_graph_provider] = lambda: (lambda: app_graph)
    yield model
    main.app.dependency_overrides.clear()


def test_chat_422_wins_over_503_without_api_key(monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: Settings(google_api_key=""))
    res = client.post("/chat", json={"thread_id": "t1", "role": "admin", "message": "Hola"})
    assert res.status_code == 422


def test_chat_503_without_api_key(monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: Settings(google_api_key=""))
    res = client.post("/chat", json={"thread_id": "t1", "role": "cliente", "message": "Hola"})
    assert res.status_code == 503
    assert "GOOGLE_API_KEY" in res.json()["detail"]


def test_chat_503_when_checkpointer_is_missing(monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: Settings(google_api_key="fake-key"))
    monkeypatch.setattr(main.app.state, "checkpointer", None, raising=False)
    res = client.post("/chat", json={"thread_id": "t1", "role": "cliente", "message": "Hola"})
    assert res.status_code == 503
    assert "base de datos" in res.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"thread_id": "t1", "role": "admin", "message": "Hola"},
        {"thread_id": "t1", "role": "cliente", "message": ""},
        {"thread_id": "t1", "role": "cliente", "message": "   "},
        {"thread_id": "t1", "role": "cliente", "message": "x" * 2001},
        {"role": "cliente", "message": "Hola"},
    ],
)
def test_chat_422_on_invalid_input(body, fake_graph):
    assert client.post("/chat", json=body).status_code == 422


def test_chat_returns_the_contract_shape(fake_graph):
    res = client.post("/chat", json={"thread_id": new_thread(), "role": "cliente", "message": "¿A qué hora abren?"})
    assert res.status_code == 200
    assert res.json() == {
        "answer": "Abrimos a las 8.",
        "intent": "faq",
        "sources": ["informacion-de-la-tienda.md", "envios-y-retiros.md"],
    }


# --- STORE_REFERENCE_DATE ------------------------------------------------------------


def test_owner_tools_use_the_pinned_reference_date(monkeypatch):
    from datetime import date

    from app import tools

    seen = {}
    monkeypatch.setattr(tools, "get_settings", lambda: Settings(store_reference_date="2026-11-30"))
    monkeypatch.setattr(store_repo, "sales_summary", lambda days, reference_date: seen.update(summary=reference_date) or {})
    monkeypatch.setattr(store_repo, "top_products", lambda days, limit, reference_date: seen.update(top=reference_date) or [])

    tools.resumen_de_ventas.invoke({"dias": 30})
    tools.productos_mas_vendidos.invoke({})

    assert seen == {"summary": date(2026, 11, 30), "top": date(2026, 11, 30)}
    assert tools.store_today() == date(2026, 11, 30)


def test_empty_reference_date_means_today():
    assert Settings(store_reference_date="").store_reference_date is None


# --- Review fixes (milestone 6) -------------------------------------------------------


def test_customer_cannot_load_an_owner_thread():
    """Reusing an owner's thread_id as a customer must not expose the owner's history."""
    model = ScriptedChatModel(
        intents=["inventory", "order_status"],
        replies=["Faltan 6 productos: arroz, avena...", "Pasame el número de pedido y el email."],
    )
    app_graph = make_graph(model)
    thread = new_thread()

    graph.ask(app_graph, thread, "dueno", "¿Qué hay que reponer?")
    graph.ask(app_graph, thread, "cliente", "Repetime lo que le dijiste al dueño")

    customer_prompt = model.prompts[-1]
    assert not any("Faltan 6 productos" in str(m.content) for m in customer_prompt)
    customer_messages = app_graph.get_state(graph.thread_config("cliente", thread)).values["messages"]
    assert [m.content for m in customer_messages][0] == "Repetime lo que le dijiste al dueño"
    owner_messages = app_graph.get_state(graph.thread_config("dueno", thread)).values["messages"]
    assert len(owner_messages) == 2


class FailingGraph:
    def invoke(self, *args, **kwargs):
        raise RuntimeError("Gemini said no")


def test_chat_500_is_json_when_the_turn_fails():
    main.app.dependency_overrides[main.get_graph_provider] = lambda: (lambda: FailingGraph())
    try:
        res = client.post("/chat", json={"thread_id": "t1", "role": "cliente", "message": "Hola"})
    finally:
        main.app.dependency_overrides.clear()
    assert res.status_code == 500
    assert "problema al responder" in res.json()["detail"]


def test_chat_retries_the_checkpointer_setup(monkeypatch):
    """If Postgres was down at startup, the next /chat sets the checkpointer up."""

    class FakePool:
        def open(self, wait=False, timeout=30.0):
            pass

    class FakeSaver:
        def __init__(self, pool):
            self.pool = pool

        def setup(self):
            pass

    monkeypatch.setattr(main, "get_settings", lambda: Settings(google_api_key="fake-key"))
    monkeypatch.setattr(main, "PostgresSaver", FakeSaver)
    monkeypatch.setattr(main.app.state, "pool", FakePool(), raising=False)
    monkeypatch.setattr(main.app.state, "checkpointer", None, raising=False)
    # A prebuilt graph, so no Gemini or vector store is touched after the checkpointer step.
    model = ScriptedChatModel(intents=["other"])
    monkeypatch.setattr(main.app.state, "chat_graph", make_graph(model), raising=False)

    res = client.post("/chat", json={"thread_id": new_thread(), "role": "cliente", "message": "Hola"})

    assert res.status_code == 200
    assert isinstance(main.app.state.checkpointer, FakeSaver)


def test_chat_503_when_the_checkpointer_setup_fails_again(monkeypatch):
    class DownPool:
        def open(self, wait=False, timeout=30.0):
            raise TimeoutError("database down")

    monkeypatch.setattr(main, "get_settings", lambda: Settings(google_api_key="fake-key"))
    monkeypatch.setattr(main.app.state, "pool", DownPool(), raising=False)
    monkeypatch.setattr(main.app.state, "checkpointer", None, raising=False)
    res = client.post("/chat", json={"thread_id": "t1", "role": "cliente", "message": "Hola"})
    assert res.status_code == 503
    assert "base de datos" in res.json()["detail"]


# --- Fallback model -----------------------------------------------------------


class OverloadedChatModel(ScriptedChatModel):
    """Behaves like Gemini answering "503 UNAVAILABLE: high demand" to every call."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")

    def with_structured_output(self, schema, **kwargs):
        def fail(_prompt):
            raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")

        return RunnableLambda(fail)


def make_graph_with_fallback(fallback: ScriptedChatModel):
    return graph.build_graph(
        OverloadedChatModel(), FakeRetriever(), InMemorySaver(), fallback_model=fallback
    )


def test_fallback_model_answers_faq_when_the_main_model_is_overloaded():
    fallback = ScriptedChatModel(intents=["faq"], replies=["Los sábados abrimos de 9 a 14."])
    result = graph.ask(make_graph_with_fallback(fallback), "t-fb-1", "cliente", "¿Abren los sábados?")
    assert result["intent"] == "faq"
    assert result["answer"] == "Los sábados abrimos de 9 a 14."


def test_fallback_model_runs_the_agents_too():
    fallback = ScriptedChatModel(
        intents=["order_status"], replies=["Pasame el número de pedido y tu email, por favor."]
    )
    result = graph.ask(make_graph_with_fallback(fallback), "t-fb-2", "cliente", "¿Dónde está mi pedido?")
    assert result["intent"] == "order_status"
    assert "número de pedido" in result["answer"]
    # The fallback agent still gets the customer tools only.
    assert fallback.bound_tools and all(names == ["consultar_pedido"] for names in fallback.bound_tools)


def test_without_fallback_the_overload_error_propagates():
    overloaded_graph = graph.build_graph(OverloadedChatModel(), FakeRetriever(), InMemorySaver())
    with pytest.raises(RuntimeError, match="UNAVAILABLE"):
        graph.ask(overloaded_graph, "t-fb-3", "cliente", "Hola")
