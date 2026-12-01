"""The store assistant as a LangGraph `StateGraph`.

Concepts shown here:

- **State**: a TypedDict shared by every node. `messages` uses the `add_messages`
  reducer, so nodes *append* to the conversation instead of replacing it.
- **Structured output**: `classify_intent` asks the chat model for a Pydantic
  object (`IntentClassification`) instead of free text.
- **Conditional edges**: `route` is plain Python. It reads the role (from the
  request) and the intent (from the LLM) and picks the next node. The LLM never
  decides who may use which tools.
- **Tool-calling agents**: `order_agent` and `owner_agent` are built with
  LangChain's `create_agent`, each with its own fixed tool list.
- **Checkpointer**: compiled with a checkpointer, the graph saves its state after
  every step under the request's `thread_id`, so a conversation continues
  across requests.

```
START -> classify_intent -> route(role, intent) -> rag_answer | order_agent | owner_agent | fallback -> END
```

The chat model, retriever and checkpointer are parameters of `build_graph`, so
tests pass fakes and an in-memory checkpointer.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from typing import Annotated, Any, Literal, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from app import rag, tracing
from app.tools import CUSTOMER_TOOLS, OWNER_TOOLS, store_today

Role = Literal["cliente", "dueno"]
Intent = Literal["faq", "order_status", "inventory", "sales", "other"]

# How many recent messages the classifier and the agents see.
CLASSIFIER_HISTORY = 6
AGENT_HISTORY = 20


class ChatState(TypedDict, total=False):
    """Graph state, saved by the checkpointer after every node."""

    messages: Annotated[list[AnyMessage], add_messages]
    role: Role
    intent: Intent
    sources: list[str]


# --- classify_intent -----------------------------------------------------------


class IntentClassification(BaseModel):
    """Structured output schema for the classifier."""

    intent: Intent = Field(
        description=(
            "faq: preguntas sobre la tienda (horarios, envíos, devoluciones, medios de pago, ubicación). "
            "order_status: estado o seguimiento de un pedido. "
            "inventory: stock, faltantes o reposición de productos. "
            "sales: ventas, ingresos, productos más vendidos. "
            "other: cualquier otra cosa (saludos, temas ajenos a la tienda)."
        )
    )


CLASSIFIER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Clasificás mensajes que recibe el asistente de Almacén La Esquina, un almacén de barrio en Buenos Aires.
Elegí la intención del ÚLTIMO mensaje del usuario. Usá la conversación previa solo como contexto
(por ejemplo, si el asistente pidió un email y el usuario lo manda, sigue siendo order_status).

Intenciones:
- faq: preguntas sobre la tienda: horarios, envíos y retiros, devoluciones, medios de pago, ubicación, preguntas frecuentes.
- order_status: estado, seguimiento o detalle de un pedido.
- inventory: stock de productos, faltantes, qué hay que reponer.
- sales: ventas, ingresos, ticket promedio, productos más vendidos.
- other: saludos, agradecimientos o cualquier tema que no sea de la tienda.

Conversación previa:
{history}""",
        ),
        ("human", "{message}"),
    ]
)


def _text(message: BaseMessage) -> str:
    """Plain text of a message (Gemini may return a list of content blocks)."""
    return str(message.text)


def _format_history(messages: list[BaseMessage]) -> str:
    lines = []
    for m in messages:
        who = "Usuario" if isinstance(m, HumanMessage) else "Asistente"
        lines.append(f"{who}: {_text(m)}")
    return "\n".join(lines) or "(sin mensajes previos)"


# --- Routing (plain Python: the role is enforced here, not by the LLM) ----------

# (role, intent) -> node. Anything missing goes to "fallback".
ROUTES: dict[tuple[Role, Intent], str] = {
    ("cliente", "faq"): "rag_answer",
    ("dueno", "faq"): "rag_answer",
    ("cliente", "order_status"): "order_agent",
    ("dueno", "inventory"): "owner_agent",
    ("dueno", "sales"): "owner_agent",
}

NODES = ["rag_answer", "order_agent", "owner_agent", "fallback"]


def route(state: ChatState) -> str:
    """Pick the next node from role + intent. Unknown combinations go to fallback."""
    return ROUTES.get((state.get("role"), state.get("intent")), "fallback")


# Which tools each agent node may bind. Fixed in code; the role decides the node.
AGENT_TOOLS = {"order_agent": CUSTOMER_TOOLS, "owner_agent": OWNER_TOOLS}


# --- Agent prompts ---------------------------------------------------------------

ORDER_AGENT_PROMPT = """Sos el asistente de Almacén La Esquina y ayudás a clientes con el estado de sus pedidos.
Para consultar un pedido necesitás DOS datos: el número de pedido (por ejemplo P-1038) y el email con el que se hizo la compra.
- Si falta alguno de los dos (o los dos), pedíselo al cliente antes de usar la herramienta. No adivines ni inventes datos.
- Usá solamente la herramienta consultar_pedido. Si no encuentra el pedido, decí que no hay un pedido con ese número para ese email
  y pedí que revise los datos. Nunca digas si el pedido existe con otro email.
- Nunca reveles datos de un pedido que no hayas obtenido con la herramienta usando el número y el email que dio el cliente.
- No tenés acceso a stock ni a ventas de la tienda.
Respondé en español rioplatense (usá "vos"), breve y claro. Podés usar listas en Markdown."""

OWNER_AGENT_PROMPT = """Sos el asistente interno de Almacén La Esquina y ayudás al dueño con el stock y las ventas.
Hoy es {today}. Las herramientas calculan los períodos ("últimos N días") hasta esa fecha.
- Usá las herramientas para obtener los datos. No inventes cifras.
- Si te piden "este mes" o "la última semana", elegí la cantidad de días que corresponde.
- Los montos están en pesos argentinos. Mostralos con separador de miles (por ejemplo $457.300).
Respondé en español rioplatense (usá "vos"), breve y claro. Podés usar listas o tablas en Markdown."""


# --- Fallback --------------------------------------------------------------------

CUSTOMER_HELP = (
    "Puedo ayudarte con:\n"
    "- **Preguntas sobre la tienda**: horarios, envíos y retiros, devoluciones y medios de pago.\n"
    "- **El estado de tu pedido**: pasame el número de pedido (por ejemplo P-1038) y el email con el que compraste."
)

OWNER_HELP = (
    "Puedo ayudarte con:\n"
    "- **Stock**: productos por debajo del stock mínimo.\n"
    "- **Ventas**: productos más vendidos y resumen de ventas de un período.\n"
    "- **Preguntas sobre la tienda**: horarios, envíos, devoluciones y medios de pago."
)


def fallback_answer(role: str | None, intent: str | None) -> str:
    """Fixed Spanish answer for anything the router doesn't send elsewhere (no LLM call)."""
    if role == "dueno":
        if intent == "order_status":
            return (
                "Las consultas de pedidos con número y email se hacen desde el chat de clientes.\n\n"
                + OWNER_HELP
            )
        return "Esa consulta no la puedo responder.\n\n" + OWNER_HELP
    if intent in ("inventory", "sales"):
        return (
            "Perdoná, la información de stock y de ventas es solo para el equipo de la tienda.\n\n"
            + CUSTOMER_HELP
        )
    return "Esa consulta no la puedo responder.\n\n" + CUSTOMER_HELP


# --- RAG "not found" detection -----------------------------------------------------

_NOT_FOUND_PATTERNS = [
    r"no tengo (esa |esta )?informacion",
    r"no (la |lo )?encontre",
    r"no (esta|aparece|figura) en los documentos",
    r"no hay informacion",
]


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def says_not_found(answer: str) -> bool:
    """True when the RAG answer says the documents don't have the information."""
    normalized = _normalize(answer)
    return any(re.search(p, normalized) for p in _NOT_FOUND_PATTERNS)


# --- Graph -------------------------------------------------------------------------


def _last_human_text(messages: list[BaseMessage]) -> str:
    return next((_text(m) for m in reversed(messages) if isinstance(m, HumanMessage)), "")


def build_graph(
    chat_model: BaseChatModel,
    retriever: BaseRetriever | Runnable,
    checkpointer: BaseCheckpointSaver | None = None,
    fallback_model: BaseChatModel | None = None,
) -> CompiledStateGraph:
    """Build and compile the store assistant graph.

    `fallback_model` (optional) takes over when a call to `chat_model` fails,
    e.g. when Google answers "503 UNAVAILABLE: high demand" for the main model.
    LangChain offers two ways to do this, and both are used here:
    `Runnable.with_fallbacks()` for plain chains (classifier, RAG answer) and
    `ModelFallbackMiddleware` for agents built with `create_agent`.
    """
    agent_middleware = [ModelFallbackMiddleware(fallback_model)] if fallback_model else []
    answer_model: Runnable = (
        chat_model.with_fallbacks([fallback_model]) if fallback_model else chat_model
    )

    # `create_agent` returns a compiled graph (model <-> tools loop). Each agent
    # gets exactly one tool list; the customer agent can't see the owner's tools.
    order_agent = create_agent(
        chat_model,
        tools=AGENT_TOOLS["order_agent"],
        system_prompt=ORDER_AGENT_PROMPT,
        middleware=agent_middleware,
        name="order_agent",
    )

    def make_owner_agent() -> Runnable:
        # Built per call so the prompt carries the current (or pinned) date.
        prompt = OWNER_AGENT_PROMPT.format(today=store_today().isoformat())
        return create_agent(
            chat_model,
            tools=AGENT_TOOLS["owner_agent"],
            system_prompt=prompt,
            middleware=agent_middleware,
            name="owner_agent",
        )

    def classify_intent(state: ChatState) -> dict[str, Any]:
        # Structured output: the model returns an IntentClassification, not text.
        structured = chat_model.with_structured_output(IntentClassification)
        if fallback_model:
            structured = structured.with_fallbacks(
                [fallback_model.with_structured_output(IntentClassification)]
            )
        classifier = CLASSIFIER_PROMPT | structured
        messages = state["messages"]
        history = messages[:-1][-CLASSIFIER_HISTORY:]
        result = classifier.invoke(
            {"history": _format_history(history), "message": _last_human_text(messages)}
        )
        return {"intent": result.intent}

    def rag_answer(state: ChatState) -> dict[str, Any]:
        result = rag.answer_question(_last_human_text(state["messages"]), answer_model, retriever)
        sources = [] if says_not_found(result["answer"]) else result["sources"]
        return {"messages": [AIMessage(content=result["answer"])], "sources": sources}

    def run_agent(agent: Runnable, state: ChatState) -> dict[str, Any]:
        # The agent works on a copy of the conversation. Only its final answer is
        # added to the graph state; tool calls and results stay inside the agent.
        result = agent.invoke({"messages": state["messages"][-AGENT_HISTORY:]})
        answer = _text(result["messages"][-1])
        return {"messages": [AIMessage(content=answer)], "sources": []}

    def order_agent_node(state: ChatState) -> dict[str, Any]:
        return run_agent(order_agent, state)

    def owner_agent_node(state: ChatState) -> dict[str, Any]:
        return run_agent(make_owner_agent(), state)

    def fallback(state: ChatState) -> dict[str, Any]:
        answer = fallback_answer(state.get("role"), state.get("intent"))
        return {"messages": [AIMessage(content=answer)], "sources": []}

    builder = StateGraph(ChatState)
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("rag_answer", rag_answer)
    builder.add_node("order_agent", order_agent_node)
    builder.add_node("owner_agent", owner_agent_node)
    builder.add_node("fallback", fallback)

    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges("classify_intent", route, NODES)
    for node in NODES:
        builder.add_edge(node, END)

    return builder.compile(checkpointer=checkpointer)


def checkpoint_thread_id(role: Role, thread_id: str) -> str:
    """The checkpointer key for a client's `thread_id`: one namespace per role.

    The thread id comes from the client, so without this a customer could send the
    id of an owner's conversation and have the graph load its history (stock and
    sales answers) into the customer's agents. With the role in the key, a
    customer request can only ever read customer threads.
    """
    return f"{role}:{thread_id}"


def thread_config(role: Role, thread_id: str) -> dict[str, Any]:
    """LangGraph config that selects the conversation for this role and thread."""
    return {"configurable": {"thread_id": checkpoint_thread_id(role, thread_id)}}


def ask(
    graph: CompiledStateGraph,
    thread_id: str,
    role: Role,
    message: str,
    trace_id: uuid.UUID | None = None,
) -> dict[str, Any]:
    """Run one chat turn. Returns {answer, intent, sources} (the API contract).

    `trace_id` becomes the LangSmith run id of the turn (see app/tracing.py).
    """
    config = {
        **thread_config(role, thread_id),
        **tracing.turn_config(role, checkpoint_thread_id(role, thread_id), trace_id),
    }
    state = graph.invoke(
        {"messages": [HumanMessage(content=message)], "role": role},
        config=config,
    )
    return {
        "answer": _text(state["messages"][-1]),
        "intent": state.get("intent", "other"),
        "sources": state.get("sources", []),
    }


def get_graph_mermaid() -> str:
    """Mermaid source of the graph (fake model and retriever: nothing is called)."""
    from langchain_core.language_models import GenericFakeChatModel
    from langchain_core.runnables import RunnableLambda

    graph = build_graph(GenericFakeChatModel(messages=iter([])), RunnableLambda(lambda _q: []))
    return graph.get_graph().draw_mermaid()


if __name__ == "__main__":  # python -m app.graph
    print(get_graph_mermaid())
