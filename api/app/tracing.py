"""LangSmith tracing: switched on and off by environment variables only.

LangChain and LangGraph send a trace for every run on their own when
`LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set (see `.env.example`).
Nothing here is needed for that. This module adds what makes traces useful for
finding a problem:

- `turn_config()` names each chat turn's run `chat_turn` and gives it metadata.
  `thread_id` groups the turns of one conversation in LangSmith's Threads view,
  and `role` makes it easy to filter customer vs owner traffic.
- A trace id per turn (the root run id), returned to the client in the
  `X-Trace-Id` header and written to the logs, so an error in the UI or in the
  logs points straight to its trace.
- `flush()` sends the traces still queued in the background before the API exits.

With tracing off, all of this costs nothing: the metadata is ignored and the
trace id is still useful to match an error in the UI with the API logs.
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any

from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith.utils import tracing_is_enabled

# Same logger as main.py, so these lines show up in `docker compose logs api`.
logger = logging.getLogger("uvicorn.error")

TURN_RUN_NAME = "chat_turn"


def tracing_enabled() -> bool:
    """True when LangSmith tracing is on (LANGSMITH_TRACING=true)."""
    return bool(tracing_is_enabled())


def project_name() -> str:
    return os.getenv("LANGSMITH_PROJECT") or "default"


def new_trace_id() -> uuid.UUID:
    """Id for the root run of one chat turn. LangSmith shows it as the trace's run id."""
    return uuid.uuid4()


def turn_config(role: str, checkpoint_thread_id: str, trace_id: uuid.UUID | None = None) -> dict[str, Any]:
    """Run name, tags and metadata for one chat turn.

    LangChain passes config metadata down to every child run (classifier, agents,
    tools, model calls), which is what LangSmith needs to group a whole thread.
    """
    config: dict[str, Any] = {
        "run_name": TURN_RUN_NAME,
        "tags": [f"role:{role}"],
        "metadata": {"thread_id": checkpoint_thread_id, "role": role},
    }
    if trace_id is not None:
        config["run_id"] = trace_id
    return config


def log_status() -> None:
    """One line at startup saying whether traces are being sent, and where."""
    if not tracing_enabled():
        logger.info("LangSmith tracing is off (set LANGSMITH_TRACING=true to enable it)")
        return
    if not os.getenv("LANGSMITH_API_KEY"):
        logger.warning("LANGSMITH_TRACING=true but LANGSMITH_API_KEY is empty: traces will be rejected")
    hidden = [
        part
        for part, var in (("inputs", "LANGSMITH_HIDE_INPUTS"), ("outputs", "LANGSMITH_HIDE_OUTPUTS"))
        if os.getenv(var, "").lower() == "true"
    ]
    logger.info(
        "LangSmith tracing is on: project=%s endpoint=%s%s",
        project_name(),
        os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
        f" (hiding {' and '.join(hidden)})" if hidden else "",
    )


def flush() -> None:
    """Wait for queued traces to be sent. Called on API shutdown."""
    if tracing_enabled():
        try:
            wait_for_all_tracers()
        except Exception:  # never block shutdown on tracing
            logger.warning("Could not flush LangSmith traces", exc_info=True)
