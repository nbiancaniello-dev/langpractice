"""LangChain tools for the store assistant.

Concept shown here: the `@tool` decorator turns a plain Python function into a
tool an LLM can call. LangChain builds the tool's JSON schema from the function
name, its docstring and the type hints (with `Annotated[..., Field(...)]` for
per-argument descriptions). The LLM only sees that schema, so the docstrings
and descriptions are written in Spanish, the language the model works in.

Access control lives in code, not in the prompt. There are two explicit lists:

- `CUSTOMER_TOOLS`: what a customer's agent may bind. Only order lookup, and it
  requires the order number AND the email of the order's customer.
- `OWNER_TOOLS`: read-only inventory and sales tools for the store owner.

The graph picks the list from the request's role. A customer agent must never be
given `OWNER_TOOLS` (or any tool not in `CUSTOMER_TOOLS`): if a tool isn't bound
to the model, no prompt injection can make the model call it.

Tools return compact JSON strings (Spanish keys, non-ASCII kept) so the model
can quote figures without guessing.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Annotated, Any
from zoneinfo import ZoneInfo

from langchain_core.tools import tool
from pydantic import Field

from app import store_repo
from app.config import get_settings


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def reference_date() -> date | None:
    """The pinned "today" (STORE_REFERENCE_DATE), or None to use the real date."""
    return get_settings().store_reference_date


def store_today() -> date:
    """What the owner's tools consider "today", in the store's time zone."""
    return reference_date() or datetime.now(ZoneInfo(store_repo.STORE_TZ)).date()


@tool
def consultar_pedido(
    numero: Annotated[str, Field(description="Número de pedido, por ejemplo 'P-1038'.")],
    email: Annotated[str, Field(description="Email del cliente que hizo el pedido.")],
) -> str:
    """Consulta el estado de un pedido: estado, fecha, forma de entrega, código de
    seguimiento, productos con cantidades y precios, y total.

    Necesita el número de pedido Y el email del cliente. Si alguno de los dos falta,
    pedíselo al cliente antes de usar esta herramienta. Si no hay coincidencia,
    no se informa si el pedido existe o no.
    """
    order = store_repo.get_order(numero, email)
    if order is None:
        return _json(
            {
                "encontrado": False,
                "mensaje": "No encontramos un pedido con ese número para ese email. "
                "Revisá que los datos sean correctos.",
            }
        )
    return _json({"encontrado": True, **order})


@tool
def productos_bajo_stock() -> str:
    """Lista los productos con stock por debajo del stock mínimo, ordenados por
    faltante (de mayor a menor). Incluye SKU, nombre, categoría, stock actual,
    stock mínimo y faltante. Usala para decidir qué reponer.
    """
    rows = store_repo.low_stock()
    return _json({"cantidad": len(rows), "productos": rows})


@tool
def productos_mas_vendidos(
    dias: Annotated[
        int, Field(description="Cantidad de días hacia atrás desde hoy (por defecto 30).", ge=1, le=365)
    ] = 30,
    limite: Annotated[
        int, Field(description="Cuántos productos devolver (por defecto 5).", ge=1, le=50)
    ] = 5,
) -> str:
    """Devuelve los productos más vendidos en los últimos `dias` días, ordenados por
    unidades vendidas y luego por ingresos (en pesos argentinos). No incluye
    pedidos cancelados.
    """
    rows = store_repo.top_products(days=dias, limit=limite, reference_date=reference_date())
    return _json({"dias": dias, "productos": rows})


@tool
def resumen_de_ventas(
    dias: Annotated[
        int, Field(description="Cantidad de días hacia atrás desde hoy (por defecto 30).", ge=1, le=365)
    ] = 30,
) -> str:
    """Resumen de ventas de los últimos `dias` días: ingresos totales (en pesos
    argentinos), cantidad de pedidos, ticket promedio e ingresos por categoría.
    No incluye pedidos cancelados.
    """
    return _json(store_repo.sales_summary(days=dias, reference_date=reference_date()))


# Explicit allow-lists. The graph binds one of these depending on the role.
CUSTOMER_TOOLS = [consultar_pedido]
OWNER_TOOLS = [productos_bajo_stock, productos_mas_vendidos, resumen_de_ventas]
