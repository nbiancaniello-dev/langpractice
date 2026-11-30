"""Read-only data access for the store tools.

Plain SQL with psycopg, no LangChain here: the tools in `app.tools` wrap these
functions, and keeping them separate makes them easy to test on their own.

Rules followed in this module:
- Every query is parameterized (`%s` placeholders). SQL is never built by
  string formatting with user input.
- Nothing here writes to the database, and the connections are opened read-only.
- Dates are computed in the store's time zone (Buenos Aires), so "a day" means
  the same thing to the owner and to the `ventas` view.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import psycopg
from psycopg.rows import dict_row

from app.config import get_settings

STORE_TZ = "America/Argentina/Buenos_Aires"


def _connect() -> psycopg.Connection:
    conn = psycopg.connect(get_settings().database_url, row_factory=dict_row, connect_timeout=5)
    # Defense in depth: every transaction on this connection is READ ONLY, so even a
    # buggy query here could not change the store's data.
    conn.read_only = True
    # Session time zone drives `fecha::date` inside the `ventas` view.
    conn.execute("SELECT set_config('TimeZone', %s, false)", (STORE_TZ,))
    return conn


def _today() -> date:
    return datetime.now(ZoneInfo(STORE_TZ)).date()


def _window(days: int, reference_date: date | None) -> tuple[date, date]:
    """Inclusive date range of `days` days ending on the reference date."""
    if days < 1:
        raise ValueError("days must be >= 1")
    end = reference_date or _today()
    return end - timedelta(days=days - 1), end


def _money(value: Any) -> float:
    return float(Decimal(value or 0).quantize(Decimal("0.01")))


def get_order(numero: str, email: str) -> dict[str, Any] | None:
    """Return an order only if `email` belongs to the order's customer.

    Returns None both when the order doesn't exist and when the email doesn't
    match, so a caller can't tell the two cases apart.
    """
    numero = numero.strip().upper()
    email = email.strip().lower()
    with _connect() as conn:
        order = conn.execute(
            """
            SELECT p.id, p.numero, p.estado, p.fecha, p.metodo_entrega,
                   p.codigo_seguimiento
            FROM pedidos p
            JOIN clientes c ON c.id = p.cliente_id
            WHERE p.numero = %s AND lower(c.email) = %s
            """,
            (numero, email),
        ).fetchone()
        if order is None:
            return None
        items = conn.execute(
            """
            SELECT pr.nombre AS producto, i.cantidad, i.precio_unitario,
                   i.cantidad * i.precio_unitario AS subtotal
            FROM pedido_items i
            JOIN productos pr ON pr.id = i.producto_id
            WHERE i.pedido_id = %s
            ORDER BY pr.nombre
            """,
            (order["id"],),
        ).fetchall()

    return {
        "numero": order["numero"],
        "estado": order["estado"],
        "fecha": order["fecha"].date().isoformat(),
        "metodo_entrega": order["metodo_entrega"],
        "codigo_seguimiento": order["codigo_seguimiento"],
        "items": [
            {
                "producto": i["producto"],
                "cantidad": i["cantidad"],
                "precio_unitario": _money(i["precio_unitario"]),
                "subtotal": _money(i["subtotal"]),
            }
            for i in items
        ],
        "total": _money(sum((i["subtotal"] for i in items), Decimal(0))),
    }


def low_stock() -> list[dict[str, Any]]:
    """Products below their minimum stock, biggest shortfall first."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT sku, nombre, categoria, stock, stock_minimo,
                   stock_minimo - stock AS faltante
            FROM productos
            WHERE stock < stock_minimo
            ORDER BY faltante DESC, nombre
            """
        ).fetchall()
    return [dict(r) for r in rows]


def top_products(
    days: int = 30, limit: int = 5, reference_date: date | None = None
) -> list[dict[str, Any]]:
    """Best-selling products by units (then revenue) in the last `days` days."""
    start, end = _window(days, reference_date)
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT sku, producto, categoria,
                   SUM(cantidad) AS unidades, SUM(total) AS ingresos
            FROM ventas
            WHERE dia BETWEEN %s AND %s
            GROUP BY sku, producto, categoria
            ORDER BY unidades DESC, ingresos DESC, producto
            LIMIT %s
            """,
            (start, end, limit),
        ).fetchall()
    return [
        {**r, "unidades": int(r["unidades"]), "ingresos": _money(r["ingresos"])} for r in rows
    ]


def sales_summary(days: int = 30, reference_date: date | None = None) -> dict[str, Any]:
    """Revenue, order count, average ticket and revenue by category.

    Cancelled orders are excluded (the `ventas` view already drops them).
    """
    start, end = _window(days, reference_date)
    with _connect() as conn:
        totals = conn.execute(
            """
            SELECT COALESCE(SUM(i.cantidad * i.precio_unitario), 0) AS ingresos,
                   COUNT(DISTINCT p.id) AS pedidos
            FROM pedidos p
            JOIN pedido_items i ON i.pedido_id = p.id
            WHERE p.estado <> 'cancelado'
              AND p.fecha::date BETWEEN %s AND %s
            """,
            (start, end),
        ).fetchone()
        by_category = conn.execute(
            """
            SELECT categoria, SUM(total) AS ingresos
            FROM ventas
            WHERE dia BETWEEN %s AND %s
            GROUP BY categoria
            ORDER BY ingresos DESC
            """,
            (start, end),
        ).fetchall()

    revenue = _money(totals["ingresos"])
    orders = int(totals["pedidos"])
    return {
        "desde": start.isoformat(),
        "hasta": end.isoformat(),
        "ingresos_totales": revenue,
        "pedidos": orders,
        "ticket_promedio": _money(Decimal(str(revenue)) / orders) if orders else 0.0,
        "ingresos_por_categoria": {r["categoria"]: _money(r["ingresos"]) for r in by_category},
    }
