"""Store repo and tools against the real seeded Postgres (read-only queries).

Skipped when the database isn't reachable (`docker compose up -d db`).
"""

import json
from datetime import date

import psycopg
import pytest

from app import db, store_repo
from app.tools import CUSTOMER_TOOLS, OWNER_TOOLS, consultar_pedido

pytestmark = pytest.mark.skipif(not db.check_database(), reason="seeded Postgres not reachable")

REF = date(2026, 11, 30)


def test_get_order_with_matching_email():
    order = store_repo.get_order("P-1038", "valentina.diaz@example.com")
    assert order is not None
    assert order["estado"] == "enviado"
    assert order["metodo_entrega"] == "envio"
    assert order["codigo_seguimiento"]
    assert order["items"]
    assert order["total"] == sum(i["subtotal"] for i in order["items"])


def test_get_order_normalizes_input():
    assert store_repo.get_order(" p-1038 ", "Valentina.Diaz@Example.com") is not None


def test_get_order_wrong_email_reveals_nothing():
    assert store_repo.get_order("P-1038", "lucia.fernandez@example.com") is None
    # Same answer as for an order that doesn't exist at all.
    assert store_repo.get_order("P-9999", "valentina.diaz@example.com") is None


def test_low_stock_known_products():
    rows = store_repo.low_stock()
    assert {r["sku"] for r in rows} == {
        "ALM-002", "ALM-005", "DIE-002", "DIE-005", "LIM-003", "BEB-004"
    }
    shortfalls = [r["faltante"] for r in rows]
    assert shortfalls == sorted(shortfalls, reverse=True)
    assert rows[0]["sku"] == "ALM-005"  # 4 of 12


def test_top_products_fixed_date():
    rows = store_repo.top_products(days=30, limit=5, reference_date=REF)
    assert len(rows) == 5
    assert rows[0]["sku"] == "FRE-003"
    assert rows[0]["unidades"] == 19
    units = [r["unidades"] for r in rows]
    assert units == sorted(units, reverse=True)
    assert all(r["ingresos"] > 0 for r in rows)


def test_sales_summary_fixed_date():
    s = store_repo.sales_summary(days=30, reference_date=REF)
    assert (s["desde"], s["hasta"]) == ("2026-11-01", "2026-11-30")
    assert s["ingresos_totales"] == 457300.0
    assert s["pedidos"] == 19
    assert s["ticket_promedio"] == pytest.approx(457300 / 19, abs=0.01)
    assert sum(s["ingresos_por_categoria"].values()) == pytest.approx(s["ingresos_totales"])


def test_sales_summary_empty_window():
    s = store_repo.sales_summary(days=7, reference_date=date(2020, 1, 31))
    assert s["pedidos"] == 0
    assert s["ingresos_totales"] == 0.0
    assert s["ticket_promedio"] == 0.0
    assert s["ingresos_por_categoria"] == {}


def test_tool_schemas_have_names_and_descriptions():
    for t in CUSTOMER_TOOLS + OWNER_TOOLS:
        assert t.name
        assert t.description
        for arg in t.args.values():
            assert arg.get("description")


def test_customer_and_owner_tools_are_separate():
    assert [t.name for t in CUSTOMER_TOOLS] == ["consultar_pedido"]
    assert not {t.name for t in CUSTOMER_TOOLS} & {t.name for t in OWNER_TOOLS}


def test_consultar_pedido_tool_returns_json():
    ok = json.loads(consultar_pedido.invoke({"numero": "P-1038", "email": "valentina.diaz@example.com"}))
    assert ok["encontrado"] is True and ok["estado"] == "enviado"
    bad = json.loads(consultar_pedido.invoke({"numero": "P-1038", "email": "otra@example.com"}))
    assert bad == {"encontrado": False, "mensaje": bad["mensaje"]}


def test_repo_connections_are_read_only():
    with store_repo._connect() as conn:
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            conn.execute("UPDATE productos SET stock = stock WHERE false")
