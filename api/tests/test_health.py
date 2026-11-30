from fastapi.testclient import TestClient

from app import db
from app.main import app

client = TestClient(app)


def test_health_ok(monkeypatch):
    monkeypatch.setattr(db, "check_database", lambda: True)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert "gemini_configured" in body


def test_health_degraded_when_db_down(monkeypatch):
    monkeypatch.setattr(db, "check_database", lambda: False)
    res = client.get("/health")
    assert res.status_code == 503
    assert res.json()["database"] == "unreachable"


def test_lifespan_sets_up_the_postgres_checkpointer():
    """Startup opens the pool and runs PostgresSaver.setup(); shutdown closes the pool."""
    import pytest

    from app import db, main

    if not db.check_database():
        pytest.skip("needs the local Postgres (docker compose up -d db)")
    with TestClient(main.app):
        assert main.app.state.checkpointer is not None
        pool = main.app.state.pool
    assert pool.closed
    assert main.app.state.pool is None
