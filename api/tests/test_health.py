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
