import pytest
from fastapi.testclient import TestClient

from auramind import api


@pytest.fixture
def client(pipeline):
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipeline
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health_reports_chunks(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"]["auramind"] > 0 and body["chunks"]["medai"] > 0


def test_ask_endpoint(client):
    r = client.post("/ask", json={"profile": "auramind", "question": "Qual o horário núcleo?"})
    assert r.status_code == 200
    body = r.json()
    assert "10h às 16h" in body["answer"]
    assert body["sources"][0]["source"] == "politica-home-office.md"


def test_add_document_then_ask(client):
    r = client.post(
        "/documents",
        json={
            "profile": "auramind",
            "source": "vpn.md",
            "text": "A VPN corporativa usa o app Zeta.",
        },
    )
    assert r.status_code == 201 and r.json()["chunks"] == 1
    body = client.post("/ask", json={"profile": "auramind", "question": "Qual app da VPN?"}).json()
    assert "Zeta" in body["answer"]


def test_unknown_profile_is_404(client):
    r = client.post("/ask", json={"profile": "finance", "question": "Qual o saldo?"})
    assert r.status_code == 404
