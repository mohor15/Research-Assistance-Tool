"""HTTP API for the React frontend, against a temporary database."""

import pytest
from fastapi.testclient import TestClient

from research_assistant.api import server as api_module
from research_assistant.models.digest import DigestType

from tests.storage.conftest import make_digest
from tests.ui.test_current_user_dashboard import _run, _seed_event

HEADERS = {"X-Requested-With": "test"}
PASSWORD = "test-password"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("APP_LOGIN_PASSWORD", PASSWORD)
    return TestClient(api_module.create_app())


def _login(client):
    return client.post("/api/login", json={"username": "admin", "password": PASSWORD}, headers=HEADERS)


def _seed():
    service = api_module.get_service()
    _seed_event(service, event_id="ev1")
    service.persist_pipeline_result(digest=make_digest("dg1", event_ids=["ev1"], digest_type=DigestType.CURRENT))
    service.persist_run(_run("cur1", digest_id="dg1"))


@pytest.mark.parametrize("path", [
    "/api/current", "/api/newsletter", "/api/dashboard", "/api/admin/current", "/api/themes",
    "/api/email/settings", "/api/events/ev1", "/api/newsletter/pdf",
])
def test_data_routes_require_login(client, path):
    assert client.get(path).status_code == 401


def test_wrong_password_is_rejected(client):
    response = client.post("/api/login", json={"username": "admin", "password": "nope"}, headers=HEADERS)
    assert response.status_code == 401


def test_writes_without_the_request_header_are_rejected(client):
    assert client.post("/api/login", json={"username": "admin", "password": PASSWORD}).status_code == 403


def test_foreign_host_is_rejected(client):
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400


def test_logout_ends_the_session(client):
    _login(client)
    assert client.get("/api/current").status_code == 200
    client.post("/api/logout", headers=HEADERS)
    assert client.get("/api/current").status_code == 401


@pytest.mark.parametrize("path", [
    "/api/current", "/api/dashboard", "/api/digest/morning", "/api/digest/evening", "/api/startups",
    "/api/entities/peers", "/api/entities/ai-providers", "/api/entities/analysts", "/api/themes",
    "/api/admin/current", "/api/explorer/runs", "/api/explorer/runs/cur1", "/api/events/ev1",
    "/api/explorer/articles/art-ev1", "/api/email/settings",
])
def test_every_page_loads_with_data(client, path):
    _login(client)
    _seed()
    assert client.get(path).status_code == 200


def test_current_card_carries_scores_and_newsletter_flow_works(client):
    _login(client)
    _seed()
    card = client.get("/api/current").json()["view"]["events"][0]
    assert (card["relevance_score"], card["confidence_score"], card["is_selected"]) == (0.85, 0.75, False)

    client.post("/api/newsletter/toggle", json={"id": "ev1"}, headers=HEADERS)
    assert client.get("/api/newsletter").json()["items"][0]["tier"] == "A"
    assert client.post("/api/newsletter/generate", headers=HEADERS).json()["markdown"]
    assert client.get("/api/newsletter/pdf").content.startswith(b"%PDF")


def test_scan_cannot_start_against_an_override_database(client):
    _login(client)
    assert client.post("/api/admin/scan", headers=HEADERS).status_code == 409
