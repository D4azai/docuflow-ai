import asyncio
import json
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.core.settings import Settings
from backend.app.main import create_app
from backend.app.schemas.documents import ReviewRequest
from backend.app.services.supabase import InvalidSession, Session, SupabaseGateway, UpstreamFailure

OWNER = UUID("8e111111-1111-4111-8111-111111111111")
DOC = UUID("9e111111-1111-4111-8111-111111111111")
RESULT = UUID("9e222222-2222-4222-8222-222222222222")
REVIEW = UUID("9e333333-3333-4333-8333-333333333333")
AUTH = {"Authorization": "Bearer test-token"}
PATH = f"/api/v1/documents/{DOC}/reviews"


def settings():
    return Settings(supabase_enabled=True, supabase_url="https://example.supabase.co",
                    supabase_publishable_key="sb_publishable_test",
                    supabase_secret_key="sb_secret_test")


class FakeGateway:
    def __init__(self):
        self.outcome = "ok"
        self.calls = []

    async def authenticate(self, token):
        if token != "test-token":
            raise InvalidSession()
        return Session(OWNER, token)

    async def close(self):
        pass

    async def review_document(self, session, document_id, review):
        self.calls.append((session.user_id, document_id, review))
        if self.outcome == "unavailable":
            raise UpstreamFailure()
        return {"outcome": self.outcome, "review_id": str(REVIEW),
                "document_id": str(document_id),
                "status": "rejected" if review.decision == "reject" else "archived",
                "final_category": None if review.decision == "reject" else review.category or "Email"}

    async def get_document(self, session, document_id):
        return {} if document_id == DOC else None

    async def get_reviews(self, session, document_id):
        return []

    async def list_archive(self, session, category, limit, offset):
        self.calls.append((session.user_id, category, limit, offset))
        return []


@pytest.fixture
def api(monkeypatch):
    fake = FakeGateway()
    monkeypatch.setattr("backend.app.main.SupabaseGateway", lambda _: fake)
    with TestClient(create_app(settings())) as client:
        yield client, fake


@pytest.mark.parametrize("decision,category,status,final", [
    ("approve", None, "archived", "Email"),
    ("correct", "Report", "archived", "Report"),
    ("reject", None, "rejected", None),
])
def test_review_decisions(api, decision, category, status, final):
    client, fake = api
    r = client.post(PATH, headers=AUTH, json={"result_id": str(RESULT),
                    "decision": decision, "category": category})
    assert r.status_code == 200
    assert r.json()["status"] == status and r.json()["final_category"] == final
    assert r.headers["cache-control"] == "no-store"
    assert fake.calls[0][0] == OWNER


def test_review_requires_auth(api):
    client, fake = api
    assert client.post(PATH, json={"result_id": str(RESULT), "decision": "approve"}).status_code == 401
    assert not fake.calls


@pytest.mark.parametrize("payload", [
    {"decision": "correct"},
    {"decision": "approve", "category": "Email"},
    {"decision": "reject", "category": "Report"},
    {"decision": "correct", "category": "Unknown"},
    {"decision": "approve", "owner_id": str(OWNER)},
])
def test_invalid_review_no_write(api, payload):
    client, fake = api
    r = client.post(PATH, headers=AUTH, json={"result_id": str(RESULT), **payload})
    assert r.status_code == 422 and not fake.calls


@pytest.mark.parametrize("outcome,status", [
    ("not_found", 404), ("stale_result", 409), ("conflict", 409),
    ("invalid_decision", 422), ("unavailable", 503),
])
def test_review_errors(api, outcome, status):
    client, fake = api
    fake.outcome = outcome
    r = client.post(PATH, headers=AUTH, json={"result_id": str(RESULT), "decision": "approve"})
    assert r.status_code == status


def test_review_history_and_archive(api):
    client, fake = api
    assert client.get(PATH, headers=AUTH).json() == []
    assert client.get(f"/api/v1/documents/{RESULT}/reviews", headers=AUTH).status_code == 404
    r = client.get("/api/v1/archive?category=Report&limit=5", headers=AUTH)
    assert r.status_code == 200 and r.json() == []
    assert fake.calls == [(OWNER, "Report", 5, 0)]


def test_review_gateway_derives_owner_and_scopes_reads():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"outcome": "ok"} if request.method == "POST" else [])

    async def scenario():
        gateway = SupabaseGateway(settings(), transport=httpx.MockTransport(handler))
        session = Session(OWNER, "test-token")
        try:
            await gateway.review_document(session, DOC,
                ReviewRequest(result_id=RESULT, decision="approve"))
            await gateway.get_reviews(session, DOC)
            await gateway.list_archive(session, "Report", 10, 0)
        finally:
            await gateway.close()

    asyncio.run(scenario())
    assert json.loads(calls[0].content)["p_owner_id"] == str(OWNER)
    assert calls[0].headers["apikey"] == "sb_secret_test"
    assert "authorization" not in calls[0].headers
    for r in calls[1:]:
        assert r.headers["authorization"] == "Bearer test-token"
        assert r.headers["apikey"] == "sb_publishable_test"
    assert calls[2].url.params["owner_id"] == f"eq.{OWNER}"
    assert calls[2].url.params["status"] == "eq.archived"
    assert calls[2].url.params["final_category"] == "eq.Report"
