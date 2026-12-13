import asyncio
from io import BytesIO
from uuid import UUID

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.settings import Settings
from backend.app.main import create_app
from backend.app.services.supabase import InvalidSession, SupabaseGateway, UpstreamFailure

OWNER = UUID("8e111111-1111-4111-8111-111111111111")
JOB = UUID("9e111111-1111-4111-8111-111111111111")
DOCUMENT = UUID("9e222222-2222-4222-8222-222222222222")
AUTH = {"Authorization": "Bearer test-token"}


def settings():
    return Settings(supabase_enabled=True, supabase_url="https://example.supabase.co",
                    supabase_publishable_key="sb_publishable_test",
                    supabase_secret_key="sb_secret_test")


def png():
    buf = BytesIO()
    Image.new("L", (40, 60), 255).save(buf, format="PNG")
    return buf.getvalue()


class FakeGateway:
    def __init__(self):
        self.calls = []
        self.rows = []

    async def close(self):
        pass

    async def authenticate(self, token):
        if token != "test-token":
            raise InvalidSession()
        from backend.app.services.supabase import Session
        return Session(OWNER, token)

    async def list_documents(self, session, limit, offset):
        assert session.user_id == OWNER
        return self.rows

    async def get_document(self, session, document_id):
        return next((row for row in self.rows if row["id"] == str(document_id)), None)

    async def get_results(self, session, document_id):
        return []

    async def reserve_document(self, session, document_id, name, media, size, digest):
        assert session.user_id == OWNER
        self.calls.append("reserve")
        self.rows.append({"id": str(document_id), "original_name": name,
                          "media_type": media, "size_bytes": size, "sha256": digest,
                          "status": "uploading", "final_category": None, "archived_at": None,
                          "created_at": "2026-12-13T00:00:00Z",
                          "updated_at": "2026-12-13T00:00:00Z"})

    async def upload_original(self, session, document_id, media, data):
        self.calls.append("upload")

    async def enqueue(self, session, document_id):
        self.calls.append("enqueue")
        self.rows[-1]["status"] = "queued"
        return JOB


def app_with_fake(monkeypatch, fake=None):
    fake = fake or FakeGateway()
    monkeypatch.setattr("backend.app.main.SupabaseGateway", lambda _: fake)
    return create_app(settings()), fake


def upload(client, data=None, headers=None, filename="scan.png", media="image/png"):
    return client.post("/api/v1/documents", params={"filename": filename},
                       content=png() if data is None else data,
                       headers={**(AUTH if headers is None else headers), "Content-Type": media})


def test_disabled_document_service():
    with TestClient(create_app(Settings())) as client:
        assert client.get("/api/v1/documents", headers=AUTH).status_code == 503


def test_missing_or_bad_session(monkeypatch):
    app, fake = app_with_fake(monkeypatch)
    with TestClient(app) as client:
        assert upload(client, headers={}).status_code == 401
        assert upload(client, headers={"Authorization": "Bearer invalid"}).status_code == 401
        assert not fake.calls


def test_authenticated_mode_protects_local_classifier(monkeypatch):
    app, _ = app_with_fake(monkeypatch)
    with TestClient(app) as client:
        assert client.post("/api/v1/classify").status_code == 401


def test_upload_list_and_detail(monkeypatch):
    app, fake = app_with_fake(monkeypatch)
    with TestClient(app) as client:
        r = upload(client)
        assert r.status_code == 202, r.text
        assert fake.calls == ["reserve", "upload", "enqueue"]
        assert r.json()["job_id"] == str(JOB)
        assert r.headers["cache-control"] == "no-store"
        document_id = r.json()["document_id"]
        rows = client.get("/api/v1/documents", headers=AUTH).json()
        assert rows[0]["id"] == document_id and rows[0]["status"] == "queued"
        detail = client.get(f"/api/v1/documents/{document_id}", headers=AUTH)
        assert detail.status_code == 200 and detail.json()["results"] == []
        assert client.get(f"/api/v1/documents/{DOCUMENT}", headers=AUTH).status_code == 404


def test_invalid_inputs_no_writes(monkeypatch):
    app, fake = app_with_fake(monkeypatch)
    with TestClient(app) as client:
        assert upload(client, data=b"invalid").status_code == 400
        assert upload(client, media="image/jpeg").status_code == 400
        assert upload(client, media="application/pdf").status_code == 415
        assert upload(client, filename="../secret.png").status_code == 400
        assert not fake.calls


def test_upload_failure_no_enqueue(monkeypatch):
    class FailingGateway(FakeGateway):
        async def upload_original(self, session, document_id, media, data):
            raise UpstreamFailure()

    app, fake = app_with_fake(monkeypatch, FailingGateway())
    with TestClient(app) as client:
        r = upload(client)
        assert r.status_code == 503
        assert r.json()["detail"]["code"] == "upload_incomplete"
        assert fake.calls == ["reserve"]


def test_gateway_header_isolation_and_owner_filter():
    calls = []

    def handler(request):
        calls.append(request)
        if request.url.path.endswith("/auth/v1/user"):
            return httpx.Response(200, json={"id": str(OWNER), "role": "authenticated"})
        if request.url.path.endswith("/docuflow_enqueue_uploaded"):
            return httpx.Response(200, json=str(JOB))
        if request.method == "GET":
            return httpx.Response(200, json=[])
        return httpx.Response(201)

    async def scenario():
        gateway = SupabaseGateway(settings(), transport=httpx.MockTransport(handler))
        try:
            session = await gateway.authenticate("test-token")
            await gateway.list_documents(session, 20, 0)
            await gateway.reserve_document(session, DOCUMENT, "scan.png", "image/png", 10, "a"*64)
            await gateway.upload_original(session, DOCUMENT, "image/png", b"image")
            assert await gateway.enqueue(session, DOCUMENT) == JOB
        finally:
            await gateway.close()

    asyncio.run(scenario())
    assert len(calls) == 5
    for request in calls[:2]:
        assert request.headers["apikey"] == "sb_publishable_test"
        assert request.headers["authorization"] == "Bearer test-token"
    assert calls[1].url.params["owner_id"] == f"eq.{OWNER}"
    for request in calls[2:]:
        assert request.headers["apikey"] == "sb_secret_test"
        assert "authorization" not in request.headers
    assert calls[3].url.path.endswith(f"/{OWNER}/{DOCUMENT}/original")
    assert calls[3].headers["x-upsert"] == "false"
