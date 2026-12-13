import asyncio
import hashlib
from io import BytesIO
from uuid import UUID

import httpx
import pytest
from PIL import Image

from ai_engine.inference.policy import LABELS, MODEL_VERSION
from ai_engine.inference.schemas import ClassScore, Prediction
from backend.app.core.settings import Settings
from backend.app.services.supabase import UpstreamFailure
from backend.app.services.worker_gateway import ClaimedJob, WorkerGateway
from backend.app.worker import process_one

OWNER = UUID("8e111111-1111-4111-8111-111111111111")
JOB = UUID("9e111111-1111-4111-8111-111111111111")
DOC = UUID("9e222222-2222-4222-8222-222222222222")
LEASE = UUID("9e333333-3333-4333-8333-333333333333")


def image_bytes():
    buf = BytesIO()
    Image.new("L", (40, 60), 255).save(buf, format="PNG")
    return buf.getvalue()


def claimed(data):
    return ClaimedJob(job_id=JOB, document_id=DOC, owner_id=OWNER, lease_token=LEASE,
                      size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                      media_type="image/png", attempts=1)


class FakeClassifier:
    def predict(self, data, explain=False):
        assert not explain
        return Prediction(MODEL_VERSION, "Email", .91,
                          tuple(ClassScore(label, .91 if label == "Email" else .01)
                                for label in LABELS),
                          "Email", "Email", "usable", 12, "auto_archive_candidate", (), 15)


class FakeGateway:
    def __init__(self):
        self.data = image_bytes()
        self.job = claimed(self.data)
        self.calls = []

    async def claim(self):
        return self.job

    async def download(self, job):
        return self.data

    async def finish(self, job, payload):
        self.calls.append(("finish", payload))
        return True

    async def fail(self, job, code, retry):
        self.calls.append(("fail", code, retry))
        return True


def test_empty_queue():
    g = FakeGateway()
    g.job = None
    assert asyncio.run(process_one(g, FakeClassifier())) == "idle"
    assert g.calls == []


def test_success_persists_prediction_without_explanation():
    g = FakeGateway()
    assert asyncio.run(process_one(g, FakeClassifier())) == "succeeded"
    action, payload = g.calls[0]
    assert action == "finish"
    assert payload["label"] == "Email" and payload["routing"] == "auto_archive_candidate"
    assert "explanation" not in payload


def test_checksum_mismatch_is_terminal():
    g = FakeGateway()
    g.data = b"x" * len(g.data)
    assert asyncio.run(process_one(g, FakeClassifier())) == "failed"
    assert g.calls == [("fail", "integrity_mismatch", False)]


def test_invalid_image_is_terminal():
    g = FakeGateway()
    g.data = b"invalid"
    g.job = claimed(g.data)
    assert asyncio.run(process_one(g, FakeClassifier())) == "failed"
    assert g.calls == [("fail", "invalid_image", False)]


def test_download_failure_retries():
    class Broken(FakeGateway):
        async def download(self, job):
            raise UpstreamFailure()
    g = Broken()
    assert asyncio.run(process_one(g, FakeClassifier())) == "retry_or_failed"
    assert g.calls == [("fail", "storage_unavailable", True)]


def test_inference_failure_retries():
    class Broken(FakeClassifier):
        def predict(self, data, explain=False):
            raise RuntimeError("private detail")
    g = FakeGateway()
    assert asyncio.run(process_one(g, Broken())) == "retry_or_failed"
    assert g.calls == [("fail", "inference_failed", True)]


def test_stale_finish_is_not_retried():
    class Stale(FakeGateway):
        async def finish(self, job, payload):
            return False
    g = Stale()
    assert asyncio.run(process_one(g, FakeClassifier())) == "stale"
    assert not g.calls


def test_ambiguous_finish_does_not_mark_failed():
    class Broken(FakeGateway):
        async def finish(self, job, payload):
            raise UpstreamFailure()
    g = Broken()
    with pytest.raises(UpstreamFailure):
        asyncio.run(process_one(g, FakeClassifier()))
    assert not g.calls


def test_gateway_private_download_and_fenced_completion():
    data = image_bytes()
    job = claimed(data)
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path.endswith("docuflow_claim_job"):
            return httpx.Response(200, json=job.model_dump(mode="json"))
        if request.method == "GET":
            return httpx.Response(200, content=data)
        return httpx.Response(200, json=True)

    async def scenario():
        settings = Settings(supabase_url="https://example.supabase.co",
                            supabase_publishable_key="sb_publishable_test",
                            supabase_secret_key="sb_secret_test")
        g = WorkerGateway(settings, transport=httpx.MockTransport(handler))
        try:
            assert await process_one(g, FakeClassifier()) == "succeeded"
        finally:
            await g.close()
    asyncio.run(scenario())
    assert len(requests) == 3
    assert requests[1].url.path.endswith(f"/docuflow-originals/{OWNER}/{DOC}/original")
    assert all(r.headers["apikey"] == "sb_secret_test" for r in requests)
    assert str(LEASE).encode() in requests[2].content
