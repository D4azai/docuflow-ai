from threading import Event, Thread

from fastapi.testclient import TestClient

from ai_engine.inference.policy import LABELS, MODEL_VERSION
from ai_engine.inference.schemas import ClassScore, Prediction
from backend.app.core.settings import Settings
from backend.app.main import create_app
from backend.app.services.classification import InvalidUpload


class FakeClassifier:
    def predict(self, data, explain=False):
        if data == b"invalid":
            raise InvalidUpload("Invalid or unsafe image")
        if data == b"error":
            raise RuntimeError("private detail")
        return Prediction(
            MODEL_VERSION, "ADVE", .91,
            tuple(ClassScore(label, .91 if label == "ADVE" else .01) for label in LABELS),
            "ADVE", "ADVE", "usable", 12, "auto_archive_candidate", (), 15,
            {"visual_heatmap_png_base64": "aW1hZ2U=", "visual_target": "ADVE",
             "scope": "Branch attributions", "text": None} if explain else None,
        )


def enabled(factory=lambda _: FakeClassifier()):
    return create_app(Settings(inference_enabled=True), classifier_factory=factory)


def post(client, data=b"image", media="image/png", path="/api/v1/classify"):
    return client.post(path, content=data, headers={"Content-Type": media})


def test_disabled_by_default():
    with TestClient(create_app(Settings())) as client:
        assert client.get("/api/v1/health").status_code == 200
        r = client.get("/api/v1/ready")
        assert r.status_code == 503 and r.json()["inference"] == "disabled"
        assert post(client).status_code == 503


def test_load_once_and_ready():
    calls = []

    def factory(settings):
        calls.append(settings)
        return FakeClassifier()

    with TestClient(enabled(factory)) as client:
        assert client.get("/api/v1/ready").json()["model_version"] == MODEL_VERSION
        assert post(client).status_code == 200
        assert post(client).status_code == 200
        assert len(calls) == 1


def test_load_failure_is_not_ready():
    def fail(_):
        raise RuntimeError("private path")
    with TestClient(enabled(fail)) as client:
        r = client.get("/api/v1/ready")
        assert r.status_code == 503 and r.json()["inference"] == "load_failed"
        assert "private path" not in r.text
        assert post(client).status_code == 503


def test_classification_contract():
    with TestClient(enabled()) as client:
        r = post(client)
        assert r.status_code == 200
        result = r.json()
        assert result["label"] == "ADVE"
        assert len(result["scores"]) == 10
        assert result["explanation"] is None
        assert result["routing"] == "auto_archive_candidate"
        assert r.headers["cache-control"] == "no-store"


def test_optional_explanation():
    with TestClient(enabled()) as client:
        r = post(client, path="/api/v1/classify?explain=true")
        assert r.status_code == 200
        assert r.json()["explanation"]["visual_target"] == "ADVE"


def test_invalid_image():
    with TestClient(enabled()) as client:
        r = post(client, b"invalid")
        assert r.status_code == 400
        assert r.json()["detail"]["code"] == "invalid_image"


def test_empty_body():
    with TestClient(enabled()) as client:
        assert post(client, b"").status_code == 400


def test_wrong_media_type():
    with TestClient(enabled()) as client:
        assert post(client, media="application/pdf").status_code == 415


def test_length_limit_header():
    with TestClient(enabled()) as client:
        r = client.post("/api/v1/classify", content=b"x",
                        headers={"Content-Type": "image/png", "Content-Length": str(21*1024*1024)})
        assert r.status_code == 413


def test_stream_limit_without_length(monkeypatch):
    monkeypatch.setattr("backend.app.api.v1.router.MAX_UPLOAD_BYTES", 4)
    with TestClient(enabled()) as client:
        r = post(client, iter([b"123", b"45"]))
        assert r.status_code == 413


def test_inference_error_is_sanitized():
    with TestClient(enabled()) as client:
        r = post(client, b"error")
        assert r.status_code == 500
        assert "private detail" not in r.text
        assert post(client).status_code == 200


def test_busy_rejects_second_upload():
    started, release = Event(), Event()

    class BlockingClassifier(FakeClassifier):
        def predict(self, data, explain=False):
            started.set()
            if not release.wait(5):
                raise RuntimeError("test timed out")
            return super().predict(data, explain)

    with TestClient(enabled(lambda _: BlockingClassifier())) as client:
        results = []
        thread = Thread(target=lambda: results.append(post(client)))
        thread.start()
        try:
            assert started.wait(5)
            r = post(client)
            assert r.status_code == 429
            assert r.headers["retry-after"] == "2"
        finally:
            release.set()
            thread.join(5)
        assert results[0].status_code == 200


def test_openapi_binary_upload():
    with TestClient(enabled()) as client:
        schema = client.get("/openapi.json").json()
        body = schema["paths"]["/api/v1/classify"]["post"]["requestBody"]
        assert body["content"]["image/png"]["schema"]["format"] == "binary"
