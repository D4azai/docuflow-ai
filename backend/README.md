# DocuFlow local classification API

This is an opt-in local development service, NOT an internet-facing production API. No authentication, database, permanent storage, batch jobs or actual archive operation are implemented. Bind to loopback only until authorization, request-rate limits, upload deadlines, proxy limits and persistent processing are implemented. The existing Docker scaffold does not yet install the ML runtime or frozen OCR engine; use the existing Mac environment.

From the repository root, with the research environment activated and Tesseract 5.5.5 + eng on PATH:

```bash
python -m pip install -e '.[dev]'
python -m pytest backend/tests -q
DOCUFLOW_ENABLE_INFERENCE=1 python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Optional settings: DOCUFLOW_ARTIFACTS_DIR (default artifacts), DOCUFLOW_DEVICE (auto/cpu/mps/cuda), DOCUFLOW_ALLOWED_ORIGINS (default http://localhost:3000). The verified models are loaded once at startup. No training or downloads are performed. Missing or invalid artifacts leave liveness available and readiness/classification unavailable; check terminal logs for error type and run the local engine CLI to diagnose.

| Method | Path | Purpose |
|---|---|---|
| GET | /api/v1/health | Liveness |
| GET | /api/v1/ready | Model readiness, 503 if disabled or loading failed |
| POST | /api/v1/classify?explain=false | Raw image bytes, typed prediction |
| POST | /api/v1/classify?explain=true | Include private branch attributions |

Interactive OpenAPI: http://127.0.0.1:8000/docs

In a second terminal:

```bash
curl http://127.0.0.1:8000/api/v1/ready
curl --fail-with-body -X POST http://127.0.0.1:8000/api/v1/classify \
  -H 'Content-Type: image/png' --data-binary '@/absolute/path/to/your-scan.png'
```

Replace the path with your own English single-page image. Use matching media type for JPEG or TIFF. No multipart wrapper. JavaScript clients can send a File directly as the fetch body. The engine validates actual format and dimensions; the API limits request bodies to 20 MiB, including chunked uploads. Only one active classification per process; busy requests receive 429. One worker only for the local demo. No durable queue or upload timeout yet. Raw OCR text is not returned; explanations can contain sensitive features and image pixels. Responses are no-store. Do not expose the server publicly or share private outputs. Auto-archive candidate is a recommendation requiring human approval.

API tests use fake classifiers and need no weights or OCR. Real API smoke testing with the frozen local artifacts is still required.
