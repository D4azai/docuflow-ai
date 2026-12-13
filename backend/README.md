# DocuFlow development API

Use only on loopback. Authenticated ingestion, worker processing and human review are implemented. Retention,
quotas, deployment hardening and real end-to-end tests are pending.

## Start

Activate the existing Python 3.11 environment, then:
```bash
python -m pip install -e '.[dev]'
python -m pytest backend/tests -q
```
Copy .env.example to .env only if .env does not exist. Edit .env locally with the dedicated
DocuFlow project's URL and **publishable** and **secret** API keys from the Supabase dashboard.
Set DOCUFLOW_ENABLE_SUPABASE=1; optionally DOCUFLOW_ENABLE_INFERENCE=1 if the frozen artifacts
and Tesseract 5.5.5 + eng are available. Never paste the secret into chat or frontend config.
Load trusted local environment variables:
```bash
set -a
source .env
set +a
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs. Auth is validated remotely via GET /auth/v1/user.
Use a registered test user's access token (not an API key) in Swagger Authorize.
No auth UI yet; obtain a test session through Supabase Auth. No real credentials in test fixtures.

| Method | Path | Purpose |
|---|---|---|
| GET | /api/v1/health | Liveness |
| GET | /api/v1/ready | Model readiness only |
| POST | /api/v1/classify | Immediate non-persisted prediction; auth required in Supabase mode |
| POST | /api/v1/documents?filename=scan.png | Authenticated raw image upload; 202 with job ID |
| GET | /api/v1/documents | Owner-scoped list (limit/offset) |
| GET | /api/v1/documents/{id} | Owner-scoped metadata and recent results |

Persistent uploads require JPEG/PNG/single-page TIFF, 20 MiB, 25 million pixels. A 30-second
body deadline and single active upload per process protect local development. The server validates
the image before reserving metadata, uploads to the private bucket, then atomically queues a job
and events. Storage and Postgres are separate systems: a failed/ambiguous upload may leave an
uploading row or already queued job. Do not automatically retry or delete; reconcile manually in
development. No client idempotency keys or cleanup yet. The enqueue RPC itself is idempotent.
No PDF or batch upload yet. No automatic archive.

Reads use the user's verified token and RLS; writes use the server secret with owner derived
from Auth. No redirects or proxy environment settings on the upstream HTTP client. No secrets,
original bytes or OCR contents in application logs. Keep access tokens and filenames private.
The legacy local /classify endpoint is unauthenticated only when Supabase mode is disabled;
never expose that mode publicly. The Docker scaffold still lacks the complete ML runtime.

## Local AI worker

With the same private .env loaded and verified model artifacts available, set DOCUFLOW_ENABLE_SUPABASE=1 and DOCUFLOW_ENABLE_INFERENCE=1. In a separate terminal:

```bash
set -a
source .env
set +a
python -m backend.app.worker --once
# Optional continuous polling while your terminal remains open:
python -m backend.app.worker --watch
```

The worker loads the frozen classifier once, claims a single job atomically, downloads the private original with a bounded stream, validates size/SHA-256/image type, runs inference without explanations, and commits results and state in one RPC. No data or secrets are logged. Fixed five-minute leases fence stale completions; expired attempts can be reclaimed; exhausted leases are marked failed on later polls. Retry delay starts at 5 seconds and doubles per attempt. No heartbeat: very slow jobs may run twice, but stale results cannot commit. No automatic archive. On ambiguous completion, let lease recovery resolve the outcome. Real Storage/ML end-to-end verification and upload reconciliation remain pending.


## Human review and archive

POST /api/v1/documents/{id}/reviews with a registered owner's bearer token and JSON:
```json
{"result_id":"<latest prediction UUID>","decision":"approve","reason":"Verified against original"}
```
For correction use decision "correct" and a different valid category (e.g. "Report").
For rejection use "reject" and omit category. Approve uses the model category.
Both archive candidates and review-required documents need explicit human review.
Review, final document status/category and audit events commit in one transaction.
Identical retries are idempotent; conflicting or stale decisions return 409.
Rejected documents remain private and retained, not deleted. Archiving is a logical state and
category, not a file move. Original object key and model prediction remain unchanged.

GET /api/v1/documents/{id}/reviews returns owner-scoped review history.
GET /api/v1/archive?category=Report&limit=20&offset=0 returns owner-scoped archived documents.
No shared-team permissions, review reopening, retention/deletion, or bulk review yet.
The frontend must show the original to the owner before asking for approval; original preview
integration and real end-to-end tests remain pending.
