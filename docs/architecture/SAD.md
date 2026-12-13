# Software Architecture Document — v1.0 (proposed)

## Context
Project 10: classify scanned document pages and recommend archive destinations. Tobacco3482, ML/DL comparative study, held-out evaluation, analysis of confusions, simple and uncertain demo cases, documented code, 30-page report (±2) and oral demonstration.

## Containers
```mermaid
flowchart TD
  U[Archive manager] --> N[Nuxt frontend]
  N --> A[FastAPI modular backend]
  N --> AUTH[Supabase Auth]
  A --> DB[(PostgreSQL)]
  A --> S[Private object storage]
  A --> Q[Durable job queue]
  Q --> W[Python worker]
  W --> E[Shared AI engine]
  W --> DB
  W --> S
  R[Research pipeline] --> E
  R --> M[Versioned model artifact]
  M --> E
```

## Boundaries
API owns document workflows and authorizes every operation. Workers consume persistent jobs and record model versions and predictions. Supabase stores files privately and structured metadata. Research code never runs inside the web request path.

## Core entities
profiles, workspaces, memberships, archive_categories, documents, predictions, model_versions, document_reviews, document_text, processing_jobs, audit_logs. A document initially represents a single scanned page. Future multipage PDF support will use parent files and page records.

## Processing
Upload -> validate -> persist -> enqueue -> preprocess -> predict -> calibrate -> suggest category -> archive or request review. Failures are retried with bounded attempts; repeated delivery is handled idempotently. Low confidence, poor quality or unsupported inputs require review. Original prediction history is retained.

## Security and operations
Validate JWT signature, issuer, audience and expiry; enforce workspace authorization and RLS. No public document buckets, secrets in frontend or sensitive OCR text in logs. Validate real file content, sizes and decoded dimensions; add rate limits. Track failures and latency. Deployment is not yet configured.

## Decisions
See ADR 0001 and 0002. Production model, threshold, archive taxonomy, hosting, queue details and optional RAG are open until validated.
