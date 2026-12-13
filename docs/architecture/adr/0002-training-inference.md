# ADR 0002 — Separate research from inference

Status: proposed architecture v1.0

Use shared preprocessing and label mapping, versioned model artifacts and reproducible experiment manifests. Choose on validation, evaluate on held-out test, then deploy a frozen artifact. Never train on live uploads automatically. Store original predictions independently of human corrections.
