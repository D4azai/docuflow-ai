# Requirements

## Academic / MVP
- FR-01: import a scanned page image and preview it.
- FR-02: recognize its document type and recommend an archive category.
- FR-03: compare ML and DL under common experimental conditions.
- FR-04: evaluate on reserved test pages and analyze confusing classes.
- FR-05: demonstrate a simple case and a case deserving verification.
- FR-06: deliver documented code, oral presentation and 30-page report (±2).

## Product extensions
- FR-07: batch ingestion and processing status.
- FR-08: uncertainty-aware review and human correction with traceability.
- FR-09: archive browsing, filtering and dashboard.
- FR-10: OCR and explainability where the selected model supports them.
- FR-11: semantic search and RAG only if core work is complete.

## Non-functional
- NFR-01: private documents and workspace isolation; no credentials in Git.
- NFR-02: repeatable splits, metrics, and model artifacts.
- NFR-03: observable job failures and bounded retries.
- NFR-04: measurable inference latency and usability; set targets after baseline.
- NFR-05: automated tests and versioned interfaces.
