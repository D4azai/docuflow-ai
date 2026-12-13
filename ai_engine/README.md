# DocuFlow inference engine v1

A reusable local inference component for the future API and worker. No imports from research modules, no training, network calls, database writes or automatic archiving. Load once per process; serialized inference protects shared Grad-CAM hooks. Use a bounded external worker queue for concurrent requests.

## Local smoke test

Use the existing Python 3.11 research environment, Tesseract 5.5.5 on PATH with English data, and exact artifact folders from the completed experiments. New runtime environments can install ai_engine/requirements.txt. Do not replace or retrain the frozen artifacts. Load only trusted files under the local artifact directory; joblib deserialization is unsafe for untrusted models.

```bash
python -m pytest research/tests research/dl_tests -q
python -m ai_engine.inference /absolute/path/to/your-own-english-scan.png
python -m ai_engine.inference /absolute/path/to/your-own-english-scan.png --explain --out artifacts/inference-demo.json
```

Replace the example path with an actual single-page image that you have permission to use. The second command saves private explanation details including a base64 PNG heatmap; keep it local. With no --out, explanation is not printed. Use a fresh --out filename. No user-facing API yet.

## Contract

InferenceEngine.from_artifacts(Path("artifacts"), device="auto") loads verified weights and policy once. predict(image_bytes, explain=False) returns Prediction; to_dict() is JSON-compatible. Input JPEG, PNG, single-page TIFF only, 20 MiB compressed / 25 million decoded pixel limits. PDF, multipage and batch handling are future ingestion concerns.

Frozen 25% visual / 75% text fusion, temperature 0.32478013885673773, 0.70 confidence threshold; missing OCR always routes to review. Class probabilities are calibrated on the original validation set, not guaranteed on unrelated document distributions. OCR failure falls back to vision. Return ten sorted scores, branch labels, OCR status/word count, routing and reasons. Optional explanations show visual heatmap and text margin contributions; they do not prove causality. No raw OCR text is returned by default; explanation features may reveal sensitive content. The caller must authenticate and authorize access and avoid logging document content.

auto_archive_candidate is a recommendation only. Production must not treat it as automatic approval; the held-out benchmark still contained 35 incorrect candidates. Keep human approval and audit history in the service layer. See research/reports/final-test-v1.md. Runtime integration and real external-document testing are still pending.
