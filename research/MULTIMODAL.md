# OCR and late fusion benchmark v1

Use the existing Python 3.11 environment, frozen manifest and selected ResNet checkpoint from the measured DL run. No neural retraining. OCR uses local Tesseract English; no cloud OCR, text upload or test-image access.

## macOS setup

Install Tesseract using Homebrew (if already installed: brew install tesseract). If Homebrew is absent, install it following https://brew.sh/ and its printed shell setup instructions, then install Tesseract. Verify tesseract --version and tesseract --list-langs (eng required). Alternatively use a trusted existing Tesseract installation on PATH. Do not install via pip alone: pytesseract is a wrapper, not the executable.

```bash
python -m pip install -r research/requirements-multimodal.txt
python -m pytest research/tests research/dl_tests -q
python -m research.training.multimodal
```

Two OCR workers by default; use --workers 1 for lower resource usage. Per-page text cache under data/tobacco3482/ocr_cache/v1 enables retries without re-OCR of successful pages. Engine failures are counted separately; more than 5% execution failures in either partition stops training. An existing output folder is never overwritten. Keep OCR cache and artifacts private. Only share artifacts/multimodal-v1/metrics.json.

## Methodology

Grayscale OCR, max side 2400, Tesseract OEM 1 / PSM 3, English. Normalize text and mask numeric runs of 5+ digits to mitigate identifier leakage (not comprehensive). Audit usable, short/empty, failed counts by class. Usable means >=3 whitespace-separated words, not a verified transcription-quality metric.

Fit word (1–2) and character (3–5) TF-IDF exclusively on usable training OCR. Balanced LinearSVC C in {0.1, 1, 10}, choose by validation macro F1 across all 339 pages; text-only uses training majority for unavailable OCR. Reuse exact ResNet-18 checkpoint (hash verified), compare image-only scores and weighted late fusion of softmax-transformed visual logits and text margins. These transformed scores are NOT calibrated probabilities. Visual weights 1, .75, .5, .25, 0; empty/failed OCR falls back to vision for all weights. Select validation macro F1; ties favor greater visual weight. Validation selection is optimistic, final held-out evaluation remains pending. No guarantee fusion improves results. Tesseract pretrained English recognition and ImageNet pretraining are external resources. OCR coverage is a proxy only; no ground truth transcription exists. Test data remains untouched in this stage.
