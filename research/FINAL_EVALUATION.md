# Final held-out evaluation (v1)

The selected primary classifier is frozen: ResNet-18 + OCR/TF-IDF/LinearSVC C=10, 25% visual/75% text, temperature 0.32478013885673773, review threshold 0.70, unavailable OCR requires review. All six fitted artifacts and policy SHA-256 digests are locked in configs/final-evaluation-v1.json before evaluation. No fitting or threshold selection occurs here.

Run from the existing environment after merging:

```bash
python -m pytest research/tests research/dl_tests -q
python -m research.evaluation.final_benchmark --confirm-final-test
```

All original local artifact directories and the same frozen manifest are required. Tesseract 5.5.5 (eng) must be on PATH. Test OCR uses a separate private cache; interrupted runs can reuse successful OCR. If a technical failure prevents completion, retry unchanged; do not change models, weights, thresholds or preprocessing after observing test outcomes. An existing output directory is not overwritten.

The seven predefined model families are majority, HOG Linear SVM, HOG RBF SVM, custom CNN, ResNet-18, OCR/TF-IDF/SVM, and multimodal fusion. All evaluate the same 678 pages. Text-only fallback is the training majority; multimodal fallback is the visual model. OCR failures are included, not dropped. Metrics include accuracy, macro F1, per-class precision/recall/F1, confusion matrices, calibration ECE/NLL/Brier and the fixed selective review policy. Paired group bootstrap percentile 95% intervals (1000 resamples, seed 42) describe uncertainty for fusion accuracy, macro F1 and macro-F1 difference versus ResNet; approximate intervals, not a guarantee of external generalization. Timing is device- and cache-dependent, not a controlled end-to-end latency comparison.

The test set was not used for model training or selection; initial dataset integrity audit and split construction did inspect all scans. Potential residual duplicate/archive-source leakage and dataset shift remain limitations. No test-driven architecture or policy revision; any new model requires an independent benchmark for unbiased comparison.

Output: artifacts/final-test-v1/metrics.json. Share only the aggregate report. Keep OCR cache, model artifacts, scans and explanation examples local. No production archiving action occurs.
