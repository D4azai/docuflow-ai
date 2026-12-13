# Research protocol

Use Tobacco3482. Verify the source, license, labels and counts before downloading or redistributing. Record dataset revision and hashes. Keep documents outside Git.

1. EDA: inspect class imbalance, scan quality, duplicates and document groups.
2. Complete exact cleaning and automatic candidate quarantine (or optional visual review) in [DATASET.md](DATASET.md). Create a deterministic stratified split (proposed 70/10/20); group related or duplicate pages where identifiable. Save the split manifest; no test leakage.
3. Compare image-only HOG + SVM, a CNN and transfer learning (e.g. ResNet); optionally OCR + TF-IDF and image/text fusion.
4. Fit preprocessing and tune parameters using training/validation only. Record seed, environment, pretrained data provenance, metrics and timings.
5. Select on validation macro F1 plus latency and reliability. Calibrate confidence and select review threshold using validation; avoid overfitting calibration if data is limited.
6. Evaluate frozen models on held-out test images: accuracy, macro F1, per-class precision/recall, confusion matrix, inference latency and selective risk/coverage. Include uncertainty examples and scan degradation tests.
7. Document limitations, especially generalization beyond the historical dataset.

No experimental results have been produced yet. MLflow is proposed; start with saved configs and metrics before introducing a service.
