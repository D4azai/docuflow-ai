# Trustworthy AI: frozen fusion, calibration and selective routing

Run from the repository root in the existing environment. No retraining or test access.

```bash
python -m pytest research/tests research/dl_tests -q
python -m research.training.trustworthy
open artifacts/trustworthy-v1/explanations/index.html
```

Exact selected ResNet and text model artifact hashes are verified. The existing OCR cache is reused; Tesseract 5.5.5 and the same 336 usable validation pages are required. The script checks reproduced validation macro F1 before proceeding. The selected classifier and 25% visual/75% text weights are frozen.

Temperature scaling on log fused scores preserves the predicted class and minimizes multiclass NLL. Report NLL, multiclass Brier, ten-bin top-label ECE and reliability bins before/after, plus five-fold cross-fitted calibration diagnostics. These are validation data reused for earlier model selection, not independent performance estimates. The final calibrator is fit on all validation data.

Review policy: require usable OCR and a confidence threshold chosen from a fixed grid (0.50–0.95 in 0.05 steps, plus 0.99). Maximize validation coverage among thresholds with at least 50 accepted pages and a nominal 95% Wilson lower accuracy bound of 90%. If none qualify, route all pages to review. The Wilson criterion is a conservative screening heuristic, not a guaranteed risk bound because the threshold is selected on reused data. Report accepted accuracy, coverage and risk. Auto-archive candidate means recommendation, not actual storage action. Missing text always routes to review despite image fallback. Policy and calibration must not be retuned on the test set.

Private HTML examples are chosen automatically (first correct, incorrect, review and accepted examples where available). Grad-CAM on ResNet layer4 for the fused target class is a coarse visual attribution; text TF-IDF times coefficient difference explains the target vs fused runner-up margin contrast. They explain branches, not causal evidence or the full nonlinear fused score. Images, OCR features, and per-example details must stay local. Share only artifacts/trustworthy-v1/metrics.json (aggregate), not examples or models.

No test evaluation is performed. Calibration and selective classification must be evaluated on the untouched held-out set next. If a run fails after producing metrics, use a new --out directory on retry.
