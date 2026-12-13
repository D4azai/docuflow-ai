# Visual ML benchmark v1

The team's local dataset processing succeeded: 3,388 retained pages, train 2,371 / validation 339 / test 678. The frozen split hash and aggregate class counts are recorded in configs/frozen-benchmark-v1.json. Do not regenerate the split.

## Run (Python 3.11)
From repository root with .venv activated:

```bash
python -m pip install -r research/requirements.txt
python -m pytest research/tests -q
python -m research.training.ml_baselines
```

The experiment uses grayscale aspect-preserving 192x256 letterboxing, white padding, and HOG (9 orientations, 16x16 cells, 2x2 blocks, L2-Hys), yielding 5,940 features. Compare majority class, balanced LinearSVC (C 0.01, 0.1, 1) and balanced RBF SVC (C 1, 10; gamma scale). Select best within each family by validation macro F1; ties keep the first configured trial. The majority model is a reference, not an operational recommendation. SVM decision scores are not calibrated confidence probabilities.

Only training and validation images are opened; test metrics will be computed in a separate final evaluation stage after all model choices are frozen. No data augmentation or normalization fitted using validation/test. Per-image SHA-256 is checked before feature extraction.

Results and trusted local model artifacts are written under artifacts/ml-baseline-v1 (ignored by Git); reruns need a new --out directory. Share only metrics.json, not models or scans. Timing is local CPU batch prediction, excluding preprocessing; do not confuse it with end-to-end single-document latency. Dependencies and model artifact hashes are recorded. Never load untrusted joblib files.

No real model metrics yet. CI uses synthetic tests only. The benchmark excludes all unresolved near-duplicate candidate endpoints, not necessarily true duplicates; email selection bias and possible residual leakage remain limitations.
