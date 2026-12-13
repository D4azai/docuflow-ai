# Final held-out scientific results

Frozen benchmark tobacco3482-clean-v1: 2371 training, 339 validation, 678 held-out test pages. Six fitted artifacts and policy checksum matched the release lock. Single trained run per selected family, no test-driven selection.

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| Majority | 18.29% | 3.09% | 18.29% | 3.09% |
| HOG Linear SVM | 75.81% | 73.87% | 74.19% | 70.41% |
| HOG RBF SVM | 76.70% | 73.66% | 78.76% | 75.05% |
| Custom CNN | 77.58% | 76.02% | 79.50% | 78.17% |
| ResNet-18 | 86.73% | 85.31% | 83.04% | 81.50% |
| OCR / TF-IDF / SVM | 82.01% | 79.75% | 84.96% | 82.61% |
| Multimodal | 89.09% | 88.60% | 89.23% | 88.32% |

Multimodal: 605 correct, 73 errors; macro precision 89.29%, recall 87.72%. Paired 1000-resample bootstrap intervals: accuracy 86.87–91.59%, macro F1 85.68–90.81%, fusion minus ResNet macro F1 +4.71 to +9.13 percentage points (observed +6.82). Benchmark-specific uncertainty, not an external generalization guarantee.

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| ADVE | 100.00% | 84.78% | 91.76% | 46 |
| Email | 94.29% | 97.06% | 95.65% | 102 |
| Form | 90.80% | 91.86% | 91.33% | 86 |
| Letter | 88.24% | 92.11% | 90.13% | 114 |
| Memo | 91.41% | 94.35% | 92.86% | 124 |
| News | 90.24% | 97.37% | 93.67% | 38 |
| Note | 88.24% | 76.92% | 82.19% | 39 |
| Report | 70.18% | 75.47% | 72.73% | 53 |
| Resume | 100.00% | 100.00% | 100.00% | 24 |
| Scientific | 79.55% | 67.31% | 72.92% | 52 |

Most frequent confusions: Letter→Report 8, Scientific→Report 7, Report→Letter 6. Visual/text similarity is a hypothesis, not a demonstrated cause. OCR: 674/678 usable, 4 short/empty, no failures; coverage is not transcription accuracy. OCR wall time 327.60 s on MPS Mac host (OCR is CPU); not a controlled service latency benchmark.

Frozen temperature 0.32478013885673773: test ECE 0.41058→0.02897, Brier 0.36131→0.15504, NLL 0.85826→0.33382; decisions unchanged. Frozen threshold .70: 597 candidates (88.05% coverage), 562 correct, 35 wrong, accepted accuracy 94.14%, selective risk 5.86%; 81 flagged, intercepting 38 of 73 errors. Accepted Scientific 26/36 correct and Report 33/40 correct. No actual archiving tested. Deployment should retain human oversight rather than claim safe unsupervised archiving.

Limitations: conservative automatic duplicate quarantine without human verification; residual archive-source or near-duplicate cues possible; one dataset and one trained run; small class supports; English OCR; calibration may drift; Grad-CAM/text explanation qualitative quality not independently checked. No further test-based model or threshold tuning. All data/model artifacts remain private. Source: team-provided final-test-v1/metrics.json aggregate.
