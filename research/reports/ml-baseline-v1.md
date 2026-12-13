# Measured ML validation benchmark (2026-12-13)

Source: team member's local artifacts/ml-baseline-v1/metrics.json. Frozen benchmark v1; 2,371 training pages, 339 validation pages; 678 test pages not evaluated. HOG features: 5,940 dimensions, extraction time 45.65 s for train + validation.

| Family | C | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Majority | — | 18.29% | 3.09% |
| Linear SVM | 0.01 | 75.81% | 73.87% |
| Linear SVM | 0.1 | 72.57% | 69.75% |
| Linear SVM | 1 | 71.09% | 67.78% |
| RBF SVM | 1 | 74.63% | 73.20% |
| RBF SVM | 10 | 76.70% | 73.66% |

Selected classical family: Linear SVM C=0.01 (predefined validation macro F1). RBF C=10 has slightly higher accuracy; the macro F1 gap is only 0.21 percentage points, not evidence of statistical superiority. Linear fit 3.35 s, classifier batch prediction 0.027 ms/page; RBF fit 9.67 s, classifier batch prediction 5.41 ms/page. Neither timing includes feature extraction. Selected linear SVM correctly predicts 257/339 validation pages. Email F1=94.00%, Scientific F1=47.83%, Report F1=64.00%. Memo→Letter, Memo→Form, Form→Memo each account for six errors. Layout ambiguity is a hypothesis, not established without inspecting examples.

No final test performance, calibration or deployment claim. Retain local model artifacts and original metrics; never commit scans or serialized models. Deep learning experiments must use the same frozen manifest.
