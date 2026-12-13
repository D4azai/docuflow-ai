# Measured multimodal validation benchmark

Local experiment, frozen split, Tesseract 5.5.5. 2,687/2,710 pages had at least three OCR words (99.15% coverage, not transcription accuracy); 23 short/empty, zero execution failures. OCR wall time 1266.89 seconds.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Text SVM C=10, majority fallback | 82.01% | 79.75% |
| ResNet-18 | 86.73% | 85.31% |
| Fusion 75% vision | 87.32% | 85.79% |
| Fusion 50% vision | 88.20% | 86.79% |
| Fusion 25% vision | 89.09% | 88.60% |
| Fusion 0% vision, visual fallback | 82.89% | 80.94% |

Selected 25% visual, 75% text. 302/339 correct, 37 errors. Scientific class F1 improves from 53.66% to 69.77%, while Advertisement declines slightly. No statistical significance claim or held-out test score. Freeze selected model artifacts and fusion weights; calibrate on validation only. Scores were not calibrated in this experiment.
