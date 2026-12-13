# Measured deep learning validation benchmark

Source: local DL metrics supplied by the team; same frozen benchmark, 2371 train / 339 validation. Apple MPS, PyTorch 2.7.1, torchvision 0.22.1.

| Model | Accuracy | Macro F1 | Best epoch | Fit time (s) |
|---|---:|---:|---:|---:|
| Custom CNN | 77.58% | 76.02% | 11 | 240.78 |
| ResNet-18 | 86.73% | 85.31% | 4 | 133.08 |

ResNet improves validation macro F1 by 11.44 percentage points versus linear SVM. Correct predictions: 294/339 vs 257/339. CNN validation F1 drops to 41.45% at epoch 12; best checkpoint preserved. ResNet training macro F1 reaches 100% at epoch 6 while validation plateaus; early stopping at epoch 8. Single run; no statistical significance claim. Scientific class F1 53.66%, recall 11/26; Report F1 71.70%. Textual cues motivate OCR and multimodal evaluation, not a guaranteed improvement. Timing is device-specific and not end-to-end latency. No test evaluation.
