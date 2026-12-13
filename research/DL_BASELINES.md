# Deep learning benchmark v1

Use the same frozen split and validation macro F1 as the ML baseline. No test images are opened. Model families:
- Custom CNN: four convolutional blocks, layout-preserving adaptive pooling, dense head and dropout, trained from scratch.
- ResNet-18: torchvision ImageNet-1K V1 weights; freeze stem and layers 1–3, fine-tune layer 4 and classifier. Frozen batch-normalization statistics stay fixed. ImageNet is external pretraining, not identical training conditions; report this difference.

Both use aspect-preserving 192×256 grayscale letterboxing; ResNet repeats grayscale to three channels and uses ImageNet normalization, without cropping page edges. Balanced cross-entropy weights are derived from training labels alone. AdamW, 12 maximum epochs, early stopping after 4 non-improving validation epochs, seed 42, batch size 16, learning rate 0.001 CNN / 0.0001 ResNet. No augmentation in this initial comparison. Exact reproducibility across devices is not guaranteed.

## Run locally
From repository root, activate the existing Python 3.11 environment:
```bash
python -m pip install -r research/requirements-dl.txt
python -m pytest research/tests research/dl_tests -q
python -m research.training.dl_baselines
```

Auto selects CUDA, Apple MPS, or CPU depending on availability. Pinned torch 2.7.1 and torchvision 0.22.1 are a matched pair (see https://pytorch.org/get-started/previous-versions/); macOS wheels require compatible architecture/OS, including Apple silicon for these versions. If installation fails, check uname -m and Python platform.machine() before changing dependencies. CPU fallback does not fix an unsupported wheel. ResNet downloads official torchvision ImageNet weights at first training; CI tests use random initialization and no dataset/weight download.

If MPS fails, rerun with --device cpu and a new --out path. Reduce --batch-size if memory is limited; record this change. Use --model cnn or --model resnet18 for separate runs with distinct --out paths. The output directory is intentionally not overwritten; a partially completed run retains its completed family report. No paid GPU service required.

Outputs: artifacts/dl-baseline-v1/metrics.json and CPU state-dict checkpoints. Share metrics only. Report includes learning curves, best epoch, per-class scores, confusion matrices, trainable parameters, local device, and forward-only batch timing (not end-to-end and not directly comparable to CPU SVM timing). Test evaluation and uncertainty calibration remain separate stages.
