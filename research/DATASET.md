# Dataset acquisition and audit

From repository root, use Python 3.11 and a virtual environment:

```bash
pip install -r research/requirements.txt
python -m pytest research/tests -q
```

Review UCSF copyright guidance and confirm permission for the intended use. Only then run:

```bash
python -m research.dataset.acquire --acknowledge-terms
python -m research.dataset.audit
python -m research.dataset.split --seed 42
```

The download is approximately 1.64 GB; allow several GB of local disk space. The downloader verifies all three source SHA-256 checksums from the mirror's dataset_infos.json. It refuses changed bytes, never runs third-party dataset scripts, and extracts only matching regular files. The source manifest preserves mirror train/test membership. If the source changes, verify provenance before updating expected hashes.

Outputs under the ignored data/tobacco3482/ directory:
- source_manifest.json — source and per-page label
- audit/images.csv — image statistics and exact/perceptual fingerprints, candidate duplicate groups
- audit/summary.json and errors.json — aggregate counts and failures
- splits/manifest.csv and summary.json — deterministic approximate 70/10/20 group split and hashes

Review duplicate candidates, label conflicts, image quality and source group availability before freezing the manifest. Treat grouping as a heuristic, not proof of no leakage. Never repeatedly tune against the test set. The notebook reads local outputs for charts; raw images and OCR remain private. No dataset download is performed in GitHub Actions.

This implementation has not yet been run against the real archive. If download, count, class coverage or extraction checks fail, stop and investigate rather than bypassing validation.
