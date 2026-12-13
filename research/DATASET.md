# Dataset acquisition, audit and integrity review

Python 3.11; from the repository root:

```bash
python -m pip install -r research/requirements.txt
python -m pytest research/tests -q
```

Review UCSF copyright guidance and confirm the intended use. For a fresh installation only:

```bash
python -m research.dataset.acquire --acknowledge-terms
python -m research.dataset.audit
```

The audit's dHash distance 3 is diagnostic only. Do not use its connected components directly as final split groups. The initial real audit revealed an oversized candidate component and exact cross-split duplicates with inconsistent labels.

## Required review before splitting

Existing verified downloads and audits can be reused. Run:

```bash
python -m research.dataset.integrity prepare
open data/tobacco3482/integrity/review.html
```

The local HTML review pairs exact-cleaned pages at dHash distance 0 or 1, with thumbnail mean absolute pixel error as an additional review aid. It does not send documents anywhere. Select duplicate (same underlying page), distinct (different content, even if the layout matches), or uncertain for each pair. Export the CSV and place it at data/tobacco3482/integrity/review-decisions.csv. Alternatively fill review-template.csv and pass its path via --decisions. Browser local storage is best-effort; export is authoritative.

```bash
python -m research.dataset.integrity finalize
python -m research.dataset.split --seed 42
```

Exact same-label copies retain one deterministic representative; all exact conflicting-label copies are quarantined. Confirmed same-label near duplicates remain in the same group; uncertain pairs, conflicting labels and inconsistent transitive review decisions quarantine affected components. No source files are deleted or relabeled. All review decisions are required; stale or incomplete CSV files are rejected. The split CLI requires a reviewed clean manifest bound by SHA-256 to the original audit and review CSV. Do not change thresholds or exclusions after evaluating models.

## Local outputs (ignored by Git)
- audit/images.csv, summary.json, errors.json
- integrity/review.html, thumbs/, review-template.csv, review-decisions.csv, prepare-summary.json
- integrity/clean_manifest.csv, excluded.csv, summary.json
- splits/manifest.csv, summary.json

The target split is approximately 70/10/20, with group disjointness and class coverage. Candidate discovery is heuristic and can miss duplicates; original document-family identifiers are not established. Review image quality and group sizes before training. OCR quality is separate follow-up work. Never publish raw scans, thumbnails, OCR, per-page identifiers or review CSVs without permission. No dataset download occurs in GitHub Actions.
