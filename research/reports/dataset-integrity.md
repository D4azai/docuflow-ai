# Dataset integrity — initial measured results

Source: local Tobacco3482 acquisition and audit, 2026-12-13, 3,482 pages. The audit CSV supplied by a team member was inspected; no raw page images were transferred for this analysis.

| Observation | Count |
| --- | ---: |
| Memo | 620 |
| Email | 599 |
| Letter | 567 |
| Form | 431 |
| Report | 265 |
| Scientific | 261 |
| ADVE | 230 |
| Note | 201 |
| News | 188 |
| Resume | 120 |

Class imbalance ratio: 620/120 = 5.17. Macro F1 is the proposed primary metric.

Original dHash distance 3 connected components: 3,192 groups, 26 multi-page candidates, 4 mixed-label groups, 12 cross-source-split candidate groups. Largest component: 253 pages. The connected-component chaining effect means the whole group is not necessarily similar.

Exact byte hashes show two duplicate sets: one same-label ADVE pair, and five identical files labeled ADVE (4) and News (1) spanning the mirror's training/test partitions. Exact cleaning excludes one redundant copy and quarantines all five conflicting files: 3,476 pages remain. A recalculation on the supplied audit CSV finds 75 candidate pairs at dHash Hamming distance <=1 after exact cleaning.

Policy: review all 75 candidates locally before partitioning. Compare actual content; common layout alone is not a duplicate. Use secondary thumbnail pixel difference as a review aid, not an automatic decision. Keep verified same-label near duplicates in a shared partition, quarantine uncertainty and mixed-label groups, and preserve all originals and exclusion records. No near-duplicate conclusions, final partition counts or model scores are yet available. No claim of exhaustive leakage prevention; document family grouping and external pretraining overlap remain limitations.

## Automated benchmark policy (supersedes required visual review)

The team elected not to manually review candidates. Recalculation from the actual uploaded audit CSV: 75 unresolved candidate pairs after exact cleaning, 88 unique candidate endpoints (83 Email, 4 Note, 1 Memo). All endpoints are excluded without asserting that they are duplicates. Together with the six exact exclusions, this yields 3,388 pages (97.30% retained) across all ten classes. Retained class counts: ADVE 225, Email 516, Form 431, Letter 567, Memo 619, News 187, Note 197, Report 265, Resume 120, Scientific 261. The disproportionate removal of Email and possible exclusion of distinct same-layout pages may bias the benchmark; near duplicates outside the chosen dHash threshold may remain. No human review was performed. These counts derive from the audit metadata; final local split and model results remain pending.
