"""Create deterministic, approximately stratified, group-disjoint splits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from research.dataset.audit import write_csv
from research.dataset.acquire import digest
from research.dataset.integrity import automatic_quarantine, candidates, exact_clean, read_csv


def partition(rows, seed=42):
    # Ten group-stratified folds, combined 7/1/2. Ratios are approximate.
    rows = sorted(rows, key=lambda r: r["path"])
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    if len(set(r["path"] for r in rows)) != len(rows):
        raise ValueError("Repeated page paths")
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    assignment = {}
    for i, (_, indices) in enumerate(folds.split(np.zeros(len(rows)), y, groups)):
        name = "validation" if i == 0 else "test" if i in (1, 2) else "train"
        for j in indices:
            assignment[int(j)] = name
    if len(assignment) != len(rows):
        raise RuntimeError("Incomplete split")
    result = [{**r, "split": assignment[i]} for i, r in enumerate(rows)]
    validate(result)
    return result


def validate(rows):
    assigned = {}
    classes = {r["label"] for r in rows}
    for row in rows:
        group, split = row["group_id"], row["split"]
        if group in assigned and assigned[group] != split:
            raise ValueError("Group leakage")
        assigned[group] = split
    for split in ("train", "validation", "test"):
        if {r["label"] for r in rows if r["split"] == split} != classes:
            raise ValueError(f"Missing class in {split}; inspect grouping before proceeding")


def verify_integrity(root):
    integrity = root / "integrity"
    source = integrity / "clean_manifest.csv"
    reviewed = json.loads((integrity / "summary.json").read_text())
    audit = root / "audit/images.csv"
    if (reviewed.get("audit_sha256") != digest(audit)
            or reviewed.get("clean_manifest_sha256") != digest(source)):
        raise ValueError("Integrity inputs changed; rerun integrity processing")
    rows = read_csv(source)
    if len(rows) != reviewed["clean_pages"]:
        raise ValueError("Clean manifest count mismatch")
    if reviewed.get("status") == "automatic_quarantine":
        policy_path = integrity / "automatic-policy.json"
        policy = json.loads(policy_path.read_text())
        kept, _ = exact_clean(read_csv(audit))
        pairs = candidates(kept)
        expected, _ = automatic_quarantine(kept, pairs)
        if (reviewed.get("policy_sha256") != digest(policy_path)
                or policy.get("policy") != "quarantine_all_candidate_endpoints_v1"
                or policy.get("audit_sha256") != digest(audit)
                or policy.get("dhash_distance") != 1
                or policy.get("candidate_pair_ids") != [p["pair_id"] for p in pairs]
                or rows != expected
                or reviewed.get("human_review_performed") is not False):
            raise ValueError("Automatic quarantine provenance or manifest mismatch")
    elif reviewed.get("status") == "reviewed":
        if reviewed.get("review_sha256") != digest(integrity / "review-decisions.csv"):
            raise ValueError("Review decisions changed; rerun finalize")
    else:
        raise ValueError("Unknown integrity policy; rerun integrity processing")
    return rows, reviewed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/tobacco3482"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    integrity = args.root / "integrity"
    source = integrity / "clean_manifest.csv"
    summary_path = integrity / "summary.json"
    if not summary_path.is_file():
        p.error("Run integrity auto (or complete manual review/finalize) before splitting")
    rows, reviewed = verify_integrity(args.root)
    result = partition(rows, args.seed)
    out = args.root / "splits"
    out.mkdir(exist_ok=True)
    path = out / "manifest.csv"
    write_csv(path, result)
    summary = {"seed": args.seed, "method": "StratifiedGroupKFold 10 folds, 7/1/2",
               "audit_sha256": reviewed["audit_sha256"],
               "clean_manifest_sha256": digest(source),
               "integrity_status": reviewed["status"],
               "human_review_performed": reviewed.get("human_review_performed", reviewed["status"] == "reviewed"),
               **{k: reviewed[k] for k in ("review_sha256", "policy_sha256", "policy") if k in reviewed},
               "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "counts": dict(Counter(r["split"] for r in result)),
               "class_counts": {s: dict(Counter(r["label"] for r in result if r["split"] == s))
                                for s in ("train", "validation", "test")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
