"""Create deterministic, approximately stratified, group-disjoint splits."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from research.dataset.audit import write_csv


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/tobacco3482"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    source = args.root / "audit/images.csv"
    with source.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result = partition(rows, args.seed)
    out = args.root / "splits"
    out.mkdir(exist_ok=True)
    path = out / "manifest.csv"
    write_csv(path, result)
    summary = {"seed": args.seed, "method": "StratifiedGroupKFold 10 folds, 7/1/2",
               "audit_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "counts": dict(Counter(r["split"] for r in result)),
               "class_counts": {s: dict(Counter(r["label"] for r in result if r["split"] == s))
                                for s in ("train", "validation", "test")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
