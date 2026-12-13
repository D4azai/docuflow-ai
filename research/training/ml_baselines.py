"""Train visual baselines on the frozen benchmark; evaluate validation only."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.svm import LinearSVC, SVC

from ai_engine.features.hog import FEATURE_VERSION, extract_hog
from ai_engine.preprocessing.document import PREPROCESSING_VERSION
from research.dataset.acquire import digest, safe_name
from research.dataset.integrity import read_csv
from research.dataset.split import validate

FROZEN_SHA256 = "e721eca6eaf545b934410656ce70d9bde2b3593cc891a96a160246d067edc7b1"
LABELS = ["ADVE", "Email", "Form", "Letter", "Memo", "News", "Note", "Report", "Resume", "Scientific"]
SEED = 42


def load_partitions(root):
    manifest = root / "splits/manifest.csv"
    summary = json.loads((root / "splits/summary.json").read_text())
    actual = digest(manifest)
    if actual != FROZEN_SHA256 or summary.get("manifest_sha256") != actual:
        raise ValueError("Manifest differs from frozen benchmark v1; do not regenerate or tune the split")
    rows = read_csv(manifest)
    validate(rows)
    if (len({r["path"] for r in rows}) != len(rows)
            or Counter(r["split"] for r in rows) != {"train": 2371, "validation": 339, "test": 678}
            or sorted({r["label"] for r in rows}) != LABELS):
        raise ValueError("Unexpected frozen benchmark structure")
    return {s: sorted((r for r in rows if r["split"] == s), key=lambda r: r["path"])
            for s in ("train", "validation")}


def extract_partition(root, rows):
    features, labels = [], []
    for i, row in enumerate(rows):
        if row["split"] not in ("train", "validation"):
            raise ValueError("Test image access is forbidden during training")
        path = root / "images" / safe_name(row["path"])
        if not path.resolve().is_relative_to((root / "images").resolve()):
            raise ValueError("Unsafe image path")
        if digest(path) != row["sha256"]:
            raise ValueError(f"Image changed since audit: {row['path']}")
        with Image.open(path) as image:
            features.append(extract_hog(image))
        labels.append(row["label"])
        if (i + 1) % 250 == 0 or i + 1 == len(rows):
            print(f"Extracted {i + 1}/{len(rows)} pages", flush=True)
    return np.stack(features), np.array(labels)


def evaluate(y, prediction, labels):
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, labels=labels, average="macro", zero_division=0)),
        "per_class": classification_report(y, prediction, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y, prediction, labels=labels).tolist(),
        "labels": list(labels),
    }


def candidates():
    yield "majority", {}, DummyClassifier(strategy="most_frequent")
    for c in (0.01, 0.1, 1.0):
        yield "linear_svm", {"C": c}, LinearSVC(C=c, class_weight="balanced", dual="auto", max_iter=10000, random_state=SEED)
    for c in (1.0, 10.0):
        yield "rbf_svm", {"C": c, "gamma": "scale"}, SVC(C=c, gamma="scale", class_weight="balanced")


def train_models(x_train, y_train, x_val, y_val, labels):
    trials, best = [], {}
    for family, params, model in candidates():
        start = perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        predictions = model.predict(x_val)
        predict_seconds = perf_counter() - start
        metrics = evaluate(y_val, predictions, labels)
        record = {"family": family, "parameters": params, "fit_seconds": fit_seconds,
                  "validation_predict_ms_per_page": 1000 * predict_seconds / len(y_val), **metrics}
        trials.append(record)
        print(f"{family} {params}: val accuracy={metrics['accuracy']:.4f}, macro F1={metrics['macro_f1']:.4f}", flush=True)
        if family not in best or metrics["macro_f1"] > best[family][0]["macro_f1"]:
            best[family] = (record, model)
    return trials, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/tobacco3482"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/ml-baseline-v1"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists; use a new --out directory to preserve experiments")
    partitions = load_partitions(args.root)
    start = perf_counter()
    print("Extracting training HOG features", flush=True)
    x_train, y_train = extract_partition(args.root, partitions["train"])
    print("Extracting validation HOG features", flush=True)
    x_val, y_val = extract_partition(args.root, partitions["validation"])
    extraction_seconds = perf_counter() - start
    trials, best = train_models(x_train, y_train, x_val, y_val, LABELS)
    args.out.mkdir(parents=True)
    selected = {}
    for family, (record, model) in best.items():
        path = args.out / f"{family}.joblib"
        joblib.dump({"estimator": model, "labels": LABELS, "manifest_sha256": FROZEN_SHA256,
                     "preprocessing_version": PREPROCESSING_VERSION, "feature_version": FEATURE_VERSION}, path)
        selected[family] = {**record, "artifact": path.name, "artifact_sha256": digest(path)}
    best_family = max(selected, key=lambda family: selected[family]["macro_f1"])
    report = {
        "benchmark": "tobacco3482-clean-v1", "manifest_sha256": FROZEN_SHA256,
        "seed": SEED, "preprocessing": PREPROCESSING_VERSION, "features": FEATURE_VERSION,
        "feature_dimension": int(x_train.shape[1]), "feature_extraction_seconds": extraction_seconds,
        "counts": {"train": len(y_train), "validation": len(y_val)},
        "test_evaluated": False, "selection_metric": "validation_macro_f1",
        "versions": {n: version(n) for n in ("numpy", "Pillow", "scikit-learn", "scikit-image", "joblib")},
        "trials": trials, "selected_by_family": selected, "best_validation_family": best_family,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Best validation family: {best_family}; results: {args.out / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
