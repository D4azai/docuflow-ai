"""OCR + TF-IDF + SVM and late fusion, evaluated only on frozen validation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import pytesseract

from ai_engine.features.text import OCR_VERSION, TEXT_VERSION, extract_text, make_text_model
from ai_engine.models.fusion import fuse_scores
from ai_engine.models.visual import RESNET_VERSION, make_resnet, normalize
from ai_engine.preprocessing.document import PREPROCESSING_VERSION
from research.dataset.acquire import digest, safe_name
from research.training.dl_baselines import load_pixels, select_device
from research.training.ml_baselines import FROZEN_SHA256, LABELS, evaluate, load_partitions

RESNET_SHA256 = "1afdcfa6260611eb8f35b465f4a6103ac7c9cc82f86eef21c5eab4e3418e69ce"


def usable(text):
    return len(text.split()) >= 3


def load_visual(path, device):
    if digest(path) != RESNET_SHA256:
        raise ValueError("Checkpoint differs from the selected ResNet-18 benchmark")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"family": "resnet18", "architecture": RESNET_VERSION,
                "labels": LABELS, "manifest_sha256": FROZEN_SHA256,
                "preprocessing_version": PREPROCESSING_VERSION}
    if any(ckpt.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible visual checkpoint")
    model = make_resnet(pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def visual_logits(model, root, rows, device):
    data = load_pixels(root, rows)
    with torch.inference_mode():
        return np.concatenate([
            model(normalize(x.to(device), "resnet18")).cpu().numpy()
            for x, _ in DataLoader(data, batch_size=16, shuffle=False, num_workers=0)])


def ocr_row(root, row, cache, engine_version):
    if row["split"] not in ("train", "validation"):
        raise ValueError("Test image access is forbidden during training")
    path = root / "images" / safe_name(row["path"])
    if not path.resolve().is_relative_to((root / "images").resolve()):
        raise ValueError("Unsafe image path")
    if digest(path) != row["sha256"]:
        raise ValueError("Image changed since audit")
    # Cache uses verified content hash, OCR configuration and engine version.
    key = row["sha256"]
    target = cache / f"{key}.json"
    if target.exists():
        cached = json.loads(target.read_text())
        if (cached.get("sha256") == key and cached.get("ocr_version") == OCR_VERSION
                and cached.get("engine_version") == engine_version
                and cached.get("status") == "ok" and isinstance(cached.get("text"), str)):
            return cached["text"], "ok", True
    try:
        with Image.open(path) as image:
            text = extract_text(image)
    except (RuntimeError, pytesseract.TesseractError):
        # Never mistake an OCR execution failure for a successful empty page.
        return "", "failed", False
    payload = {"sha256": key, "ocr_version": OCR_VERSION, "engine_version": engine_version,
               "status": "ok", "text": text}
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return text, "ok", False


def collect_ocr(root, rows, cache, workers, engine_version):
    cache.mkdir(parents=True, exist_ok=True)
    texts, statuses, hits = [], [], 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (text, status, hit) in enumerate(pool.map(
                lambda r: ocr_row(root, r, cache, engine_version), rows), 1):
            texts.append(text)
            statuses.append(status)
            hits += int(hit)
            if i % 25 == 0 or i == len(rows):
                print(f"OCR {i}/{len(rows)} (cache hits {hits})", flush=True)
    return texts, statuses, hits


def quality(texts, statuses, rows, hits):
    counts = Counter()
    by_class = {}
    for text, status, row in zip(texts, statuses, rows):
        state = "failed" if status == "failed" else "usable" if usable(text) else "short_or_empty"
        counts[state] += 1
        by_class.setdefault(row["label"], Counter())[state] += 1
    return {"counts": dict(counts), "by_class": {k: dict(v) for k, v in by_class.items()},
            "cache_hits": hits, "median_words": float(np.median([len(t.split()) for t in texts]))}


def train_text(train_texts, train_labels, val_texts, val_labels):
    mask = np.array([usable(t) for t in train_texts])
    x = [t for t, use in zip(train_texts, mask) if use]
    y = np.asarray(train_labels)[mask]
    if sorted(set(y)) != LABELS:
        raise ValueError("Usable OCR training pages do not cover all classes")
    trials, best = [], None
    for c in (0.1, 1.0, 10.0):
        model = make_text_model(c)
        start = perf_counter()
        model.fit(x, y)
        elapsed = perf_counter() - start
        if list(model.classes_) != LABELS:
            raise ValueError("Unexpected text class order")
        margins = model.decision_function(val_texts)
        # Text-only baseline includes ALL validation pages; unusable text uses
        # training-set majority, not a hidden visual fallback.
        pred = np.array(LABELS)[margins.argmax(axis=1)]
        majority = Counter(train_labels).most_common(1)[0][0]
        pred[~np.array([usable(t) for t in val_texts])] = majority
        metrics = evaluate(val_labels, pred, LABELS)
        record = {"C": c, "fit_seconds": elapsed, **metrics}
        trials.append(record)
        print(f"Text SVM C={c}: val macro F1={metrics['macro_f1']:.4f}", flush=True)
        if best is None or record["macro_f1"] > best[0]["macro_f1"]:
            best = record, model, margins
    return trials, best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/tobacco3482"))
    p.add_argument("--checkpoint", type=Path, default=Path("artifacts/dl-baseline-v1/resnet18.pt"))
    p.add_argument("--out", type=Path, default=Path("artifacts/multimodal-v1"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = p.parse_args()
    if args.out.exists() or args.workers < 1:
        p.error("Choose a new output directory and positive worker count")
    # Limit internal OCR threading when processing several pages concurrently.
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    try:
        engine = str(pytesseract.get_tesseract_version())
        if "eng" not in pytesseract.get_languages(config=""):
            p.error("Install Tesseract English traineddata")
    except pytesseract.TesseractNotFoundError:
        p.error("Tesseract executable not found; see MULTIMODAL.md")
    device = select_device(args.device)
    model = load_visual(args.checkpoint, device)
    partitions = load_partitions(args.root)
    cache = args.root / "ocr_cache" / "v1"
    texts, ocr_quality = {}, {}
    start = perf_counter()
    for split, rows in partitions.items():
        print(f"OCR partition: {split}", flush=True)
        texts[split], statuses, hits = collect_ocr(args.root, rows, cache, args.workers, engine)
        ocr_quality[split] = quality(texts[split], statuses, rows, hits)
        if ocr_quality[split]["counts"].get("failed", 0) / len(rows) > 0.05:
            raise RuntimeError("More than 5% OCR execution failures; inspect installation and retry")
    ocr_seconds = perf_counter() - start
    y_train = [r["label"] for r in partitions["train"]]
    y_val = [r["label"] for r in partitions["validation"]]
    trials, (text_best, text_model, margins) = train_text(
        texts["train"], y_train, texts["validation"], y_val)
    logits = visual_logits(model, args.root, partitions["validation"], device)
    visual = evaluate(y_val, np.array(LABELS)[logits.argmax(1)], LABELS)
    available = np.array([usable(t) for t in texts["validation"]])
    fusion_trials = []
    # Include the image-only endpoint, so fusion need not worsen validation F1.
    # Strictly prefer image-only in a tie; no test-based weight tuning.
    for weight in (1.0, 0.75, 0.5, 0.25, 0.0):
        scores = fuse_scores(logits, margins, available, weight)
        metrics = evaluate(y_val, np.array(LABELS)[scores.argmax(1)], LABELS)
        fusion_trials.append({"visual_weight": weight, "text_weight": 1-weight, **metrics})
        print(f"Fusion visual weight {weight}: val macro F1={metrics['macro_f1']:.4f}", flush=True)
    best = max(fusion_trials, key=lambda r: r["macro_f1"])
    args.out.mkdir(parents=True)
    artifact = args.out / "text_svm.joblib"
    joblib.dump({"model": text_model, "labels": LABELS, "manifest_sha256": FROZEN_SHA256,
                 "ocr_version": OCR_VERSION, "text_version": TEXT_VERSION}, artifact)
    report = {"benchmark": "tobacco3482-clean-v1", "manifest_sha256": FROZEN_SHA256,
              "test_evaluated": False, "selection_metric": "validation_macro_f1",
              "counts": {"train": len(y_train), "validation": len(y_val)},
              "ocr": {"version": OCR_VERSION, "engine_version": engine,
                      "elapsed_seconds_including_cache": ocr_seconds, "quality": ocr_quality},
              "device": str(device), "visual_checkpoint_sha256": RESNET_SHA256,
              "visual_baseline": visual, "text_trials": trials, "text_selected": text_best,
              "fusion_trials": fusion_trials, "fusion_selected": best,
              "scores_calibrated": False, "text_artifact_sha256": digest(artifact),
              "versions": {n: version(n) for n in ("torch", "torchvision", "pytesseract", "scikit-learn", "numpy")}}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Results: {args.out / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
