"""Evaluate frozen models on the held-out test partition. No fitting or tuning."""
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
import pytesseract
import torch
from torch.utils.data import DataLoader, TensorDataset

from ai_engine.features.hog import FEATURE_VERSION, extract_hog
from ai_engine.features.text import OCR_VERSION, extract_text
from ai_engine.models.calibration import (
    calibration_metrics, route_predictions, selective_metrics, temperature_scale,
)
from ai_engine.models.fusion import fuse_scores
from ai_engine.models.visual import CNN_VERSION, make_cnn, normalize
from ai_engine.preprocessing.document import PREPROCESSING_VERSION, prepare_page
from research.dataset.acquire import digest, safe_name
from research.dataset.integrity import read_csv
from research.training.dl_baselines import select_device, sync
from research.training.ml_baselines import FROZEN_SHA256, LABELS, evaluate, load_partitions
from research.training.multimodal import load_visual, quality, usable
from research.training.trustworthy import load_text

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/final-evaluation-v1.json"


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen artifact hash mismatch: {path.name}")
    return path


def load_test_rows(root):
    # Reuse all existing manifest integrity checks without changing training access.
    load_partitions(root)
    rows = sorted((r for r in read_csv(root/"splits/manifest.csv") if r["split"] == "test"),
                  key=lambda r: r["path"])
    if len(rows) != 678:
        raise ValueError("Unexpected held-out count")
    return rows


def test_image_path(root, row):
    if row["split"] != "test":
        raise ValueError("Final evaluator accepts test rows only")
    path = root/"images"/safe_name(row["path"])
    if not path.resolve().is_relative_to((root/"images").resolve()):
        raise ValueError("Unsafe image path")
    if digest(path) != row["sha256"]:
        raise ValueError("Image changed since audit")
    return path


def load_ml(path, sha):
    artifact = joblib.load(verified(path, sha))
    expected = {"labels": LABELS, "manifest_sha256": FROZEN_SHA256,
                "preprocessing_version": PREPROCESSING_VERSION,
                "feature_version": FEATURE_VERSION}
    if any(artifact.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible classical artifact")
    return artifact["estimator"]


def load_cnn(path, sha, device):
    artifact = torch.load(verified(path, sha), map_location="cpu", weights_only=True)
    expected = {"family": "cnn", "architecture": CNN_VERSION, "labels": LABELS,
                "manifest_sha256": FROZEN_SHA256, "preprocessing_version": PREPROCESSING_VERSION}
    if any(artifact.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible CNN artifact")
    model = make_cnn()
    model.load_state_dict(artifact["state_dict"])
    return model.to(device).eval()


def features(root, rows):
    hog, pixels = [], []
    for i, row in enumerate(rows, 1):
        with Image.open(test_image_path(root, row)) as image:
            hog.append(extract_hog(image))
            pixels.append(np.array(prepare_page(image), dtype=np.uint8))
        if i % 100 == 0 or i == len(rows):
            print(f"Prepared test images {i}/{len(rows)}", flush=True)
    return np.stack(hog), torch.from_numpy(np.stack(pixels)).unsqueeze(1)


def ocr_test_row(root, row, cache, engine):
    path = test_image_path(root, row)
    key = row["sha256"]
    target = cache/f"{key}.json"
    expected = {"sha256": key, "ocr_version": OCR_VERSION, "engine_version": engine}
    if target.exists():
        record = json.loads(target.read_text())
        if all(record.get(k) == v for k, v in expected.items()) and isinstance(record.get("text"), str):
            return record["text"], "ok", True
    try:
        with Image.open(path) as image:
            text = extract_text(image)
    except (RuntimeError, pytesseract.TesseractError):
        return "", "failed", False
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps({**expected, "text": text}, ensure_ascii=False))
    tmp.replace(target)
    return text, "ok", False


def collect_test_ocr(root, rows, engine, workers):
    cache = root/"ocr_cache"/"final-test-v1"
    cache.mkdir(parents=True, exist_ok=True)
    texts, statuses, hits = [], [], 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (text, status, hit) in enumerate(pool.map(
                lambda row: ocr_test_row(root, row, cache, engine), rows), 1):
            texts.append(text)
            statuses.append(status)
            hits += int(hit)
            if i % 25 == 0 or i == len(rows):
                print(f"Test OCR {i}/{len(rows)} (cache hits {hits})", flush=True)
    return texts, statuses, hits


def infer_visual(model, pixels, family, device):
    with torch.inference_mode():
        return np.concatenate([model(normalize(x.to(device), family)).cpu().numpy()
                               for (x,) in DataLoader(TensorDataset(pixels), batch_size=16)])


def text_predictions(margins, available, majority):
    pred = np.array(LABELS)[margins.argmax(axis=1)]
    pred[~np.asarray(available, dtype=bool)] = majority
    return pred


def evaluate_policy(scores, targets, available, policy):
    calibrated = temperature_scale(scores, policy["temperature"])
    if not np.array_equal(scores.argmax(1), calibrated.argmax(1)):
        raise RuntimeError("Calibration changed predictions")
    accepted = route_predictions(calibrated, available, policy["threshold"])
    correct = calibrated.argmax(1) == targets
    by_class = {}
    for i, label in enumerate(LABELS):
        mask = targets == i
        n = int((mask & accepted).sum())
        k = int((mask & accepted & correct).sum())
        by_class[label] = {"total": int(mask.sum()), "accepted": n, "correct_accepted": k,
                           "review": int((mask & ~accepted).sum()), "accepted_errors": n-k}
    return {"uncalibrated": calibration_metrics(scores, targets),
            "calibrated": calibration_metrics(calibrated, targets),
            "selective": selective_metrics(calibrated, targets, available, policy["threshold"]),
            "by_true_class": by_class,
            "reviewed_errors": int((~accepted & ~correct).sum()),
            "missing_ocr": int((~available).sum())}


def macro_f1_indices(y, p):
    n = len(LABELS)
    matrix = np.bincount(n*y+p, minlength=n*n).reshape(n,n)
    den = matrix.sum(0)+matrix.sum(1)
    return float(np.divide(2*matrix.diagonal(), den, out=np.zeros(n), where=den>0).mean())


def group_bootstrap(targets, fusion, visual, groups, replicates=1000, seed=42):
    """Paired group bootstrap percentile intervals; group IDs are never exported."""
    targets, fusion, visual = map(np.asarray, (targets, fusion, visual))
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        indices = np.concatenate([members[i] for i in rng.integers(len(unique),size=len(unique))])
        y, f, v = targets[indices], fusion[indices], visual[indices]
        f1 = macro_f1_indices(y,f)
        values.append([float((y==f).mean()), f1, f1-macro_f1_indices(y,v)])
    lo, hi = np.percentile(values,[2.5,97.5],axis=0)
    return {"method":"paired group bootstrap percentile 95%", "replicates":replicates,
            "groups":len(unique), "seed":seed,
            **{key:[float(a),float(b)] for key,a,b in zip(
                ("fusion_accuracy","fusion_macro_f1","fusion_minus_resnet_macro_f1"),lo,hi)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("data/tobacco3482"))
    parser.add_argument("--artifacts",type=Path,default=Path("artifacts"))
    parser.add_argument("--out",type=Path,default=Path("artifacts/final-test-v1"))
    parser.add_argument("--device",choices=("auto","cpu","mps","cuda"),default="auto")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--confirm-final-test",action="store_true")
    args = parser.parse_args()
    if not args.confirm_final_test:
        parser.error("Explicit --confirm-final-test required. Do not tune after seeing test results.")
    if args.out.exists() or args.workers < 1:
        parser.error("Output exists or invalid worker count")
    config = json.loads(CONFIG_PATH.read_text())
    if config["manifest_sha256"] != FROZEN_SHA256:
        raise ValueError("Frozen configuration mismatch")
    hashes = config["artifacts"]
    policy_path = verified(args.artifacts/"trustworthy-v1/policy.json",config["policy_sha256"])
    policy = json.loads(policy_path.read_text())
    expected = {"manifest_sha256":FROZEN_SHA256,"visual_checkpoint_sha256":hashes["resnet18"],
                "text_artifact_sha256":hashes["text_svm"],"visual_weight":config["visual_weight"],
                "temperature":config["temperature"],"threshold":config["threshold"],
                "ocr_engine_version":config["ocr_engine_version"],
                "ocr_version":OCR_VERSION,"missing_ocr_requires_review":True}
    if any(policy.get(k) != v for k,v in expected.items()):
        raise ValueError("Policy differs from frozen configuration")
    # All artifact checks precede test-image access.
    device = select_device(args.device)
    ml = {k:load_ml(args.artifacts/"ml-baseline-v1"/f"{k}.joblib",hashes[k])
          for k in ("majority","linear_svm","rbf_svm")}
    cnn = load_cnn(args.artifacts/"dl-baseline-v1/cnn.pt",hashes["cnn"],device)
    visual = load_visual(verified(args.artifacts/"dl-baseline-v1/resnet18.pt",hashes["resnet18"]),device)
    text_model = load_text(verified(args.artifacts/"multimodal-v1/text_svm.joblib",hashes["text_svm"]))
    os.environ.setdefault("OMP_THREAD_LIMIT","1")
    engine = str(pytesseract.get_tesseract_version())
    if engine != config["ocr_engine_version"] or "eng" not in pytesseract.get_languages(config=""):
        parser.error("Use frozen Tesseract 5.5.5 with English data")
    rows = load_test_rows(args.root)
    print("Frozen artifacts verified. Starting final held-out test.",flush=True)
    timing = {}
    start = perf_counter()
    hog,pixels = features(args.root,rows)
    timing["visual_preparation_seconds"] = perf_counter()-start
    predictions = {}
    for name,model in ml.items():
        start = perf_counter()
        predictions[name] = model.predict(hog)
        timing[name+"_predict_seconds"] = perf_counter()-start
    start = perf_counter()
    cnn_logits = infer_visual(cnn,pixels,"cnn",device)
    sync(device)
    timing["cnn_inference_seconds"] = perf_counter()-start
    start = perf_counter()
    logits = infer_visual(visual,pixels,"resnet18",device)
    sync(device)
    timing["resnet18_inference_seconds"] = perf_counter()-start
    predictions["cnn"] = np.array(LABELS)[cnn_logits.argmax(1)]
    predictions["resnet18"] = np.array(LABELS)[logits.argmax(1)]
    start = perf_counter()
    texts,statuses,hits = collect_test_ocr(args.root,rows,engine,args.workers)
    timing["ocr_seconds_including_cache"] = perf_counter()-start
    available = np.array([usable(t) for t in texts])
    start = perf_counter()
    margins = text_model.decision_function(texts)
    timing["text_inference_seconds"] = perf_counter()-start
    # Majority derived from frozen training metadata, never test labels.
    train_rows = load_partitions(args.root)["train"]
    majority = Counter(r["label"] for r in train_rows).most_common(1)[0][0]
    predictions["text_svm"] = text_predictions(margins,available,majority)
    scores = fuse_scores(logits,margins,available,policy["visual_weight"])
    predictions["multimodal"] = np.array(LABELS)[scores.argmax(1)]
    # Only now calculate metrics against test labels.
    y = np.array([r["label"] for r in rows])
    targets = np.array([LABELS.index(label) for label in y])
    results = {k:evaluate(y,p,LABELS) for k,p in predictions.items()}
    routing = evaluate_policy(scores,targets,available,policy)
    interval = group_bootstrap(targets,scores.argmax(1),logits.argmax(1),
                               [r["group_id"] for r in rows],config["bootstrap_replicates"],config["seed"])
    report = {"benchmark":config["benchmark"],"manifest_sha256":FROZEN_SHA256,
              "config_sha256":digest(CONFIG_PATH),"policy_sha256":config["policy_sha256"],
              "artifact_sha256":hashes,"test_evaluated":True,"test_count":len(rows),
              "primary_model":"multimodal","primary_metric":"macro_f1","policy":policy,
              "models":results,"trustworthy":routing,"bootstrap":interval,
              "ocr":quality(texts,statuses,rows,hits),"ocr_engine_version":engine,
              "timing":timing,"device":str(device),
              "versions":{n:version(n) for n in ("torch","torchvision","numpy","Pillow",
                                                "scikit-learn","pytesseract","joblib")}}
    args.out.mkdir(parents=True)
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    for name,result in results.items():
        print(f"{name}: test accuracy {result['accuracy']:.4f} | macro F1 {result['macro_f1']:.4f}")
    print(json.dumps({"selective":routing["selective"],"results":str(args.out/"metrics.json")},indent=2))


if __name__ == "__main__":
    main()
