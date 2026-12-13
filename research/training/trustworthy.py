"""Freeze fusion, calibrate on validation, and generate private explanation examples."""
import argparse
from html import escape
import json
import os
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
import pytesseract
import torch
from sklearn.model_selection import StratifiedKFold

from ai_engine.features.text import OCR_VERSION, TEXT_VERSION
from ai_engine.models.calibration import (
    calibration_metrics, choose_threshold, fit_temperature, route_predictions, temperature_scale,
)
from ai_engine.models.explain import gradcam, text_contributions
from ai_engine.models.fusion import fuse_scores
from ai_engine.models.visual import normalize
from ai_engine.preprocessing.document import prepare_page
from research.dataset.acquire import digest, safe_name
from research.training.dl_baselines import select_device
from research.training.ml_baselines import FROZEN_SHA256, LABELS, SEED, evaluate, load_partitions
from research.training.multimodal import (
    RESNET_SHA256, collect_ocr, load_visual, usable, visual_logits,
)

TEXT_SHA256 = "c53c87c6efab5159a1655de958102b29340562edb5da367663856040bdd4f81d"
VISUAL_WEIGHT = 0.25


def load_text(path):
    if digest(path) != TEXT_SHA256:
        raise ValueError("Text artifact differs from the selected benchmark")
    artifact = joblib.load(path)  # Only the exact trusted local artifact.
    expected = {"labels": LABELS, "manifest_sha256": FROZEN_SHA256,
                "ocr_version": OCR_VERSION, "text_version": TEXT_VERSION}
    if any(artifact.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible text model")
    model = artifact["model"]
    if list(model.classes_) != LABELS:
        raise ValueError("Unexpected text class order")
    return model


def crossfit_temperature(scores, targets):
    out = np.zeros_like(scores, dtype=np.float64)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train, val in folds.split(scores, targets):
        t = fit_temperature(scores[train], targets[train])
        out[val] = temperature_scale(scores[val], t)
    return out


def explanation_examples(root, rows, texts, available, p, accepted, model, text_model, device, out):
    predicted = p.argmax(axis=1)
    truth = np.array([LABELS.index(r["label"]) for r in rows])
    choices = [("correct", predicted == truth), ("incorrect", predicted != truth),
               ("review", ~accepted), ("auto", accepted)]
    selected = []
    for name, mask in choices:
        indices = [int(i) for i in np.flatnonzero(mask) if int(i) not in selected]
        if indices:
            selected.append(indices[0])
    directory = out / "explanations"
    directory.mkdir()
    sections = []
    for number, i in enumerate(selected, 1):
        row = rows[i]
        path = root / "images" / safe_name(row["path"])
        if not path.resolve().is_relative_to((root / "images").resolve()) or digest(path) != row["sha256"]:
            raise ValueError("Invalid explanation image")
        with Image.open(path) as image:
            page = prepare_page(image)
        pixels = torch.from_numpy(np.array(page, dtype=np.uint8)).view(1, 1, 256, 192)
        winner = int(predicted[i])
        rival = int(np.argsort(p[i])[-2])
        cam = gradcam(model, normalize(pixels.to(device), "resnet18"), winner)
        rgb = np.asarray(page.convert("RGB"), dtype=float)
        heat = np.stack([np.full_like(cam, 255), 255*(1-cam), np.zeros_like(cam)], axis=-1)
        overlay = (rgb*(1-.55*cam[...,None])+heat*.55*cam[...,None]).clip(0,255).astype(np.uint8)
        page.save(directory / f"{number}-page.png")
        Image.fromarray(overlay).save(directory / f"{number}-gradcam.png")
        explanation = text_contributions(text_model, texts[i], LABELS[winner], LABELS[rival]) if available[i] else None
        result = {"example": number, "actual": row["label"], "prediction": LABELS[winner],
                  "runner_up": LABELS[rival], "calibrated_confidence": float(p[i,winner]),
                  "routing": "auto_archive_candidate" if accepted[i] else "review",
                  "ocr_usable": bool(available[i]), "text_explanation": explanation}
        (directory / f"{number}.json").write_text(json.dumps(result, indent=2))
        def features(key):
            if explanation is None:
                return "Unavailable OCR; image-only fallback."
            return ", ".join(f"{escape(r['feature'])} ({r['contribution']:+.3f})"
                             for r in explanation[key]) or "None"
        sections.append(f'<section><h2>Example {number}: {escape(result["prediction"])} '
                        f'({result["calibrated_confidence"]:.1%})</h2>'
                        f'<p>Actual: {escape(result["actual"])} | Routing: {result["routing"]}</p>'
                        f'<img src="{number}-page.png" alt="Page"> '
                        f'<img src="{number}-gradcam.png" alt="Grad-CAM">'
                        f'<p>Text features supporting target vs {escape(result["runner_up"])}: {features("supporting")}</p>'
                        f'<p>Opposing features: {features("opposing")}</p></section>')
    (directory / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Private explanations</title>'
        '<style>body{font:16px system-ui;max-width:900px;margin:auto;padding:20px}'
        'section{border-bottom:1px solid #bbb;padding:16px}img{max-width:45%;width:192px}</style>'
        '<h1>DocuFlow validation explanations</h1><p>Private local examples. Grad-CAM explains '
        'the visual branch for the fused target; text coefficients explain a linear margin contrast. '
        'Neither proves causality or explains the complete nonlinear fusion.</p>'+ "".join(sections)+"</html>")
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/tobacco3482"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/dl-baseline-v1/resnet18.pt"))
    parser.add_argument("--text-model", type=Path, default=Path("artifacts/multimodal-v1/text_svm.joblib"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/trustworthy-v1"))
    parser.add_argument("--device", choices=("auto","cpu","mps","cuda"), default="auto")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output exists; use a new --out path")
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    engine = str(pytesseract.get_tesseract_version())
    if engine != "5.5.5":
        parser.error("Use the frozen OCR engine version 5.5.5")
    rows = load_partitions(args.root)["validation"]
    device = select_device(args.device)
    visual_model = load_visual(args.checkpoint, device)
    text_model = load_text(args.text_model)
    texts, statuses, hits = collect_ocr(args.root, rows, args.root/"ocr_cache/v1", 2, engine)
    if "failed" in statuses:
        raise RuntimeError("OCR failed; retry rather than changing frozen validation input")
    available = np.array([usable(t) for t in texts])
    if int(available.sum()) != 336:
        raise ValueError("Validation OCR coverage differs from frozen experiment")
    logits = visual_logits(visual_model, args.root, rows, device)
    margins = text_model.decision_function(texts)
    scores = fuse_scores(logits, margins, available, VISUAL_WEIGHT)
    targets = np.array([LABELS.index(r["label"]) for r in rows])
    base = evaluate([LABELS[i] for i in targets], [LABELS[i] for i in scores.argmax(1)], LABELS)
    if not np.isclose(base["macro_f1"], 0.8859949608454212, atol=1e-8, rtol=0):
        raise ValueError("Frozen validation score differs; investigate before calibration")
    crossfit = crossfit_temperature(scores, targets)
    temperature = fit_temperature(scores, targets)
    calibrated = temperature_scale(scores, temperature)
    if not np.array_equal(scores.argmax(1), calibrated.argmax(1)):
        raise RuntimeError("Temperature scaling unexpectedly changed predictions")
    chosen, trials = choose_threshold(calibrated, targets, available)
    accepted = route_predictions(calibrated, available, chosen["threshold"])
    args.out.mkdir(parents=True)
    policy = {"version":"trustworthy-v1", "manifest_sha256":FROZEN_SHA256,
              "visual_checkpoint_sha256":RESNET_SHA256, "text_artifact_sha256":TEXT_SHA256,
              "visual_weight":VISUAL_WEIGHT, "text_weight":1-VISUAL_WEIGHT,
              "ocr_version":OCR_VERSION,"ocr_engine_version":engine,
              "temperature":temperature,"threshold":chosen["threshold"],
              "missing_ocr_requires_review":True,"target_wilson_lower":0.90,"min_accepted":50}
    (args.out/"policy.json").write_text(json.dumps(policy,indent=2,sort_keys=True))
    report = {"benchmark":"tobacco3482-clean-v1","manifest_sha256":FROZEN_SHA256,
              "test_evaluated":False,"validation_count":len(rows),"device":str(device),
              "ocr_cache_hits":hits,"ocr_usable":int(available.sum()),
              "fusion_validation":base,"temperature":temperature,
              "uncalibrated":calibration_metrics(scores,targets),
              "calibrated_in_sample":calibration_metrics(calibrated,targets),
              "calibrated_crossfit":calibration_metrics(crossfit,targets),
              "threshold_selected":chosen,"threshold_trials":trials,
              "policy_sha256":digest(args.out/"policy.json"),
              "policy":policy}
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    n = explanation_examples(args.root,rows,texts,available,calibrated,accepted,
                             visual_model,text_model,device,args.out)
    print(f"Generated {n} private explanation examples.",flush=True)
    print(json.dumps({"temperature":temperature,"threshold_selected":chosen,
                      "results":str(args.out/"metrics.json")},indent=2),flush=True)


if __name__ == "__main__":
    main()
