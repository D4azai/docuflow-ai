"""Train custom CNN and ImageNet ResNet-18 on frozen training/validation data."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import platform
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ai_engine.models.visual import (
    CNN_VERSION, RESNET_VERSION, make_cnn, make_resnet, normalize, training_mode,
)
from ai_engine.preprocessing.document import PREPROCESSING_VERSION, prepare_page
from research.dataset.acquire import digest, safe_name
from research.training.ml_baselines import FROZEN_SHA256, LABELS, SEED, evaluate, load_partitions


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable; use --device cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; use --device cpu")
    return torch.device(requested)


def load_pixels(root, rows):
    pixels, targets = [], []
    for i, row in enumerate(rows):
        if row["split"] not in ("train", "validation"):
            raise ValueError("Test image access is forbidden during training")
        path = root / "images" / safe_name(row["path"])
        if not path.resolve().is_relative_to((root / "images").resolve()):
            raise ValueError("Unsafe image path")
        if digest(path) != row["sha256"]:
            raise ValueError(f"Image changed since audit: {row['path']}")
        with Image.open(path) as image:
            pixels.append(np.array(prepare_page(image), dtype=np.uint8))
        targets.append(LABELS.index(row["label"]))
        if (i + 1) % 250 == 0 or i + 1 == len(rows):
            print(f"Prepared {i + 1}/{len(rows)} pages", flush=True)
    return TensorDataset(torch.from_numpy(np.stack(pixels)).unsqueeze(1),
                         torch.tensor(targets, dtype=torch.long))


def weights_for(targets):
    counts = torch.bincount(targets, minlength=len(LABELS)).float()
    if (counts == 0).any():
        raise ValueError("Missing training class")
    return len(targets) / (len(LABELS) * counts)


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def run_epoch(model, loader, family, device, loss_fn, optimizer=None):
    if optimizer is None:
        model.eval()
    else:
        training_mode(model, family)
    labels, predicted = [], []
    total_loss, total_weight = 0.0, 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for pixels, y in loader:
            x = normalize(pixels.to(device), family)
            y = y.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            batch_weight = float(loss_fn.weight[y].sum().detach().cpu())
            total_loss += float(loss.detach().cpu()) * batch_weight
            total_weight += batch_weight
            labels.extend(y.detach().cpu().tolist())
            predicted.extend(logits.detach().argmax(1).cpu().tolist())
    if not total_weight:
        raise ValueError("Empty partition")
    metrics = evaluate([LABELS[i] for i in labels],
                       [LABELS[i] for i in predicted], LABELS)
    return total_loss / total_weight, metrics


def fit_family(family, train, val, device, epochs, patience, batch_size, out):
    seed_all(SEED)
    if family == "cnn":
        model = make_cnn()
        lr, architecture = 0.001, CNN_VERSION
    else:
        model = make_resnet(pretrained=True)
        lr, architecture = 0.0001, RESNET_VERSION
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0001)
    loss_fn = nn.CrossEntropyLoss(weight=weights_for(train.tensors[1]).to(device))
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=0)
    history, best, best_state, stale = [], None, None, 0
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, family, device, loss_fn, optimizer)
        val_loss, val_metrics = run_epoch(model, val_loader, family, device, loss_fn)
        record = {"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                  "train_accuracy": train_metrics["accuracy"], "train_macro_f1": train_metrics["macro_f1"],
                  "validation_accuracy": val_metrics["accuracy"], "validation_macro_f1": val_metrics["macro_f1"]}
        history.append(record)
        print(f"{family} epoch {epoch}/{epochs} | train loss {train_loss:.4f} | "
              f"val accuracy {val_metrics['accuracy']:.4f} | val macro F1 {val_metrics['macro_f1']:.4f}",
              flush=True)
        if best is None or val_metrics["macro_f1"] > best["macro_f1"]:
            best = {"best_epoch": epoch, **val_metrics}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"{family}: early stopping", flush=True)
                break
    sync(device)
    fit_seconds = perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    # Forward-only batch timing, with normalized inputs already on device.
    times = []
    with torch.inference_mode():
        first = next(iter(val_loader))[0]
        model(normalize(first.to(device), family))
        sync(device)
        for x, _ in val_loader:
            x = normalize(x.to(device), family)
            sync(device)
            t = perf_counter()
            model(x)
            sync(device)
            times.append(perf_counter() - t)
    path = out / f"{family}.pt"
    torch.save({"state_dict": best_state, "family": family, "architecture": architecture,
                "labels": LABELS, "manifest_sha256": FROZEN_SHA256,
                "preprocessing_version": PREPROCESSING_VERSION}, path)
    return {**best, "family": family, "architecture": architecture,
            "pretrained_weights": "ImageNet-1K V1 (torchvision)" if family == "resnet18" else None,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "learning_rate": lr, "weight_decay": 0.0001, "epochs_requested": epochs,
            "patience": patience, "batch_size": batch_size, "fit_seconds": fit_seconds,
            "validation_forward_ms_per_page": sum(times) * 1000 / len(val),
            "history": history, "artifact": path.name, "artifact_sha256": digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/tobacco3482"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/dl-baseline-v1"))
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--model", choices=("both", "cnn", "resnet18"), default="both")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error("Epochs, patience and batch size must be positive")
    if args.out.exists():
        parser.error("Output exists; use a new --out directory")
    device = select_device(args.device)
    print(f"Device: {device}", flush=True)
    partitions = load_partitions(args.root)
    t = perf_counter()
    train, val = (load_pixels(args.root, partitions[s]) for s in ("train", "validation"))
    preparation_seconds = perf_counter() - t
    args.out.mkdir(parents=True)
    results = {}
    families = ("cnn", "resnet18") if args.model == "both" else (args.model,)
    report = {"benchmark": "tobacco3482-clean-v1", "manifest_sha256": FROZEN_SHA256,
              "seed": SEED, "device": str(device), "platform": platform.platform(),
              "preprocessing": PREPROCESSING_VERSION, "preparation_seconds": preparation_seconds,
              "counts": {"train": len(train), "validation": len(val)},
              "selection_metric": "validation_macro_f1", "test_evaluated": False,
              "versions": {n: version(n) for n in ("torch", "torchvision", "numpy", "Pillow", "scikit-learn")},
              "selected_by_family": results, "status": "in_progress"}
    for family in families:
        results[family] = fit_family(family, train, val, device, args.epochs,
                                     args.patience, args.batch_size, args.out)
        report["best_validation_family"] = max(results, key=lambda k: results[k]["macro_f1"])
        report["status"] = "completed" if len(results) == len(families) else "partial"
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Results: {args.out / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
