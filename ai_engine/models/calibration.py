"""Post-hoc temperature scaling and conservative selective classification."""
import math

import numpy as np
from scipy.optimize import minimize_scalar

from ai_engine.models.fusion import softmax


def temperature_scale(scores, temperature):
    scores = np.asarray(scores, dtype=np.float64)
    if (scores.ndim != 2 or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores.sum(axis=1) <= 0).any()
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Invalid scores or temperature")
    return softmax(np.log(np.clip(scores, 1e-15, None)) / temperature)


def fit_temperature(scores, targets):
    targets = np.asarray(targets, dtype=int)
    def objective(log_t):
        p = temperature_scale(scores, math.exp(log_t))
        return float(-np.log(np.clip(p[np.arange(len(targets)), targets], 1e-15, 1)).mean())
    result = minimize_scalar(objective, bounds=(-3, 3), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimization failed")
    return float(math.exp(result.x))


def calibration_metrics(p, targets, bins=10):
    p = np.asarray(p)
    targets = np.asarray(targets, dtype=int)
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == targets
    reliability = []
    for i in range(bins):
        low, high = i / bins, (i + 1) / bins
        mask = (conf >= low) & ((conf <= high) if i == bins-1 else (conf < high))
        if mask.any():
            reliability.append({"lower": low, "upper": high, "count": int(mask.sum()),
                                "confidence": float(conf[mask].mean()),
                                "accuracy": float(correct[mask].mean())})
    return {
        "nll": float(-np.log(np.clip(p[np.arange(len(targets)), targets], 1e-15, 1)).mean()),
        "brier": float(np.square(p - np.eye(p.shape[1])[targets]).sum(axis=1).mean()),
        "ece": float(sum(r["count"] / len(targets) * abs(r["confidence"] - r["accuracy"])
                         for r in reliability)),
        "mean_confidence": float(conf.mean()), "accuracy": float(correct.mean()),
        "reliability": reliability,
    }


def wilson_lower(correct, total, z=1.96):
    if not total:
        return 0.0
    p = correct / total
    return float((p + z*z/(2*total) - z*math.sqrt(p*(1-p)/total + z*z/(4*total*total)))
                 / (1+z*z/total))


def route_predictions(p, available, threshold):
    """No OCR means review, even if the image branch predicts confidently."""
    p = np.asarray(p)
    available = np.asarray(available, dtype=bool)
    if available.shape != (len(p),):
        raise ValueError("Availability shape mismatch")
    if threshold is None:
        return np.zeros(len(p), dtype=bool)
    return available & (p.max(axis=1) >= threshold)


def selective_metrics(p, targets, available, threshold):
    accepted = route_predictions(p, available, threshold)
    correct = p.argmax(axis=1) == np.asarray(targets)
    n, k = int(accepted.sum()), int((accepted & correct).sum())
    return {"threshold": threshold, "accepted": n, "review": len(p)-n,
            "coverage": n/len(p), "accepted_correct": k, "accepted_errors": n-k,
            "accepted_accuracy": k/n if n else None,
            "selective_risk": (n-k)/n if n else None,
            "wilson_lower_95": wilson_lower(k, n)}


def choose_threshold(p, targets, available, target=0.90, min_accepted=50):
    # Fixed grid; lower bound is a screening heuristic, not a guarantee after selection.
    trials = [selective_metrics(p, targets, available, float(t)/100)
              for t in range(50, 100, 5)] + [
                  selective_metrics(p, targets, available, 0.99)]
    eligible = [r for r in trials if r["accepted"] >= min_accepted
                and r["wilson_lower_95"] >= target]
    chosen = max(eligible, key=lambda r: r["accepted"]) if eligible else (
        selective_metrics(p, targets, available, None))
    return chosen, trials
