"""Decision-level fusion; scores are NOT calibrated probabilities."""
import numpy as np


def softmax(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected finite 2-D scores")
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def fuse_scores(visual_logits, text_margins, text_available, visual_weight):
    if not 0 <= visual_weight <= 1:
        raise ValueError("Weight must be in [0, 1]")
    visual, text = softmax(visual_logits), softmax(text_margins)
    available = np.asarray(text_available, dtype=bool)
    if visual.shape != text.shape or available.shape != (len(visual),):
        raise ValueError("Mismatched modalities")
    scores = visual_weight * visual + (1 - visual_weight) * text
    # Empty or unusable OCR: fall back to image-only classification.
    scores[~available] = visual[~available]
    return scores
