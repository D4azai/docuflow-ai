"""Local branch-level explanations for a specified fused prediction."""
import numpy as np
import torch
from torch.nn import functional as F


def gradcam(model, normalized_image, class_index):
    """Positive Grad-CAM on ResNet layer4; returns a letterboxed heatmap in [0,1]."""
    if normalized_image.shape[0] != 1:
        raise ValueError("Explain one image at a time")
    activations = []
    handle = model.layer4.register_forward_hook(lambda _m, _i, out: activations.append(out))
    try:
        model.eval()
        with torch.enable_grad():
            x = normalized_image.detach().clone().requires_grad_(True)
            logits = model(x)
            feature = activations[0]
            grad, = torch.autograd.grad(logits[0, class_index], feature)
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = (weights * feature).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
            cam = cam / cam.amax().clamp_min(1e-12)
            return cam[0, 0].detach().cpu().numpy()
    finally:
        handle.remove()


def text_contributions(model, text, target, rival, limit=12):
    """Exact linear margin difference, with top positive and negative feature contributions."""
    clf = model.named_steps["classifier"]
    features = model.named_steps["features"]
    classes = list(clf.classes_)
    a, b = classes.index(target), classes.index(rival)
    x = features.transform([text]).tocsr()
    names = features.get_feature_names_out()
    if len(classes) == 2:
        # Binary LinearSVC stores one signed decision function.
        delta = clf.coef_[0] * (2 if a == 1 else -2)
        bias = float(clf.intercept_[0] * (2 if a == 1 else -2))
    else:
        delta = clf.coef_[a] - clf.coef_[b]
        bias = float(clf.intercept_[a] - clf.intercept_[b])
    values = x.data * delta[x.indices]
    entries = [{"feature": str(names[i]), "contribution": float(v)}
               for i, v in zip(x.indices, values) if v != 0]
    return {"target": target, "rival": rival, "intercept_difference": bias,
            "margin_difference": float(values.sum()+bias),
            "supporting": sorted((r for r in entries if r["contribution"] > 0),
                                 key=lambda r: -r["contribution"])[:limit],
            "opposing": sorted((r for r in entries if r["contribution"] < 0),
                               key=lambda r: r["contribution"])[:limit]}
