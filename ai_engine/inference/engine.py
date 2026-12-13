"""Reusable, local single-page inference. No fitting, persistence or network calls."""
import base64
import warnings
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter

import joblib
import numpy as np
import pytesseract
import torch
from PIL import Image, UnidentifiedImageError

from ai_engine.features.text import OCR_VERSION, TEXT_VERSION, extract_text
from ai_engine.inference.policy import (
    LABELS,
    MANIFEST_SHA256,
    MODEL_VERSION,
    OCR_ENGINE_VERSION,
    load_release,
)
from ai_engine.inference.schemas import ClassScore, Prediction
from ai_engine.models.calibration import route_predictions, temperature_scale
from ai_engine.models.explain import gradcam, text_contributions
from ai_engine.models.fusion import fuse_scores
from ai_engine.models.visual import RESNET_VERSION, make_resnet, normalize
from ai_engine.preprocessing.document import PREPROCESSING_VERSION, prepare_page

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000
FORMATS = {"JPEG", "PNG", "TIFF"}


class InvalidDocument(ValueError):
    """Unsupported, oversized or malformed input."""


def decode_image(data: bytes):
    if not data or len(data) > MAX_BYTES:
        raise InvalidDocument("Image must contain 1 byte to 20 MiB")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                if source.format not in FORMATS:
                    raise InvalidDocument("Only JPEG, PNG and single-page TIFF are supported")
                if source.width * source.height > MAX_PIXELS:
                    raise InvalidDocument("Image exceeds 25 million pixels")
                if getattr(source, "n_frames", 1) != 1:
                    raise InvalidDocument("Multi-page images are not supported")
                source.load()
                return source.copy()
    except (UnidentifiedImageError, OSError, SyntaxError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidDocument("Invalid or unsafe image") from exc


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if name not in {"cpu", "cuda", "mps"}:
        raise ValueError("Unknown device")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    return torch.device(name)


def png_base64(page, cam):
    rgb = np.asarray(page.convert("RGB"), dtype=float)
    heat = np.stack([np.full_like(cam, 255), 255*(1-cam), np.zeros_like(cam)], axis=-1)
    image = Image.fromarray((rgb*(1-.55*cam[...,None])+heat*.55*cam[...,None])
                            .clip(0,255).astype(np.uint8))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decide(logits, margins, available, release):
    logits = np.asarray(logits)
    margins = np.asarray(margins)
    if logits.shape != (1,len(LABELS)) or margins.shape != logits.shape:
        raise ValueError("Unexpected inference score dimensions")
    scores = fuse_scores(logits,margins,[available],release.visual_weight)
    p = temperature_scale(scores,release.temperature)
    order = np.argsort(-p[0], kind="stable")
    accepted = bool(route_predictions(p,[available],release.threshold)[0])
    return p[0], order, accepted


class InferenceEngine:
    """Load verified models once per process; serialize OCR/model access for safe hooks."""

    def __init__(self, release, visual, text_model, device, ocr=extract_text):
        self.release = release
        self.visual = visual
        self.text_model = text_model
        self.device = device
        self.ocr = ocr
        self._lock = Lock()

    @classmethod
    def from_artifacts(cls, root: Path, device="auto"):
        release = load_release(root)
        if str(pytesseract.get_tesseract_version()) != OCR_ENGINE_VERSION:
            raise ValueError("Release requires Tesseract 5.5.5")
        if "eng" not in pytesseract.get_languages(config=""):
            raise ValueError("English OCR data unavailable")
        device = choose_device(device)
        ckpt = torch.load(release.visual_path,map_location="cpu",weights_only=True)
        expected = {"family":"resnet18","architecture":RESNET_VERSION,
                    "labels":list(LABELS),"manifest_sha256":MANIFEST_SHA256,
                    "preprocessing_version":PREPROCESSING_VERSION}
        if any(ckpt.get(k) != v for k,v in expected.items()):
            raise ValueError("Visual checkpoint metadata mismatch")
        visual = make_resnet(pretrained=False)
        visual.load_state_dict(ckpt["state_dict"])
        visual.to(device).eval()
        # Only load the trusted release artifact after checksum verification.
        artifact = joblib.load(release.text_path)
        expected = {"labels":list(LABELS),"manifest_sha256":MANIFEST_SHA256,
                    "ocr_version":OCR_VERSION,"text_version":TEXT_VERSION}
        if any(artifact.get(k) != v for k,v in expected.items()):
            raise ValueError("Text checkpoint metadata mismatch")
        text_model = artifact["model"]
        if list(text_model.classes_) != list(LABELS):
            raise ValueError("Unexpected class order")
        return cls(release,visual,text_model,device)

    def predict(self, data: bytes, explain=False) -> Prediction:
        started = perf_counter()
        image = decode_image(data)
        # A single shared model cannot safely run Grad-CAM hooks concurrently.
        with self._lock:
            page = prepare_page(image)
            pixels = torch.from_numpy(np.array(page,dtype=np.uint8)).view(1,1,256,192)
            x = normalize(pixels.to(self.device),"resnet18")
            with torch.inference_mode():
                logits = self.visual(x).cpu().numpy()
            try:
                text = self.ocr(image)
                status = "usable" if len(text.split()) >= 3 else "short_or_empty"
            except (RuntimeError,pytesseract.TesseractError,pytesseract.TesseractNotFoundError):
                text,status = "","failed"
            available = status == "usable"
            margins = (self.text_model.decision_function([text]) if available
                       else np.zeros((1,len(LABELS))))
            p,order,accepted = decide(logits,margins,available,self.release)
            winner,rival = int(order[0]),int(order[1])
            reasons = []
            if not available:
                reasons.append("ocr_failed" if status == "failed" else "ocr_insufficient")
            if p[winner] < self.release.threshold:
                reasons.append("low_confidence")
            explanation = None
            if explain:
                cam = gradcam(self.visual,x,winner)
                explanation = {
                    "visual_heatmap_png_base64":png_base64(page,cam),
                    "visual_target":LABELS[winner],
                    "text":text_contributions(self.text_model,text,LABELS[winner],LABELS[rival])
                    if available else None,
                    "scope":"Branch attributions; not a causal explanation of full fusion",
                }
            return Prediction(
                MODEL_VERSION,LABELS[winner],float(p[winner]),
                tuple(ClassScore(LABELS[i],float(p[i])) for i in order),
                LABELS[int(logits.argmax(1)[0])],
                LABELS[int(margins.argmax(1)[0])] if available else None,
                status,len(text.split()),
                "auto_archive_candidate" if accepted else "review",
                tuple(reasons),(perf_counter()-started)*1000,explanation,
            )
