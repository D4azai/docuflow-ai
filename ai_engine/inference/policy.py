"""Frozen release configuration and artifact integrity verification."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

LABELS = ("ADVE", "Email", "Form", "Letter", "Memo", "News", "Note", "Report", "Resume", "Scientific")
MODEL_VERSION = "docuflow-multimodal-v1"
MANIFEST_SHA256 = "e721eca6eaf545b934410656ce70d9bde2b3593cc891a96a160246d067edc7b1"
POLICY_SHA256 = "bd11922289c65eba21c36a8a181d6ec819a65e78879d5091acfb8f9acb63a4e1"
VISUAL_SHA256 = "1afdcfa6260611eb8f35b465f4a6103ac7c9cc82f86eef21c5eab4e3418e69ce"
TEXT_SHA256 = "c53c87c6efab5159a1655de958102b29340562edb5da367663856040bdd4f81d"
OCR_ENGINE_VERSION = "5.5.5"


def verified(path: Path, expected: str) -> Path:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Release checksum mismatch: {path.name}")
    return path


@dataclass(frozen=True)
class Release:
    visual_path: Path
    text_path: Path
    policy_path: Path
    visual_weight: float
    temperature: float
    threshold: float


def load_release(root: Path) -> Release:
    policy_path = verified(root / "trustworthy-v1/policy.json", POLICY_SHA256)
    policy = json.loads(policy_path.read_text())
    expected = {
        "version": "trustworthy-v1",
        "manifest_sha256": MANIFEST_SHA256,
        "visual_checkpoint_sha256": VISUAL_SHA256,
        "text_artifact_sha256": TEXT_SHA256,
        "visual_weight": 0.25,
        "text_weight": 0.75,
        "temperature": 0.32478013885673773,
        "threshold": 0.7,
        "ocr_version": "tesseract-eng-psm3-gray-max2400-v1",
        "ocr_engine_version": OCR_ENGINE_VERSION,
        "missing_ocr_requires_review": True,
    }
    if any(policy.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible release policy")
    return Release(
        verified(root / "dl-baseline-v1/resnet18.pt", VISUAL_SHA256),
        verified(root / "multimodal-v1/text_svm.joblib", TEXT_SHA256),
        policy_path, policy["visual_weight"], policy["temperature"], policy["threshold"],
    )
