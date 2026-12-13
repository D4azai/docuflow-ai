"""JSON-compatible inference result contract."""
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ClassScore:
    label: str
    confidence: float


@dataclass(frozen=True)
class Prediction:
    model_version: str
    label: str
    confidence: float
    scores: tuple[ClassScore, ...]
    visual_label: str
    text_label: str | None
    ocr_status: str
    ocr_word_count: int
    routing: str
    review_reasons: tuple[str, ...]
    elapsed_ms: float
    explanation: dict[str, Any] | None = None

    def to_dict(self):
        return asdict(self)
