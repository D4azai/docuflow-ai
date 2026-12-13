"""Public response contract for one-page classification."""
from typing import Literal

from pydantic import BaseModel, Field

Label = Literal["ADVE", "Email", "Form", "Letter", "Memo", "News", "Note", "Report", "Resume", "Scientific"]


class ClassScoreResponse(BaseModel):
    label: Label
    confidence: float = Field(ge=0, le=1)


class TextFeature(BaseModel):
    feature: str
    contribution: float


class TextExplanation(BaseModel):
    target: Label
    rival: Label
    intercept_difference: float
    margin_difference: float
    supporting: list[TextFeature]
    opposing: list[TextFeature]


class ExplanationResponse(BaseModel):
    visual_heatmap_png_base64: str
    visual_target: Label
    text: TextExplanation | None
    scope: str


class PredictionResponse(BaseModel):
    model_version: str
    label: Label
    confidence: float = Field(ge=0, le=1)
    scores: list[ClassScoreResponse] = Field(min_length=10, max_length=10)
    visual_label: Label
    text_label: Label | None
    ocr_status: Literal["usable", "short_or_empty", "failed"]
    ocr_word_count: int = Field(ge=0)
    routing: Literal["auto_archive_candidate", "review"]
    review_reasons: list[str]
    elapsed_ms: float = Field(ge=0)
    explanation: ExplanationResponse | None = None


class ReadinessResponse(BaseModel):
    status: Literal["ready", "unavailable"]
    inference: Literal["ready", "disabled", "load_failed"]
    model_version: str | None = None
