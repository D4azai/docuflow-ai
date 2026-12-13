from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.schemas.prediction import ClassScoreResponse, Label


class DocumentResponse(BaseModel):
    id: UUID
    original_name: str
    media_type: str
    size_bytes: int
    sha256: str
    status: Literal["uploading", "queued", "processing", "review_required",
                    "archive_candidate", "archived", "rejected", "failed"]
    final_category: Label | None
    created_at: datetime
    updated_at: datetime
    archived_at: datetime | None


class UploadResponse(BaseModel):
    document_id: UUID
    job_id: UUID
    status: Literal["queued"] = "queued"


class StoredResult(BaseModel):
    id: UUID
    document_id: UUID
    model_version: str
    predicted_category: Label
    confidence: float = Field(ge=0, le=1)
    scores: list[ClassScoreResponse]
    visual_category: Label
    text_category: Label | None
    ocr_status: str
    ocr_word_count: int
    routing: Literal["auto_archive_candidate", "review"]
    review_reasons: list[str]
    elapsed_ms: float
    created_at: datetime


class DocumentDetail(DocumentResponse):
    results: list[StoredResult]


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    result_id: UUID
    decision: Literal["approve", "correct", "reject"]
    category: Label | None = None
    reason: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def validate_decision(self):
        if (self.decision == "correct") != (self.category is not None):
            raise ValueError("Only a correction requires a category")
        return self


class ReviewResponse(BaseModel):
    review_id: UUID
    document_id: UUID
    status: Literal["archived", "rejected"]
    final_category: Label | None


class ReviewHistory(BaseModel):
    id: UUID
    result_id: UUID
    reviewer_id: UUID
    decision: Literal["approve", "correct", "reject"]
    selected_category: Label | None
    reason: str | None
    created_at: datetime
