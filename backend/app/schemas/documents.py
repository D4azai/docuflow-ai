from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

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
