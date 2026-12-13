"""Authenticated persistence and explicit human review endpoints."""
import asyncio
import hashlib
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.security import HTTPAuthorizationCredentials
from starlette.concurrency import run_in_threadpool

from backend.app.api.v1.router import PRIVATE_HEADERS, error, read_image
from backend.app.core.auth import bearer, require_session
from backend.app.schemas.documents import (
    DocumentDetail,
    DocumentResponse,
    ReviewHistory,
    ReviewRequest,
    ReviewResponse,
    UploadResponse,
)
from backend.app.schemas.prediction import Label
from backend.app.services.classification import InvalidUpload
from backend.app.services.supabase import UpstreamFailure
from backend.app.services.uploads import validate_image

router = APIRouter(tags=["documents"])
Credentials = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]


@router.get("/documents", response_model=list[DocumentResponse])
async def list_documents(request: Request, response: Response, credentials: Credentials,
                         limit: int = Query(20, ge=1, le=100),
                         offset: int = Query(0, ge=0, le=10000)):
    session = await require_session(request, credentials)
    try:
        rows = await request.app.state.supabase.list_documents(session, limit, offset)
    except UpstreamFailure as exc:
        raise error(503, "storage_unavailable", "Document service unavailable.") from exc
    response.headers.update(PRIVATE_HEADERS)
    return rows


@router.get("/documents/{document_id}", response_model=DocumentDetail)
async def document_detail(document_id: UUID, request: Request, response: Response,
                          credentials: Credentials):
    session = await require_session(request, credentials)
    gateway = request.app.state.supabase
    try:
        row = await gateway.get_document(session, document_id)
        if row is None:
            raise error(404, "document_not_found", "Document not found.")
        results = await gateway.get_results(session, document_id)
    except UpstreamFailure as exc:
        raise error(503, "storage_unavailable", "Document service unavailable.") from exc
    response.headers.update(PRIVATE_HEADERS)
    return {**row, "results": results}


@router.post("/documents", response_model=UploadResponse, status_code=202,
    openapi_extra={"requestBody": {"required": True, "content": {
        media: {"schema": {"type": "string", "format": "binary"}}
        for media in ("image/jpeg", "image/png", "image/tiff")
    }}})
async def upload_document(request: Request, response: Response, credentials: Credentials,
                          filename: str = Query(min_length=1, max_length=255)):
    session = await require_session(request, credentials)
    if (not filename.strip() or "/" in filename or "\\" in filename
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in filename)):
        raise error(400, "invalid_filename", "Provide a valid filename, not a path.")
    media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media not in ("image/jpeg", "image/png", "image/tiff"):
        raise error(415, "unsupported_media_type", "Send JPEG, PNG or single-page TIFF.")
    gate = request.app.state.upload_gate
    if not gate.acquire(blocking=False):
        raise error(429, "upload_busy", "Another upload is active.", {"Retry-After": "2"})
    try:
        try:
            async with asyncio.timeout(30):
                data = await read_image(request)
        except TimeoutError as exc:
            raise error(408, "upload_timeout", "Upload deadline exceeded.") from exc
        try:
            await run_in_threadpool(validate_image, data, media)
        except InvalidUpload as exc:
            raise error(400, "invalid_image", str(exc)) from exc
        document_id = uuid4()
        gateway = request.app.state.supabase
        try:
            await gateway.reserve_document(session, document_id, filename, media,
                                           len(data), hashlib.sha256(data).hexdigest())
            await gateway.upload_original(session, document_id, media, data)
            job_id = await gateway.enqueue(session, document_id)
        except UpstreamFailure as exc:
            # An ambiguous remote failure may have committed. Never blindly delete or retry.
            raise error(503, "upload_incomplete",
                        f"Upload outcome uncertain. Check document {document_id} before retrying.") from exc
        response.headers.update(PRIVATE_HEADERS)
        return UploadResponse(document_id=document_id, job_id=job_id)
    finally:
        gate.release()


@router.post("/documents/{document_id}/reviews", response_model=ReviewResponse)
async def review_document(document_id: UUID, review: ReviewRequest, request: Request,
                          response: Response, credentials: Credentials):
    session = await require_session(request, credentials)
    try:
        result = await request.app.state.supabase.review_document(session, document_id, review)
    except UpstreamFailure as exc:
        raise error(503, "review_unavailable",
                    "Review outcome uncertain. Reload before retrying.") from exc
    outcome = result.get("outcome")
    if outcome == "not_found":
        raise error(404, "document_not_found", "Document not found.")
    if outcome in ("stale_result", "conflict"):
        raise error(409, "review_conflict", "Review changed or unavailable. Reload the document.")
    if outcome == "invalid_decision":
        raise error(422, "invalid_decision", "Invalid review decision or category.")
    if outcome != "ok":
        raise error(503, "review_unavailable", "Review outcome uncertain. Reload the document.")
    response.headers.update(PRIVATE_HEADERS)
    return result


@router.get("/documents/{document_id}/reviews", response_model=list[ReviewHistory])
async def review_history(document_id: UUID, request: Request, response: Response,
                         credentials: Credentials):
    session = await require_session(request, credentials)
    gateway = request.app.state.supabase
    try:
        if await gateway.get_document(session, document_id) is None:
            raise error(404, "document_not_found", "Document not found.")
        rows = await gateway.get_reviews(session, document_id)
    except UpstreamFailure as exc:
        raise error(503, "storage_unavailable", "Review history unavailable.") from exc
    response.headers.update(PRIVATE_HEADERS)
    return rows


@router.get("/archive", response_model=list[DocumentResponse])
async def list_archive(request: Request, response: Response, credentials: Credentials,
                       category: Label | None = None, limit: int = Query(20, ge=1, le=100),
                       offset: int = Query(0, ge=0, le=10000)):
    session = await require_session(request, credentials)
    try:
        rows = await request.app.state.supabase.list_archive(session, category, limit, offset)
    except UpstreamFailure as exc:
        raise error(503, "storage_unavailable", "Archive unavailable.") from exc
    response.headers.update(PRIVATE_HEADERS)
    return rows
