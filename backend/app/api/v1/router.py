import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials
from starlette.concurrency import run_in_threadpool

from ai_engine.inference.policy import MODEL_VERSION
from backend.app.core.auth import bearer, require_session
from backend.app.schemas.prediction import PredictionResponse, ReadinessResponse
from backend.app.services.classification import MAX_UPLOAD_BYTES, InvalidUpload

router = APIRouter()
logger = logging.getLogger(__name__)
MEDIA_TYPES = ("image/jpeg", "image/png", "image/tiff", "application/octet-stream")
PRIVATE_HEADERS = {"Cache-Control": "no-store"}


def error(status: int, code: str, message: str, headers=None):
    return HTTPException(
        status_code=status,
        detail={"code": code, "message": message},
        headers={**PRIVATE_HEADERS, **(headers or {})},
    )


@router.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Liveness only; does not imply model or database readiness."""
    return {"status": "ok"}


@router.get("/ready", tags=["system"], response_model=ReadinessResponse,
            responses={503: {"model": ReadinessResponse}})
def ready(request: Request, response: Response):
    """Model readiness only; does not imply database or storage readiness."""
    state = request.app.state.inference_status
    response.headers.update(PRIVATE_HEADERS)
    if state != "ready":
        response.status_code = 503
    return ReadinessResponse(
        status="ready" if state == "ready" else "unavailable",
        inference=state, model_version=MODEL_VERSION if state == "ready" else None,
    )


async def read_image(request: Request) -> bytes:
    media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media not in MEDIA_TYPES:
        raise error(415, "unsupported_media_type", "Send JPEG, PNG or single-page TIFF bytes.")
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdecimal():
            raise error(400, "invalid_content_length", "Invalid Content-Length.")
        # Bound integer parsing even for unusually large header values.
        if len(length) > 12 or int(length) > MAX_UPLOAD_BYTES:
            raise error(413, "upload_too_large", "Upload limit is 20 MiB.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_UPLOAD_BYTES:
            raise error(413, "upload_too_large", "Upload limit is 20 MiB.")
        data.extend(chunk)
    if not data:
        raise error(400, "empty_upload", "Image body is empty.")
    if length is not None and int(length) != len(data):
        raise error(400, "invalid_content_length", "Body length does not match Content-Length.")
    return bytes(data)


@router.post(
    "/classify", tags=["classification"], response_model=PredictionResponse,
    responses={400: {"description": "Invalid image"}, 413: {"description": "Upload too large"},
               415: {"description": "Unsupported media type"}, 429: {"description": "Engine busy"},
               503: {"description": "Model unavailable"}},
    openapi_extra={"requestBody": {"required": True, "content": {
        media: {"schema": {"type": "string", "format": "binary"}} for media in MEDIA_TYPES
    }}},
)
async def classify(request: Request, response: Response,
                   credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
                   explain: bool = False):
    """Local-only inference. Raw image body, no multipart wrapper. Never archives a document."""
    if request.app.state.supabase_required:
        await require_session(request, credentials)
    service = request.app.state.classifier
    if service is None:
        raise error(503, "model_unavailable", "Classification is unavailable.")
    gate = request.app.state.inference_gate
    if not gate.acquire(blocking=False):
        raise error(429, "engine_busy", "Another document is being processed.", {"Retry-After": "2"})
    try:
        data = await read_image(request)
        try:
            prediction = await run_in_threadpool(service.predict, data, explain=explain)
            result = PredictionResponse.model_validate(prediction.to_dict())
        except InvalidUpload as exc:
            raise error(400, "invalid_image", str(exc)) from exc
        except Exception as exc:
            # Do not log image bytes, OCR text, model paths or exception details.
            logger.error("Classification failed (%s)", type(exc).__name__)
            raise error(500, "inference_failed", "Document classification failed.") from exc
        response.headers.update(PRIVATE_HEADERS)
        return result
    finally:
        gate.release()
