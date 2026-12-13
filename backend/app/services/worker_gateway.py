"""Service-role-only access to the queue and private originals."""
import asyncio
from uuid import UUID

import httpx
from pydantic import BaseModel, Field, ValidationError

from backend.app.services.classification import MAX_UPLOAD_BYTES
from backend.app.services.supabase import BUCKET, SupabaseGateway, UpstreamFailure


class IntegrityMismatch(Exception):
    """The stored file does not match the reserved metadata."""


class ClaimedJob(BaseModel):
    job_id: UUID
    document_id: UUID
    owner_id: UUID
    lease_token: UUID = Field(repr=False)
    size_bytes: int = Field(ge=1, le=MAX_UPLOAD_BYTES)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: str
    attempts: int = Field(ge=1, le=10)


class WorkerGateway(SupabaseGateway):
    async def _rpc(self, name, payload):
        response = await self._request("POST", f"rest/v1/rpc/{name}",
                                       headers=self._admin_headers(), json=payload)
        return self._json(response)

    async def claim(self):
        result = await self._rpc("docuflow_claim_job", {})
        if result is None:
            return None
        try:
            return ClaimedJob.model_validate(result)
        except ValidationError as exc:
            raise UpstreamFailure("Invalid job response") from exc

    async def download(self, job: ClaimedJob) -> bytes:
        key = f"{job.owner_id}/{job.document_id}/original"
        data = bytearray()
        try:
            async with asyncio.timeout(60):
                async with self._client.stream(
                    "GET", f"storage/v1/object/authenticated/{BUCKET}/{key}",
                    headers={**self._admin_headers(), "Accept-Encoding": "identity"},
                ) as response:
                    if not response.is_success:
                        raise UpstreamFailure("Original unavailable")
                    async for chunk in response.aiter_bytes(chunk_size=65536):
                        if len(data) + len(chunk) > job.size_bytes:
                            raise IntegrityMismatch("Unexpected original size")
                        data.extend(chunk)
        except (httpx.RequestError, TimeoutError) as exc:
            raise UpstreamFailure("Original download failed") from exc
        if len(data) != job.size_bytes:
            raise IntegrityMismatch("Unexpected original size")
        return bytes(data)

    async def finish(self, job, prediction):
        return await self._transition("docuflow_finish_job", job, {"p_result": prediction})

    async def fail(self, job, code, retry):
        return await self._transition("docuflow_fail_job", job,
                                      {"p_error_code": code, "p_retry": retry})

    async def _transition(self, name, job, extra):
        result = await self._rpc(name, {"p_job_id": str(job.job_id),
                                        "p_lease_token": str(job.lease_token), **extra})
        if type(result) is not bool:
            raise UpstreamFailure("Invalid transition response")
        return result
