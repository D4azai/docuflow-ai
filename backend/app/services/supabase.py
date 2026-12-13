"""Minimal async Auth, PostgREST and Storage adapter. Never forward user tokens as admin."""
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID

import httpx

from backend.app.core.settings import Settings

BUCKET = "docuflow-originals"
DOCUMENT_FIELDS = ("id,original_name,media_type,size_bytes,sha256,status,"
                   "final_category,created_at,updated_at,archived_at")
RESULT_FIELDS = ("id,document_id,model_version,predicted_category,confidence,scores,"
                 "visual_category,text_category,ocr_status,ocr_word_count,routing,"
                 "review_reasons,elapsed_ms,created_at")


class InvalidSession(Exception):
    pass


class UpstreamFailure(Exception):
    pass


@dataclass(frozen=True)
class Session:
    user_id: UUID
    token: str


class SupabaseGateway:
    def __init__(self, settings: Settings, transport=None):
        url = urlsplit(settings.supabase_url)
        if (url.scheme != "https" or not url.hostname
                or not url.hostname.endswith(".supabase.co")
                or url.netloc != url.hostname or url.path not in ("", "/")
                or url.query or url.fragment):
            raise ValueError("Expected hosted Supabase HTTPS project URL")
        if not settings.supabase_publishable_key.startswith("sb_publishable_"):
            raise ValueError("Expected Supabase publishable key")
        if not settings.supabase_secret_key.startswith("sb_secret_"):
            raise ValueError("Expected Supabase server secret key")
        self._publishable = settings.supabase_publishable_key
        self._secret = settings.supabase_secret_key
        self._client = httpx.AsyncClient(
            base_url=settings.supabase_url.rstrip("/")+"/",
            timeout=httpx.Timeout(30, connect=5), follow_redirects=False,
            trust_env=False, transport=transport,
        )

    async def close(self):
        await self._client.aclose()

    def _user_headers(self, token):
        return {"apikey": self._publishable, "Authorization": f"Bearer {token}"}

    def _admin_headers(self):
        return {"apikey": self._secret}

    async def _request(self, method, path, *, headers, **kwargs):
        try:
            response = await self._client.request(method, path, headers=headers, **kwargs)
        except httpx.RequestError as exc:
            raise UpstreamFailure("Supabase unavailable") from exc
        return response

    @staticmethod
    def _json(response):
        if not response.is_success:
            raise UpstreamFailure("Supabase operation failed")
        try:
            return response.json()
        except ValueError as exc:
            raise UpstreamFailure("Invalid Supabase response") from exc

    async def authenticate(self, token: str) -> Session:
        r = await self._request("GET", "auth/v1/user", headers=self._user_headers(token))
        if r.status_code in (401, 403):
            raise InvalidSession("Invalid or expired access token")
        user = self._json(r)
        try:
            if user.get("role") != "authenticated" or user.get("is_anonymous", False):
                raise InvalidSession("A registered user is required")
            return Session(UUID(user["id"]), token)
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidSession("Invalid user identity") from exc

    async def list_documents(self, session, limit, offset):
        r = await self._request("GET", "rest/v1/documents",
            headers=self._user_headers(session.token),
            params={"select": DOCUMENT_FIELDS, "owner_id": f"eq.{session.user_id}",
                    "order": "created_at.desc,id.desc", "limit": limit, "offset": offset})
        return self._json(r)

    async def get_document(self, session, document_id):
        r = await self._request("GET", "rest/v1/documents",
            headers=self._user_headers(session.token),
            params={"select": DOCUMENT_FIELDS, "owner_id": f"eq.{session.user_id}",
                    "id": f"eq.{document_id}", "limit": 1})
        rows = self._json(r)
        return rows[0] if rows else None

    async def get_results(self, session, document_id):
        r = await self._request("GET", "rest/v1/classification_results",
            headers=self._user_headers(session.token),
            params={"select": RESULT_FIELDS, "document_id": f"eq.{document_id}",
                    "order": "created_at.desc,id.desc", "limit": 20})
        return self._json(r)

    async def reserve_document(self, session, document_id, name, media, size, digest):
        r = await self._request("POST", "rest/v1/documents",
            headers={**self._admin_headers(), "Prefer": "return=minimal"},
            json={"id": str(document_id), "owner_id": str(session.user_id),
                  "original_name": name, "media_type": media, "size_bytes": size,
                  "sha256": digest, "status": "uploading"})
        if not r.is_success:
            raise UpstreamFailure("Document reservation failed")

    async def upload_original(self, session, document_id, media, data):
        key = f"{session.user_id}/{document_id}/original"
        r = await self._request("POST", f"storage/v1/object/{BUCKET}/{key}",
            headers={**self._admin_headers(), "Content-Type": media, "x-upsert": "false"},
            content=data)
        if not r.is_success:
            raise UpstreamFailure("Original upload failed")

    async def enqueue(self, session, document_id):
        r = await self._request("POST", "rest/v1/rpc/docuflow_enqueue_uploaded",
            headers=self._admin_headers(),
            json={"p_document_id": str(document_id), "p_owner_id": str(session.user_id)})
        try:
            return UUID(self._json(r))
        except (ValueError, TypeError, AttributeError) as exc:
            raise UpstreamFailure("Invalid job response") from exc


    async def review_document(self, session, document_id, review):
        response = await self._request("POST", "rest/v1/rpc/docuflow_review_document",
            headers=self._admin_headers(),
            json={"p_document_id": str(document_id), "p_owner_id": str(session.user_id),
                  "p_result_id": str(review.result_id), "p_decision": review.decision,
                  "p_category": review.category, "p_reason": review.reason})
        result = self._json(response)
        if not isinstance(result, dict):
            raise UpstreamFailure("Invalid review response")
        return result

    async def get_reviews(self, session, document_id):
        response = await self._request("GET", "rest/v1/document_reviews",
            headers=self._user_headers(session.token),
            params={"select": "id,result_id,reviewer_id,decision,selected_category,reason,created_at",
                    "document_id": f"eq.{document_id}", "order": "created_at.desc,id.desc",
                    "limit": 100})
        return self._json(response)

    async def list_archive(self, session, category, limit, offset):
        params = {"select": DOCUMENT_FIELDS, "owner_id": f"eq.{session.user_id}",
                  "status": "eq.archived", "order": "archived_at.desc,id.desc",
                  "limit": limit, "offset": offset}
        if category is not None:
            params["final_category"] = f"eq.{category}"
        response = await self._request("GET", "rest/v1/documents",
            headers=self._user_headers(session.token), params=params)
        return self._json(response)
