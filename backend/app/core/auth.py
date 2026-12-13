"""Validate bearer tokens with the project's Auth service, never trust decoded claims."""
from fastapi import Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.app.services.supabase import InvalidSession, UpstreamFailure

bearer = HTTPBearer(auto_error=False)


async def require_session(request: Request, credentials: HTTPAuthorizationCredentials | None):
    from backend.app.api.v1.router import error

    gateway = request.app.state.supabase
    if gateway is None:
        raise error(503, "storage_unavailable", "Document service unavailable.")
    if credentials is None or len(credentials.credentials) > 8192:
        raise error(401, "authentication_required", "Sign in first.", {"WWW-Authenticate": "Bearer"})
    try:
        return await gateway.authenticate(credentials.credentials)
    except InvalidSession as exc:
        raise error(401, "invalid_session", "Invalid or expired session.",
                    {"WWW-Authenticate": "Bearer"}) from exc
    except UpstreamFailure as exc:
        raise error(503, "auth_unavailable", "Authentication service unavailable.") from exc
