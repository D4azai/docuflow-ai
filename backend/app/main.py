import logging
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend.app.api.v1.documents import router as documents_router
from backend.app.api.v1.router import router
from backend.app.core.settings import Settings
from backend.app.services.classification import load_classifier
from backend.app.services.supabase import SupabaseGateway

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, classifier_factory=load_classifier) -> FastAPI:
    settings = settings if settings is not None else Settings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.classifier = None
        application.state.inference_status = "disabled"
        if settings.inference_enabled:
            try:
                application.state.classifier = await run_in_threadpool(classifier_factory, settings)
                application.state.inference_status = "ready"
            # Startup boundary: keep liveness available even if model initialization fails.
            except Exception as exc:  # noqa: BLE001
                application.state.inference_status = "load_failed"
                logger.error("Inference initialization failed (%s)", type(exc).__name__)
        if settings.supabase_enabled:
            application.state.supabase = SupabaseGateway(settings)
        try:
            yield
        finally:
            if application.state.supabase is not None:
                await application.state.supabase.close()
                application.state.supabase = None
            application.state.classifier = None
            application.state.inference_status = "disabled"

    application = FastAPI(title="DocuFlow AI", version="0.3.0", lifespan=lifespan)
    application.state.classifier = None
    application.state.inference_status = "disabled"
    application.state.inference_gate = Lock()
    application.state.upload_gate = Lock()
    application.state.supabase = None
    application.state.supabase_required = settings.supabase_enabled
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )
    application.include_router(router, prefix="/api/v1")
    application.include_router(documents_router, prefix="/api/v1")
    return application


app = create_app()
