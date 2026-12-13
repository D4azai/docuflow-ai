from fastapi import APIRouter

router = APIRouter()


@router.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Liveness only; does not imply model or database readiness."""
    return {"status": "ok"}
