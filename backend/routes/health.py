"""Health check endpoint."""

from datetime import datetime, timezone
from fastapi import APIRouter

from backend.models.schemas import HealthResponse
from backend.utils.config import settings

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Report service availability and LLM configuration readiness."""
    has_key = bool(
        settings.openai_api_key
        and settings.openai_api_key != "your_openai_api_key_here"
    )
    llm_configured = has_key or bool(settings.llm_base_url)

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        model=settings.llm_model,
        llm_configured=llm_configured,
        timestamp=datetime.now(timezone.utc),
    )
