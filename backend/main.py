"""FastAPI application entrypoint, lifecycle, middleware, and global error handlers."""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.database.db import init_db
from backend.routes import chat, conversations, documents, health
from backend.utils.config import settings
from backend.utils.exceptions import ChatbotError
from backend.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize persistent database tables when the FastAPI app starts."""
    init_db()
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    app = FastAPI(
        title=settings.app_name,
        description="Production-style End-to-End LLM Conversational AI Backend",
        version="0.6.0",
        debug=settings.debug,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ChatbotError)
    async def chatbot_exception_handler(
        request: Request,
        exc: ChatbotError,
    ) -> JSONResponse:
        logger.warning("Handled ChatbotError on %s: %s", request.url.path, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message},
        )

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(conversations.router)
    app.include_router(documents.router)

    return app


app = create_app()
