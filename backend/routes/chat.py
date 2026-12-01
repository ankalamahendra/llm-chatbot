"""Chat REST and streaming endpoints."""

from collections.abc import Iterator
import json

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from backend.dependencies import get_chat_service, get_memory_service
from backend.models.schemas import ChatRequest, ChatResponse, TokenUsageSchema
from backend.services.chat_service import ChatService
from backend.services.memory_service import MemoryService
from backend.utils.exceptions import ChatbotError
from backend.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["Chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Send a user message and receive a complete context-aware AI response."""
    result = chat_service.send_message(
        user_message=payload.message,
        session_id=payload.session_id,
        personality=payload.personality,
        custom_system_prompt=payload.custom_system_prompt,
        use_rag=payload.use_rag,
    )

    return ChatResponse(
        session_id=result.session_id,
        reply=result.reply,
        model=result.model,
        usage=TokenUsageSchema(
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            total_tokens=result.usage.total_tokens,
        ),
        session_total_tokens=result.session_total_tokens,
        sources=result.sources,
    )


@router.post("/chat/stream")
def chat_stream(
    payload: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
    memory_service: MemoryService = Depends(get_memory_service),
) -> StreamingResponse:
    """Stream an AI response incrementally as Server-Sent Events (SSE)."""
    stream_result = chat_service.stream_message(
        user_message=payload.message,
        session_id=payload.session_id,
        personality=payload.personality,
        custom_system_prompt=payload.custom_system_prompt,
        use_rag=payload.use_rag,
    )
    session_id = stream_result.session_id
    sources = stream_result.sources

    def _sse_generator() -> Iterator[str]:
        try:
            for chunk in stream_result.chunks:
                if chunk.delta:
                    event = {"delta": chunk.delta, "done": False, "session_id": session_id}
                    yield f"data: {json.dumps(event)}\n\n"
                elif chunk.done:
                    session = memory_service.get_session(session_id)
                    usage = chunk.usage
                    event = {
                        "delta": "",
                        "done": True,
                        "session_id": session_id,
                        "model": chunk.model,
                        "usage": {
                            "prompt_tokens": usage.prompt_tokens if usage else 0,
                            "completion_tokens": usage.completion_tokens if usage else 0,
                            "total_tokens": usage.total_tokens if usage else 0,
                        },
                        "session_total_tokens": session.total_tokens,
                        "sources": sources,
                    }
                    yield f"data: {json.dumps(event)}\n\n"
        except ChatbotError as exc:
            logger.error("Streaming chat failed: %s", exc.message)
            yield f"data: {json.dumps({'error': exc.message, 'done': True})}\n\n"
        except Exception as exc:
            logger.exception("Unexpected error during chat stream: %s", exc)
            yield f"data: {json.dumps({'error': 'Internal streaming error.', 'done': True})}\n\n"

    return StreamingResponse(_sse_generator(), media_type="text/event-stream")
