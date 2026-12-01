"""Conversation management REST endpoints."""

from fastapi import APIRouter, Depends, Query, Response

from backend.dependencies import get_memory_service
from backend.models.schemas import (
    ConversationDetailSchema,
    ConversationSummarySchema,
    MessageSchema,
)
from backend.services.memory_service import MemoryService

router = APIRouter(prefix="/conversations", tags=["Conversations"])


@router.get("", response_model=list[ConversationSummarySchema])
def list_conversations(
    memory_service: MemoryService = Depends(get_memory_service),
) -> list[ConversationSummarySchema]:
    """Retrieve all stored conversations ordered by most recently updated."""
    sessions = memory_service.list_sessions()
    return [
        ConversationSummarySchema(
            session_id=s.session_id,
            title=s.title,
            personality=s.personality,
            message_count=len(s.messages),
            total_tokens=s.total_tokens,
            created_at=s.created_at,
            updated_at=s.updated_at,
        )
        for s in sessions
    ]


@router.get("/{session_id}", response_model=ConversationDetailSchema)
def get_conversation(
    session_id: str,
    memory_service: MemoryService = Depends(get_memory_service),
) -> ConversationDetailSchema:
    """Retrieve full message history and metadata for a specific conversation."""
    session = memory_service.get_session(session_id)
    return ConversationDetailSchema(
        session_id=session.session_id,
        title=session.title,
        personality=session.personality,
        custom_system_prompt=session.custom_system_prompt,
        summary=session.summary,
        total_prompt_tokens=session.total_prompt_tokens,
        total_completion_tokens=session.total_completion_tokens,
        total_tokens=session.total_tokens,
        created_at=session.created_at,
        updated_at=session.updated_at,
        messages=[
            MessageSchema(
                role=msg.role,
                content=msg.content,
                timestamp=msg.timestamp,
                prompt_tokens=msg.prompt_tokens,
                completion_tokens=msg.completion_tokens,
                total_tokens=msg.total_tokens,
            )
            for msg in session.messages
        ],
    )


@router.delete("/{session_id}")
def delete_conversation(
    session_id: str,
    memory_service: MemoryService = Depends(get_memory_service),
) -> dict[str, str]:
    """Delete an individual conversation permanently."""
    memory_service.delete_session(session_id)
    return {"status": "deleted", "session_id": session_id}


@router.post("/{session_id}/clear")
def clear_conversation(
    session_id: str,
    memory_service: MemoryService = Depends(get_memory_service),
) -> dict[str, str]:
    """Clear messages inside an existing conversation without deleting its session."""
    memory_service.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@router.get("/{session_id}/export")
def export_conversation(
    session_id: str,
    fmt: str = Query(default="markdown", pattern="^(markdown|json)$"),
    memory_service: MemoryService = Depends(get_memory_service),
) -> Response:
    """Export a conversation transcript in Markdown or JSON format."""
    exported = memory_service.export_conversation(session_id=session_id, fmt=fmt)
    media_type = "application/json" if fmt == "json" else "text/markdown"
    extension = "json" if fmt == "json" else "md"
    return Response(
        content=exported,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="conversation_{session_id[:8]}.{extension}"'
        },
    )
