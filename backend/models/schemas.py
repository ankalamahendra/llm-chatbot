"""Pydantic schemas for API request validation and response serialization."""

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class TokenUsageSchema(BaseModel):
    """Token consumption breakdown for a message or session."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatRequest(BaseModel):
    """Payload for sending a user chat message."""

    message: str = Field(..., min_length=1, max_length=16000, description="User prompt text")
    session_id: str | None = Field(
        default=None,
        description="Existing conversation ID; omit to start a new session",
    )
    personality: str = Field(
        default="default",
        description="Built-in AI persona (default, tutor, coder, concise)",
    )
    custom_system_prompt: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional custom system prompt overriding personality",
    )
    use_rag: bool = Field(
        default=False,
        description="Whether to ground the answer using uploaded documents (wired in Phase 7)",
    )


class ChatResponse(BaseModel):
    """Standard non-streaming chat completion response."""

    session_id: str
    reply: str
    model: str
    usage: TokenUsageSchema
    session_total_tokens: int
    sources: list[str] = Field(default_factory=list)


class MessageSchema(BaseModel):
    """Serialized message entry within a conversation."""

    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: datetime
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ConversationSummarySchema(BaseModel):
    """Lightweight metadata returned when listing conversations."""

    session_id: str
    title: str
    personality: str
    message_count: int
    total_tokens: int
    created_at: datetime
    updated_at: datetime


class ConversationDetailSchema(BaseModel):
    """Full conversation record including message history and running summary."""

    session_id: str
    title: str
    personality: str
    custom_system_prompt: str | None = None
    summary: str = ""
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    created_at: datetime
    updated_at: datetime
    messages: list[MessageSchema] = Field(default_factory=list)


class UploadResponse(BaseModel):
    """Metadata returned after uploading a document for RAG."""

    filename: str
    size_bytes: int
    content_type: str
    chunks_indexed: int = 0
    status: str
    message: str


class HealthResponse(BaseModel):
    """Application health and configuration readiness payload."""

    status: str
    app_name: str
    environment: str
    model: str
    llm_configured: bool
    timestamp: datetime
