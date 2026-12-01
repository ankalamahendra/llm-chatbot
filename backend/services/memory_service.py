"""Conversation session store, sliding-window context builder, and summarization."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Protocol
from uuid import uuid4

from backend.services.llm_service import LLMService, TokenUsage
from backend.services.prompts import resolve_system_prompt
from backend.utils.config import settings
from backend.utils.exceptions import SessionNotFoundError
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


@dataclass
class MessageRecord:
    """Represents a single user or assistant turn in a conversation."""

    role: str
    content: str
    timestamp: datetime = field(default_factory=_utc_now)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_llm_dict(self) -> dict[str, str]:
        """Convert to the minimal format expected by the LLM Chat API."""
        return {"role": self.role, "content": self.content}

    def to_dict(self) -> dict[str, object]:
        """Serialize message metadata for export or API responses."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class ConversationSession:
    """Holds full chat history, running summary, and cumulative token usage."""

    session_id: str = field(default_factory=lambda: str(uuid4()))
    title: str = "New Conversation"
    personality: str = "default"
    custom_system_prompt: str | None = None
    summary: str = ""
    summarized_count: int = 0
    messages: list[MessageRecord] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    created_at: datetime = field(default_factory=_utc_now)
    updated_at: datetime = field(default_factory=_utc_now)


class SessionStore(Protocol):
    """Persistence contract implemented by in-memory and SQLAlchemy stores."""

    def create(self, session: ConversationSession) -> ConversationSession: ...
    def get(self, session_id: str) -> ConversationSession | None: ...
    def list_all(self) -> list[ConversationSession]: ...
    def delete(self, session_id: str) -> bool: ...
    def clear(self, session_id: str) -> ConversationSession | None: ...
    def update_settings(
        self,
        session_id: str,
        personality: str,
        custom_system_prompt: str | None,
    ) -> ConversationSession | None: ...
    def append_message(
        self,
        session_id: str,
        record: MessageRecord,
        new_title: str | None = None,
    ) -> ConversationSession | None: ...
    def update_summary(
        self,
        session_id: str,
        summary: str,
        summarized_count: int,
        usage: TokenUsage,
    ) -> ConversationSession | None: ...


class InMemorySessionStore:
    """Dictionary-backed session store used for standalone CLI runs and unit tests."""

    def __init__(self) -> None:
        self._sessions: dict[str, ConversationSession] = {}

    def create(self, session: ConversationSession) -> ConversationSession:
        self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> ConversationSession | None:
        return self._sessions.get(session_id)

    def list_all(self) -> list[ConversationSession]:
        return sorted(self._sessions.values(), key=lambda s: s.updated_at, reverse=True)

    def delete(self, session_id: str) -> bool:
        if session_id not in self._sessions:
            return False
        del self._sessions[session_id]
        return True

    def clear(self, session_id: str) -> ConversationSession | None:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        session.messages.clear()
        session.summary = ""
        session.summarized_count = 0
        session.title = "New Conversation"
        session.updated_at = _utc_now()
        return session

    def update_settings(
        self,
        session_id: str,
        personality: str,
        custom_system_prompt: str | None,
    ) -> ConversationSession | None:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        if personality:
            session.personality = personality
        if custom_system_prompt is not None:
            session.custom_system_prompt = custom_system_prompt
        session.updated_at = _utc_now()
        return session

    def append_message(
        self,
        session_id: str,
        record: MessageRecord,
        new_title: str | None = None,
    ) -> ConversationSession | None:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        session.messages.append(record)
        if new_title is not None:
            session.title = new_title
        session.total_prompt_tokens += record.prompt_tokens
        session.total_completion_tokens += record.completion_tokens
        session.total_tokens += record.total_tokens
        session.updated_at = _utc_now()
        return session

    def update_summary(
        self,
        session_id: str,
        summary: str,
        summarized_count: int,
        usage: TokenUsage,
    ) -> ConversationSession | None:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        session.summary = summary
        session.summarized_count = summarized_count
        session.total_prompt_tokens += usage.prompt_tokens
        session.total_completion_tokens += usage.completion_tokens
        session.total_tokens += usage.total_tokens
        session.updated_at = _utc_now()
        return session


class MemoryService:
    """Manages multiple chat sessions, context construction, and summarization."""

    def __init__(
        self,
        store: SessionStore | None = None,
        max_history_messages: int | None = None,
    ) -> None:
        self.store: SessionStore = store or InMemorySessionStore()
        self.max_history_messages = (
            max_history_messages
            if max_history_messages is not None
            else settings.max_history_messages
        )

    def create_session(
        self,
        title: str = "New Conversation",
        personality: str = "default",
        custom_system_prompt: str | None = None,
        session_id: str | None = None,
    ) -> ConversationSession:
        """Create and register a new independent conversation session."""
        session = ConversationSession(
            session_id=session_id or str(uuid4()),
            title=title,
            personality=personality,
            custom_system_prompt=custom_system_prompt,
        )
        created = self.store.create(session)
        logger.info("Created conversation session %s", created.session_id)
        return created

    def get_session(self, session_id: str) -> ConversationSession:
        """Return an existing session or raise SessionNotFoundError."""
        session = self.store.get(session_id)
        if session is None:
            raise SessionNotFoundError(session_id)
        return session

    def get_or_create_session(
        self,
        session_id: str | None = None,
        personality: str = "default",
        custom_system_prompt: str | None = None,
    ) -> ConversationSession:
        """Fetch an existing session if session_id matches, otherwise create one."""
        if session_id:
            existing = self.store.get(session_id)
            if existing is not None:
                return existing
        return self.create_session(
            session_id=session_id,
            personality=personality,
            custom_system_prompt=custom_system_prompt,
        )

    def update_session_settings(
        self,
        session_id: str,
        personality: str = "default",
        custom_system_prompt: str | None = None,
    ) -> ConversationSession:
        """Persist changes to a conversation's personality or custom system prompt."""
        updated = self.store.update_settings(
            session_id=session_id,
            personality=personality,
            custom_system_prompt=custom_system_prompt,
        )
        if updated is None:
            raise SessionNotFoundError(session_id)
        return updated

    def list_sessions(self) -> list[ConversationSession]:
        """Return all sessions ordered from most recently updated to oldest."""
        return self.store.list_all()

    def delete_session(self, session_id: str) -> None:
        """Delete a conversation session permanently."""
        if not self.store.delete(session_id):
            raise SessionNotFoundError(session_id)
        logger.info("Deleted conversation session %s", session_id)

    def clear_session(self, session_id: str) -> ConversationSession:
        """Erase messages and summary inside an existing session while keeping its ID."""
        cleared = self.store.clear(session_id)
        if cleared is None:
            raise SessionNotFoundError(session_id)
        return cleared

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        usage: TokenUsage | None = None,
    ) -> MessageRecord:
        """Append a message to a session and update title and token totals."""
        session = self.get_session(session_id)
        record = MessageRecord(
            role=role,
            content=content,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
        )

        new_title: str | None = None
        if role == "user" and session.title == "New Conversation":
            cleaned = " ".join(content.strip().split())
            new_title = cleaned[:48] + ("..." if len(cleaned) > 48 else "")

        updated = self.store.append_message(
            session_id=session_id,
            record=record,
            new_title=new_title,
        )
        if updated is None:
            raise SessionNotFoundError(session_id)
        return record

    def build_context_messages(
        self,
        session_id: str,
        extra_context: str | None = None,
    ) -> list[dict[str, str]]:
        """Build the LLM message list: system prompt + summary + recent window."""
        session = self.get_session(session_id)

        system_parts = [
            resolve_system_prompt(
                personality=session.personality,
                custom_prompt=session.custom_system_prompt,
            )
        ]
        if session.summary:
            system_parts.append(
                "Summary of earlier conversation so far:\n" + session.summary
            )
        if extra_context:
            system_parts.append(extra_context)

        llm_messages: list[dict[str, str]] = [
            {"role": "system", "content": "\n\n".join(system_parts)}
        ]

        recent_messages = session.messages[session.summarized_count :]
        if len(recent_messages) > self.max_history_messages:
            recent_messages = recent_messages[-self.max_history_messages :]

        llm_messages.extend(msg.to_llm_dict() for msg in recent_messages)
        return llm_messages

    def summarize_if_needed(self, session_id: str, llm_service: LLMService) -> bool:
        """Compress older messages into a running summary when history exceeds the window."""
        session = self.get_session(session_id)
        unsummarized_count = len(session.messages) - session.summarized_count
        if unsummarized_count <= self.max_history_messages:
            return False

        cutoff = len(session.messages) - self.max_history_messages
        messages_to_summarize = session.messages[session.summarized_count : cutoff]
        if not messages_to_summarize:
            return False

        transcript = "\n".join(
            f"{msg.role.upper()}: {msg.content}" for msg in messages_to_summarize
        )
        prompt = (
            "Update the conversation summary below by incorporating the new messages. "
            "Preserve key facts, user preferences, decisions, and unresolved questions "
            "concisely in bullet points.\n\n"
            f"Existing summary:\n{session.summary or 'None'}\n\n"
            f"New messages to fold in:\n{transcript}"
        )

        try:
            response = llm_service.generate_response(
                messages=[{"role": "user", "content": prompt}],
                system_prompt=(
                    "You are a precise conversation summarizer. Keep summaries factual "
                    "and concise."
                ),
                temperature=0.2,
                max_tokens=300,
            )
            self.store.update_summary(
                session_id=session_id,
                summary=response.content.strip(),
                summarized_count=cutoff,
                usage=response.usage,
            )
            logger.info(
                "Summarized %s older messages for session %s",
                len(messages_to_summarize),
                session_id,
            )
            return True
        except Exception as exc:
            logger.warning(
                "Conversation summarization failed for %s (%s); keeping sliding window.",
                session_id,
                exc,
            )
            return False

    def export_conversation(self, session_id: str, fmt: str = "markdown") -> str:
        """Export a conversation transcript in Markdown or JSON format."""
        session = self.get_session(session_id)
        fmt_normalized = fmt.strip().lower()

        if fmt_normalized == "json":
            payload = {
                "session_id": session.session_id,
                "title": session.title,
                "personality": session.personality,
                "summary": session.summary,
                "total_tokens": session.total_tokens,
                "created_at": session.created_at.isoformat(),
                "updated_at": session.updated_at.isoformat(),
                "messages": [msg.to_dict() for msg in session.messages],
            }
            return json.dumps(payload, indent=2)

        lines = [
            f"# {session.title}",
            f"- **Session ID:** `{session.session_id}`",
            f"- **Personality:** `{session.personality}`",
            f"- **Total Tokens:** {session.total_tokens}",
            "",
        ]
        if session.summary:
            lines.extend(["## Running Summary", session.summary, ""])

        lines.append("## Transcript")
        for msg in session.messages:
            ts = msg.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")
            speaker = "User" if msg.role == "user" else "Assistant"
            lines.append(f"### {speaker} ({ts})")
            lines.append(msg.content)
            lines.append("")

        return "\n".join(lines)
