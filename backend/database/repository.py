"""SQLAlchemy-backed persistence store for conversations and messages."""

from datetime import datetime, timezone
from sqlalchemy import select
from sqlalchemy.orm import selectinload, sessionmaker

from backend.database.models import ConversationModel, MessageModel
from backend.services.llm_service import TokenUsage
from backend.services.memory_service import ConversationSession, MessageRecord


def _utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def _ensure_utc(dt: datetime) -> datetime:
    """Ensure datetimes read from SQLite retain UTC tzinfo."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _to_session_dto(row: ConversationModel, include_messages: bool = True) -> ConversationSession:
    """Map an ORM ConversationModel row to a ConversationSession dataclass."""
    messages = (
        [
            MessageRecord(
                role=m.role,
                content=m.content,
                timestamp=_ensure_utc(m.timestamp),
                prompt_tokens=m.prompt_tokens,
                completion_tokens=m.completion_tokens,
                total_tokens=m.total_tokens,
            )
            for m in row.messages
        ]
        if include_messages
        else []
    )
    return ConversationSession(
        session_id=row.id,
        title=row.title,
        personality=row.personality,
        custom_system_prompt=row.custom_system_prompt,
        summary=row.summary,
        summarized_count=row.summarized_count,
        messages=messages,
        total_prompt_tokens=row.total_prompt_tokens,
        total_completion_tokens=row.total_completion_tokens,
        total_tokens=row.total_tokens,
        created_at=_ensure_utc(row.created_at),
        updated_at=_ensure_utc(row.updated_at),
    )


class SQLAlchemySessionStore:
    """Implements SessionStore backed by SQLite or PostgreSQL via SQLAlchemy."""

    def __init__(self, session_factory: sessionmaker) -> None:
        self._session_factory = session_factory

    def create(self, session: ConversationSession) -> ConversationSession:
        with self._session_factory() as db:
            row = ConversationModel(
                id=session.session_id,
                title=session.title,
                personality=session.personality,
                custom_system_prompt=session.custom_system_prompt,
                summary=session.summary,
                summarized_count=session.summarized_count,
                total_prompt_tokens=session.total_prompt_tokens,
                total_completion_tokens=session.total_completion_tokens,
                total_tokens=session.total_tokens,
                created_at=session.created_at,
                updated_at=session.updated_at,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            return _to_session_dto(row, include_messages=False)

    def get(self, session_id: str) -> ConversationSession | None:
        with self._session_factory() as db:
            stmt = (
                select(ConversationModel)
                .options(selectinload(ConversationModel.messages))
                .where(ConversationModel.id == session_id)
            )
            row = db.scalar(stmt)
            if row is None:
                return None
            return _to_session_dto(row, include_messages=True)

    def list_all(self) -> list[ConversationSession]:
        with self._session_factory() as db:
            stmt = (
                select(ConversationModel)
                .options(selectinload(ConversationModel.messages))
                .order_by(ConversationModel.updated_at.desc())
            )
            rows = db.scalars(stmt).all()
            return [_to_session_dto(row, include_messages=True) for row in rows]

    def delete(self, session_id: str) -> bool:
        with self._session_factory() as db:
            row = db.get(ConversationModel, session_id)
            if row is None:
                return False
            db.delete(row)
            db.commit()
            return True

    def clear(self, session_id: str) -> ConversationSession | None:
        with self._session_factory() as db:
            stmt = (
                select(ConversationModel)
                .options(selectinload(ConversationModel.messages))
                .where(ConversationModel.id == session_id)
            )
            row = db.scalar(stmt)
            if row is None:
                return None
            row.messages.clear()
            row.summary = ""
            row.summarized_count = 0
            row.title = "New Conversation"
            row.updated_at = _utc_now()
            db.commit()
            db.refresh(row)
            return _to_session_dto(row, include_messages=True)

    def update_settings(
        self,
        session_id: str,
        personality: str,
        custom_system_prompt: str | None,
    ) -> ConversationSession | None:
        with self._session_factory() as db:
            stmt = (
                select(ConversationModel)
                .options(selectinload(ConversationModel.messages))
                .where(ConversationModel.id == session_id)
            )
            row = db.scalar(stmt)
            if row is None:
                return None
            if personality:
                row.personality = personality
            if custom_system_prompt is not None:
                row.custom_system_prompt = custom_system_prompt
            row.updated_at = _utc_now()
            db.commit()
            db.refresh(row)
            return _to_session_dto(row, include_messages=True)

    def append_message(
        self,
        session_id: str,
        record: MessageRecord,
        new_title: str | None = None,
    ) -> ConversationSession | None:
        with self._session_factory() as db:
            row = db.get(ConversationModel, session_id)
            if row is None:
                return None
            msg_row = MessageModel(
                conversation_id=session_id,
                role=record.role,
                content=record.content,
                prompt_tokens=record.prompt_tokens,
                completion_tokens=record.completion_tokens,
                total_tokens=record.total_tokens,
                timestamp=record.timestamp,
            )
            db.add(msg_row)
            if new_title is not None:
                row.title = new_title
            row.total_prompt_tokens += record.prompt_tokens
            row.total_completion_tokens += record.completion_tokens
            row.total_tokens += record.total_tokens
            row.updated_at = _utc_now()
            db.commit()

        return self.get(session_id)

    def update_summary(
        self,
        session_id: str,
        summary: str,
        summarized_count: int,
        usage: TokenUsage,
    ) -> ConversationSession | None:
        with self._session_factory() as db:
            row = db.get(ConversationModel, session_id)
            if row is None:
                return None
            row.summary = summary
            row.summarized_count = summarized_count
            row.total_prompt_tokens += usage.prompt_tokens
            row.total_completion_tokens += usage.completion_tokens
            row.total_tokens += usage.total_tokens
            row.updated_at = _utc_now()
            db.commit()

        return self.get(session_id)
