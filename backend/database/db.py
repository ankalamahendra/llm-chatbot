"""SQLAlchemy engine, session factory, and database initialization."""

from collections.abc import Iterator
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.utils.config import BASE_DIR, settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def _resolve_database_url(raw_url: str) -> str:
    """Resolve relative SQLite paths against the project root and ensure directory exists."""
    prefix = "sqlite:///./"
    if raw_url.startswith(prefix):
        relative_path = raw_url[len(prefix) :]
        db_path = (BASE_DIR / relative_path).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"
    return raw_url


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def create_db_engine(database_url: str | None = None):
    """Create a SQLAlchemy engine configured for SQLite or PostgreSQL."""
    resolved_url = _resolve_database_url(database_url or settings.database_url)
    connect_args = {"check_same_thread": False} if resolved_url.startswith("sqlite") else {}
    return create_engine(resolved_url, connect_args=connect_args, future=True)


engine = create_db_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine=None) -> None:
    """Create all database tables if they do not already exist."""
    # Import ORM models so SQLAlchemy registers every table on Base.metadata
    import backend.database.models  # noqa: F401

    active_engine = target_engine or engine
    Base.metadata.create_all(bind=active_engine)
    logger.info("Database initialized (%s)", active_engine.url)


def get_db() -> Iterator[Session]:
    """Yield a scoped database session and ensure it is closed afterwards."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
