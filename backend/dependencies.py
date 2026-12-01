"""Shared FastAPI dependencies for service singletons."""

from functools import lru_cache

from backend.database.db import SessionLocal, init_db
from backend.database.repository import SQLAlchemySessionStore
from backend.services.chat_service import ChatService
from backend.services.llm_service import LLMService
from backend.services.memory_service import MemoryService
from rag.retriever import RAGRetriever


@lru_cache(maxsize=1)
def get_memory_service() -> MemoryService:
    """Return the shared MemoryService backed by SQLAlchemy persistence."""
    init_db()
    store = SQLAlchemySessionStore(SessionLocal)
    return MemoryService(store=store)


@lru_cache(maxsize=1)
def get_llm_service() -> LLMService:
    """Return the shared LLMService instance (initialized lazily on first use)."""
    return LLMService()


@lru_cache(maxsize=1)
def get_rag_retriever() -> RAGRetriever:
    """Return the shared RAGRetriever instance backed by FAISS."""
    return RAGRetriever()


def get_chat_service() -> ChatService:
    """Build a ChatService wired with LLM, persistent memory, and RAG retrieval."""
    return ChatService(
        llm_service=get_llm_service(),
        memory_service=get_memory_service(),
        rag_retriever=get_rag_retriever(),
    )
