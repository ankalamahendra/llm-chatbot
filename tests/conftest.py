"""Shared pytest fixtures and deterministic test doubles."""

from collections.abc import Iterator
from pathlib import Path
import numpy as np
import pytest

from backend.database.db import create_db_engine, init_db
from backend.database.repository import SQLAlchemySessionStore
from backend.services.llm_service import LLMResponse, StreamChunk, TokenUsage
from backend.services.memory_service import MemoryService
from sqlalchemy.orm import sessionmaker


class FakeLLMService:
    """Deterministic LLM test double that avoids external API calls."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self.default_model = "fake-gpt-model"

    def generate_response(
        self,
        messages: list[dict[str, str]],
        **kwargs,
    ) -> LLMResponse:
        self.calls.append(messages)
        last_user = messages[-1]["content"]
        # Return a deterministic summary when called by MemoryService.summarize_if_needed
        if "Update the conversation summary" in last_user:
            content = "- User shared preferences and discussed earlier topics."
        else:
            content = f"Echo: {last_user}"
        return LLMResponse(
            content=content,
            model=self.default_model,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    def stream_response(
        self,
        messages: list[dict[str, str]],
        **kwargs,
    ) -> Iterator[StreamChunk]:
        self.calls.append(messages)
        last_user = messages[-1]["content"]
        tokens = ["Hello ", "from ", f"stream: {last_user}"]
        for token in tokens:
            yield StreamChunk(delta=token, done=False, model=self.default_model)
        yield StreamChunk(
            delta="",
            done=True,
            usage=TokenUsage(prompt_tokens=8, completion_tokens=6, total_tokens=14),
            model=self.default_model,
        )


class FakeEmbeddingService:
    """Deterministic keyword-hashed embedding generator for offline FAISS tests."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for word in text.lower().split():
                bucket = sum(ord(ch) for ch in word) % self.dim
                vectors[row_idx, bucket] += 1.0
            norm = np.linalg.norm(vectors[row_idx])
            if norm > 0:
                vectors[row_idx] /= norm
        return vectors

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])


@pytest.fixture()
def sqlite_store(tmp_path: Path) -> SQLAlchemySessionStore:
    """Provide an isolated SQLite-backed SQLAlchemySessionStore per test."""
    db_file = tmp_path / "test_chatbot.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    return SQLAlchemySessionStore(factory)


@pytest.fixture()
def sqlite_memory(sqlite_store: SQLAlchemySessionStore) -> MemoryService:
    """Provide a MemoryService backed by an isolated temporary SQLite database."""
    return MemoryService(store=sqlite_store, max_history_messages=4)
