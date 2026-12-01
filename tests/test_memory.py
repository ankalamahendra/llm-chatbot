"""Unit and integration tests for conversation memory, summarization, and SQLite persistence."""

import json
import pytest

from backend.services.llm_service import TokenUsage
from backend.services.memory_service import MemoryService
from backend.utils.exceptions import SessionNotFoundError
from tests.conftest import FakeLLMService


def test_multi_session_isolation_and_lifecycle(sqlite_memory: MemoryService) -> None:
    s1 = sqlite_memory.create_session(personality="coder")
    s2 = sqlite_memory.create_session(personality="tutor")

    sqlite_memory.add_message(s1.session_id, "user", "Explain Python decorators")
    sqlite_memory.add_message(
        s1.session_id,
        "assistant",
        "Decorators wrap functions.",
        usage=TokenUsage(prompt_tokens=5, completion_tokens=7, total_tokens=12),
    )
    sqlite_memory.add_message(s2.session_id, "user", "What is a vector database?")

    loaded_s1 = sqlite_memory.get_session(s1.session_id)
    loaded_s2 = sqlite_memory.get_session(s2.session_id)

    assert len(loaded_s1.messages) == 2
    assert len(loaded_s2.messages) == 1
    assert loaded_s1.total_tokens == 12
    assert loaded_s1.title == "Explain Python decorators"

    sqlite_memory.delete_session(s2.session_id)
    with pytest.raises(SessionNotFoundError):
        sqlite_memory.get_session(s2.session_id)


def test_running_summarization_preserves_full_history(sqlite_memory: MemoryService) -> None:
    fake_llm = FakeLLMService()
    session = sqlite_memory.create_session()

    # max_history_messages=4 in fixture; add 6 messages to trigger summarization
    for i in range(6):
        role = "user" if i % 2 == 0 else "assistant"
        sqlite_memory.add_message(session.session_id, role, f"Turn {i}")

    did_summarize = sqlite_memory.summarize_if_needed(session.session_id, fake_llm)
    assert did_summarize is True

    updated = sqlite_memory.get_session(session.session_id)
    assert len(updated.messages) == 6
    assert updated.summarized_count == 2
    assert "earlier topics" in updated.summary

    context = sqlite_memory.build_context_messages(session.session_id)
    assert context[0]["role"] == "system"
    assert "Summary of earlier conversation" in context[0]["content"]
    # 1 system message + 4 recent unsummarized messages
    assert len(context) == 5


def test_export_markdown_and_json(sqlite_memory: MemoryService) -> None:
    session = sqlite_memory.create_session()
    sqlite_memory.add_message(session.session_id, "user", "Hello world")
    sqlite_memory.add_message(session.session_id, "assistant", "Hi there!")

    md = sqlite_memory.export_conversation(session.session_id, fmt="markdown")
    assert "# Hello world" in md
    assert "### User" in md
    assert "Hi there!" in md

    raw_json = sqlite_memory.export_conversation(session.session_id, fmt="json")
    parsed = json.loads(raw_json)
    assert parsed["session_id"] == session.session_id
    assert len(parsed["messages"]) == 2
