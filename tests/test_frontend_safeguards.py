"""Headless Streamlit AppTest checks for session isolation and message quota."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


class _DummyClient:
    """In-memory fake client for testing Streamlit UI safeguards offline."""

    def __init__(self) -> None:
        self.conversations = [
            {"session_id": "other-visitor-session", "title": "Stranger Chat"},
        ]
        self.documents = ["stranger_doc.pdf"]
        self.sent_prompts: list[str] = []

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "model": "fake-model", "llm_configured": True}

    def list_conversations(self) -> list[dict[str, Any]]:
        return list(self.conversations)

    def list_documents(self) -> list[str]:
        return list(self.documents)

    def stream_chat(
        self,
        message: str,
        stream_meta: dict[str, Any],
        session_id: str | None = None,
        personality: str = "default",
        custom_system_prompt: str | None = None,
        use_rag: bool = False,
    ) -> Iterator[str]:
        self.sent_prompts.append(message)
        sid = session_id or f"session-{len(self.sent_prompts)}"
        if not any(c["session_id"] == sid for c in self.conversations):
            self.conversations.append({"session_id": sid, "title": message[:20]})
        stream_meta.update(
            {
                "done": True,
                "session_id": sid,
                "usage": {"total_tokens": 10},
                "session_total_tokens": 10 * len(self.sent_prompts),
                "sources": [],
            }
        )
        yield f"Reply: {message}"

    def export_conversation(self, session_id: str, fmt: str = "markdown") -> str:
        return f"# {session_id}"


def test_standalone_session_isolation_and_message_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import frontend.api_client as api_client_module
    import frontend.app as app_module

    dummy = _DummyClient()
    app_module._get_local_client.clear()
    monkeypatch.setenv("STANDALONE_MODE", "true")
    monkeypatch.setenv("MAX_SESSION_MESSAGES", "2")
    monkeypatch.setenv("ISOLATE_BROWSER_SESSIONS", "true")
    monkeypatch.setattr(api_client_module, "LocalBackendClient", lambda: dummy)

    try:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()

        # Stranger's conversation and uploaded doc must not be visible in this session.
        sidebar_labels = [b.label for b in at.sidebar.button]
        assert not any("Stranger Chat" in label for label in sidebar_labels)
        assert "No documents indexed yet." in [c.value for c in at.sidebar.caption]
        assert "Demo quota: 0 / 2 messages used" in [c.value for c in at.sidebar.caption]

        # Send 2 messages up to the quota.
        at.chat_input[0].set_value("First question").run()
        at.chat_input[0].set_value("Second question").run()

        assert len(dummy.sent_prompts) == 2
        assert "Demo quota: 2 / 2 messages used" in [c.value for c in at.sidebar.caption]
        assert at.chat_input[0].disabled is True
        assert any(
            "Demo limit reached (2 messages per browser session)" in info.value
            for info in at.info
        )

        # This browser session's own conversation IS visible in the sidebar.
        sidebar_labels_after = [b.label for b in at.sidebar.button]
        assert any("First question" in label for label in sidebar_labels_after)
    finally:
        app_module._get_local_client.clear()
