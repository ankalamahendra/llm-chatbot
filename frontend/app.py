"""Streamlit web interface for the End-to-End LLM Conversational AI Application."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv
import streamlit as st

# Ensure project root (llm-chatbot/) is importable when running `streamlit run frontend/app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from frontend.api_client import (  # noqa: E402
    APIClientError,
    BackendAPIClient,
    LocalBackendClient,
)

PERSONALITY_OPTIONS = ["default", "tutor", "coder", "concise"]


def _sync_secrets_to_env() -> None:
    """Copy top-level Streamlit Secrets into os.environ for backend config compatibility."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(str(key), str(value))
    except Exception:
        # No secrets.toml configured locally; rely on .env / process environment.
        pass


def _is_standalone_mode() -> bool:
    """Return True when running without an external FastAPI BACKEND_URL."""
    standalone = os.getenv("STANDALONE_MODE", "").strip().lower() in {"1", "true", "yes"}
    backend_url = os.getenv("BACKEND_URL", "").strip()
    return standalone or not backend_url


def _isolate_browser_sessions() -> bool:
    """Scope sidebar history/uploads to the active browser session in standalone mode."""
    raw = os.getenv("ISOLATE_BROWSER_SESSIONS", "").strip().lower()
    if raw in {"1", "true", "yes"}:
        return True
    if raw in {"0", "false", "no"}:
        return False
    return _is_standalone_mode()


def _get_max_session_messages() -> int:
    """Return max user prompts allowed per browser session (0 disables the cap)."""
    raw = os.getenv("MAX_SESSION_MESSAGES", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return 20 if _is_standalone_mode() else 0


@st.cache_resource(max_entries=1)
def _get_local_client() -> LocalBackendClient:
    """Create and cache a single in-process backend client for standalone deployments."""
    return LocalBackendClient()


def get_backend_client() -> BackendAPIClient | LocalBackendClient:
    """Return HTTP FastAPI client when configured and reachable, else in-process client."""
    backend_url = os.getenv("BACKEND_URL", "").strip()
    if _is_standalone_mode():
        return _get_local_client()

    http_client = BackendAPIClient(base_url=backend_url)
    is_local_url = "127.0.0.1" in backend_url or "localhost" in backend_url
    if is_local_url:
        try:
            http_client.health()
        except APIClientError:
            return _get_local_client()
    return http_client


def init_session_state() -> None:
    """Initialize Streamlit session state keys on first page load."""
    defaults: dict[str, Any] = {
        "session_id": None,
        "messages": [],
        "session_title": "New Conversation",
        "session_total_tokens": 0,
        "last_turn_tokens": 0,
        "personality": "default",
        "custom_system_prompt": "",
        "streaming_enabled": True,
        "use_rag": False,
        "indexed_upload_key": None,
        "last_upload_notice": "",
        "owned_session_ids": [],
        "uploaded_doc_names": [],
        "session_message_count": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_active_conversation() -> None:
    """Reset active chat UI state to start a fresh conversation."""
    st.session_state.session_id = None
    st.session_state.messages = []
    st.session_state.session_title = "New Conversation"
    st.session_state.session_total_tokens = 0
    st.session_state.last_turn_tokens = 0


def load_conversation(
    client: BackendAPIClient | LocalBackendClient,
    session_id: str,
) -> None:
    """Load an existing conversation from the backend into Streamlit state."""
    detail = client.get_conversation(session_id)
    st.session_state.session_id = detail["session_id"]
    st.session_state.session_title = detail.get("title", "Conversation")
    st.session_state.session_total_tokens = detail.get("total_tokens", 0)
    st.session_state.personality = detail.get("personality", "default")
    st.session_state.custom_system_prompt = detail.get("custom_system_prompt") or ""
    st.session_state.messages = detail.get("messages", [])


def render_sidebar(client: BackendAPIClient | LocalBackendClient) -> None:
    """Render session controls, AI settings, RAG upload, and token metrics."""
    with st.sidebar:
        st.title("LLM Chatbot")

        # Backend status badge
        try:
            health = client.health()
            model_name = health.get("model", "unknown")
            if health.get("llm_configured"):
                st.success(f"Backend Online · `{model_name}`")
            else:
                st.warning("Backend Online · LLM key/URL not configured in `.env`")
        except APIClientError as exc:
            st.error(str(exc))

        col_new, col_clear = st.columns(2)
        with col_new:
            if st.button("+ New Chat", width="stretch"):
                reset_active_conversation()
                st.rerun()
        with col_clear:
            if st.button(
                "Clear Chat",
                width="stretch",
                disabled=st.session_state.session_id is None,
            ):
                try:
                    client.clear_conversation(st.session_state.session_id)
                    st.session_state.messages = []
                    st.session_state.session_title = "New Conversation"
                    st.rerun()
                except APIClientError as exc:
                    st.error(str(exc))

        st.divider()
        st.subheader("Conversations")
        try:
            conversations = client.list_conversations()
        except APIClientError:
            conversations = []

        if _isolate_browser_sessions():
            owned = set(st.session_state.owned_session_ids)
            conversations = [c for c in conversations if c["session_id"] in owned]

        if not conversations:
            st.caption("No saved conversations yet.")
        else:
            for convo in conversations:
                sid = convo["session_id"]
                is_active = sid == st.session_state.session_id
                label = f"{'▶ ' if is_active else ''}{convo['title']}"
                c_select, c_del = st.columns([5, 1])
                with c_select:
                    if st.button(
                        label,
                        key=f"select_{sid}",
                        width="stretch",
                        type="primary" if is_active else "secondary",
                    ):
                        try:
                            load_conversation(client, sid)
                            st.rerun()
                        except APIClientError as exc:
                            st.error(str(exc))
                with c_del:
                    if st.button("🗑", key=f"delete_{sid}", help="Delete conversation"):
                        try:
                            client.delete_conversation(sid)
                            if sid in st.session_state.owned_session_ids:
                                st.session_state.owned_session_ids.remove(sid)
                            if is_active:
                                reset_active_conversation()
                            st.rerun()
                        except APIClientError as exc:
                            st.error(str(exc))

        st.divider()
        st.subheader("AI Configuration")
        personality_idx = (
            PERSONALITY_OPTIONS.index(st.session_state.personality)
            if st.session_state.personality in PERSONALITY_OPTIONS
            else 0
        )
        st.session_state.personality = st.selectbox(
            "Personality",
            options=PERSONALITY_OPTIONS,
            index=personality_idx,
        )
        st.session_state.custom_system_prompt = st.text_area(
            "Custom System Prompt (optional)",
            value=st.session_state.custom_system_prompt,
            placeholder="Override the selected personality with custom instructions...",
            height=90,
        )
        st.session_state.streaming_enabled = st.toggle(
            "Stream responses",
            value=st.session_state.streaming_enabled,
        )

        st.divider()
        st.subheader("Knowledge Base (RAG)")
        uploaded_file = st.file_uploader(
            "Upload PDF or TXT",
            type=["pdf", "txt"],
            accept_multiple_files=False,
        )
        if uploaded_file is not None:
            file_key = f"{uploaded_file.name}:{uploaded_file.size}"
            if file_key != st.session_state.indexed_upload_key:
                with st.spinner(f"Indexing {uploaded_file.name} (first run may download embeddings)..."):
                    try:
                        res = client.upload_document(
                            filename=uploaded_file.name,
                            content=uploaded_file.getvalue(),
                            content_type=uploaded_file.type or "application/octet-stream",
                        )
                        st.session_state.indexed_upload_key = file_key
                        st.session_state.use_rag = True
                        if res["filename"] not in st.session_state.uploaded_doc_names:
                            st.session_state.uploaded_doc_names.append(res["filename"])
                        st.session_state.last_upload_notice = (
                            f"{res['filename']} ({res['status']}): {res['message']}"
                        )
                    except APIClientError as exc:
                        st.session_state.last_upload_notice = ""
                        st.error(str(exc))

        if st.session_state.last_upload_notice:
            st.success(st.session_state.last_upload_notice)

        st.session_state.use_rag = st.toggle(
            "Ground answers in uploaded docs",
            value=st.session_state.use_rag,
            help="Automatically enabled when a document is uploaded.",
        )

        try:
            indexed_docs = client.list_documents()
        except APIClientError:
            indexed_docs = []
        if _isolate_browser_sessions():
            allowed_docs = set(st.session_state.uploaded_doc_names)
            indexed_docs = [doc for doc in indexed_docs if doc in allowed_docs]
        if indexed_docs:
            st.caption("Indexed docs: " + ", ".join(f"`{doc}`" for doc in indexed_docs))
        else:
            st.caption("No documents indexed yet.")

        st.divider()
        st.subheader("Session Metrics & Export")
        m1, m2 = st.columns(2)
        m1.metric("Last Turn", st.session_state.last_turn_tokens)
        m2.metric("Session Total", st.session_state.session_total_tokens)

        max_msgs = _get_max_session_messages()
        if max_msgs > 0:
            st.caption(
                f"Demo quota: {st.session_state.session_message_count} / {max_msgs} messages used"
            )

        if st.session_state.session_id:
            try:
                md_export = client.export_conversation(
                    st.session_state.session_id,
                    fmt="markdown",
                )
                st.download_button(
                    label="Export Markdown",
                    data=md_export,
                    file_name=f"chat_{st.session_state.session_id[:8]}.md",
                    mime="text/markdown",
                    width="stretch",
                )
            except APIClientError:
                pass


def render_chat_history() -> None:
    """Display all messages in the active conversation."""
    if not st.session_state.messages:
        st.info(
            "Start a conversation below. Choose a personality or upload documents "
            "from the sidebar."
        )
        return

    for msg in st.session_state.messages:
        role = msg.get("role", "assistant")
        with st.chat_message(role):
            st.markdown(msg.get("content", ""))
            total_tokens = msg.get("total_tokens", 0)
            sources = msg.get("sources") or []
            if role == "assistant" and total_tokens:
                st.caption(f"Tokens: {total_tokens}")
            if role == "assistant" and sources:
                st.caption(f"Sources: {', '.join(sources)}")


def handle_user_prompt(
    client: BackendAPIClient | LocalBackendClient,
    prompt: str,
) -> None:
    """Send a user message to the backend and render the AI response."""
    max_msgs = _get_max_session_messages()
    if max_msgs > 0 and st.session_state.session_message_count >= max_msgs:
        st.warning(
            f"Demo limit reached ({max_msgs} messages per browser session). "
            "Refresh the page to start a fresh demo session."
        )
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            if st.session_state.streaming_enabled:
                stream_meta: dict[str, Any] = {}
                with st.spinner("Thinking..."):
                    reply_text = st.write_stream(
                        client.stream_chat(
                            message=prompt,
                            stream_meta=stream_meta,
                            session_id=st.session_state.session_id,
                            personality=st.session_state.personality,
                            custom_system_prompt=st.session_state.custom_system_prompt,
                            use_rag=st.session_state.use_rag,
                        )
                    )
                st.session_state.session_id = stream_meta.get(
                    "session_id",
                    st.session_state.session_id,
                )
                usage = stream_meta.get("usage") or {}
                turn_tokens = usage.get("total_tokens", 0)
                st.session_state.last_turn_tokens = turn_tokens
                st.session_state.session_total_tokens = stream_meta.get(
                    "session_total_tokens",
                    st.session_state.session_total_tokens,
                )
                sources = stream_meta.get("sources") or []
            else:
                with st.spinner("Generating response..."):
                    result = client.send_chat(
                        message=prompt,
                        session_id=st.session_state.session_id,
                        personality=st.session_state.personality,
                        custom_system_prompt=st.session_state.custom_system_prompt,
                        use_rag=st.session_state.use_rag,
                    )
                reply_text = result["reply"]
                st.markdown(reply_text)
                st.session_state.session_id = result["session_id"]
                usage = result.get("usage") or {}
                turn_tokens = usage.get("total_tokens", 0)
                st.session_state.last_turn_tokens = turn_tokens
                st.session_state.session_total_tokens = result.get(
                    "session_total_tokens",
                    st.session_state.session_total_tokens,
                )
                sources = result.get("sources") or []

            if turn_tokens:
                st.caption(f"Tokens: {turn_tokens}")
            if sources:
                st.caption(f"Sources: {', '.join(sources)}")

            st.session_state.session_message_count += 1
            if (
                st.session_state.session_id
                and st.session_state.session_id not in st.session_state.owned_session_ids
            ):
                st.session_state.owned_session_ids.append(st.session_state.session_id)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": str(reply_text),
                    "total_tokens": turn_tokens,
                    "sources": sources,
                }
            )
            st.rerun()
        except APIClientError as exc:
            st.session_state.messages.pop()
            st.error(str(exc))


def main() -> None:
    """Application entrypoint for the Streamlit frontend."""
    st.set_page_config(
        page_title="LLM Conversational AI",
        page_icon="💬",
        layout="wide",
    )
    _sync_secrets_to_env()
    init_session_state()

    client = get_backend_client()
    render_sidebar(client)

    st.header(st.session_state.session_title)
    render_chat_history()

    max_msgs = _get_max_session_messages()
    limit_reached = max_msgs > 0 and st.session_state.session_message_count >= max_msgs
    if limit_reached:
        st.info(
            f"Demo limit reached ({max_msgs} messages per browser session). "
            "Refresh the page to start a new session."
        )

    if prompt := st.chat_input(
        "Ask anything...",
        max_chars=4000,
        disabled=limit_reached,
    ):
        handle_user_prompt(client, prompt)


if __name__ == "__main__":
    main()
