"""HTTP client wrapper and in-process fallback for communicating with the backend."""

from collections.abc import Iterator
import json
import os
from pathlib import Path
from typing import Any

import httpx


class APIClientError(Exception):
    """Raised when the backend returns an error or is unreachable."""


class BackendAPIClient:
    """Thin typed client around the LLM Chatbot REST & SSE endpoints."""

    def __init__(self, base_url: str | None = None, timeout: float = 60.0) -> None:
        resolved = base_url or os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
        self.base_url = resolved.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Execute a synchronous HTTP request and surface clean error messages."""
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=timeout or self.timeout) as client:
                response = client.request(method, url, **kwargs)
        except httpx.RequestError as exc:
            raise APIClientError(
                f"Cannot reach backend at {self.base_url}. Is FastAPI running? ({exc})"
            ) from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            raise APIClientError(detail)
        return response

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        """Parse FastAPI error detail JSON safely."""
        try:
            payload = response.json()
            if isinstance(payload, dict) and "detail" in payload:
                return str(payload["detail"])
        except ValueError:
            pass
        return f"Backend returned HTTP {response.status_code}: {response.text}"

    def health(self) -> dict[str, Any]:
        """Check backend health and LLM readiness."""
        return self._request("GET", "/health").json()

    def list_conversations(self) -> list[dict[str, Any]]:
        """Fetch all saved conversation summaries."""
        return self._request("GET", "/conversations").json()

    def get_conversation(self, session_id: str) -> dict[str, Any]:
        """Fetch full message history and metadata for one conversation."""
        return self._request("GET", f"/conversations/{session_id}").json()

    def delete_conversation(self, session_id: str) -> dict[str, Any]:
        """Delete a conversation permanently."""
        return self._request("DELETE", f"/conversations/{session_id}").json()

    def clear_conversation(self, session_id: str) -> dict[str, Any]:
        """Clear messages in the active conversation."""
        return self._request("POST", f"/conversations/{session_id}/clear").json()

    def export_conversation(self, session_id: str, fmt: str = "markdown") -> str:
        """Download a conversation transcript in Markdown or JSON."""
        response = self._request(
            "GET",
            f"/conversations/{session_id}/export",
            params={"fmt": fmt},
        )
        return response.text

    def send_chat(
        self,
        message: str,
        session_id: str | None = None,
        personality: str = "default",
        custom_system_prompt: str | None = None,
        use_rag: bool = False,
    ) -> dict[str, Any]:
        """Send a non-streaming chat turn."""
        payload = {
            "message": message,
            "session_id": session_id,
            "personality": personality,
            "custom_system_prompt": custom_system_prompt or None,
            "use_rag": use_rag,
        }
        return self._request("POST", "/chat", json=payload).json()

    def stream_chat(
        self,
        message: str,
        stream_meta: dict[str, Any],
        session_id: str | None = None,
        personality: str = "default",
        custom_system_prompt: str | None = None,
        use_rag: bool = False,
    ) -> Iterator[str]:
        """Stream assistant text deltas over SSE and populate stream_meta on completion."""
        payload = {
            "message": message,
            "session_id": session_id,
            "personality": personality,
            "custom_system_prompt": custom_system_prompt or None,
            "use_rag": use_rag,
        }
        url = f"{self.base_url}/chat/stream"

        try:
            with httpx.Client(timeout=120.0) as client:
                with client.stream("POST", url, json=payload) as response:
                    if response.status_code >= 400:
                        response.read()
                        raise APIClientError(self._extract_error_detail(response))

                    for line in response.iter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        event = json.loads(line[6:])
                        if "error" in event:
                            raise APIClientError(event["error"])
                        if event.get("delta"):
                            yield event["delta"]
                        if event.get("done"):
                            stream_meta.update(event)
        except httpx.RequestError as exc:
            raise APIClientError(
                f"Cannot reach backend at {self.base_url}. Is FastAPI running? ({exc})"
            ) from exc

    def upload_document(
        self,
        filename: str,
        content: bytes,
        content_type: str,
    ) -> dict[str, Any]:
        """Upload a PDF or TXT document to the backend."""
        files = {"file": (filename, content, content_type)}
        return self._request("POST", "/upload", files=files, timeout=180.0).json()

    def list_documents(self) -> list[str]:
        """Fetch filenames currently indexed in the FAISS vector store."""
        return self._request("GET", "/documents").json().get("documents", [])


class LocalBackendClient:
    """In-process backend client for standalone Streamlit deployments (e.g. Streamlit Cloud)."""

    ALLOWED_EXTENSIONS = {".pdf", ".txt"}
    MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

    def __init__(self) -> None:
        # Import backend lazily so Streamlit secrets copied to os.environ take effect first.
        from backend.dependencies import (
            get_chat_service,
            get_memory_service,
            get_rag_retriever,
        )
        from backend.utils.config import BASE_DIR, settings
        from backend.utils.exceptions import ChatbotError

        self._settings = settings
        self._base_dir = BASE_DIR
        self._chatbot_error = ChatbotError
        self._memory = get_memory_service()
        self._rag = get_rag_retriever()
        self._chat = get_chat_service()

    def health(self) -> dict[str, Any]:
        """Report service readiness and LLM configuration."""
        has_key = bool(
            self._settings.openai_api_key
            and self._settings.openai_api_key != "your_openai_api_key_here"
        )
        return {
            "status": "ok",
            "app_name": self._settings.app_name,
            "environment": self._settings.app_env,
            "model": self._settings.llm_model,
            "llm_configured": has_key or bool(self._settings.llm_base_url),
        }

    def list_conversations(self) -> list[dict[str, Any]]:
        """Retrieve all stored conversation summaries."""
        try:
            sessions = self._memory.list_sessions()
        except self._chatbot_error as exc:
            raise APIClientError(exc.message) from exc
        return [
            {
                "session_id": s.session_id,
                "title": s.title,
                "personality": s.personality,
                "message_count": len(s.messages),
                "total_tokens": s.total_tokens,
                "created_at": s.created_at.isoformat(),
                "updated_at": s.updated_at.isoformat(),
            }
            for s in sessions
        ]

    def get_conversation(self, session_id: str) -> dict[str, Any]:
        """Retrieve full message history and metadata for one conversation."""
        try:
            session = self._memory.get_session(session_id)
        except self._chatbot_error as exc:
            raise APIClientError(exc.message) from exc
        return {
            "session_id": session.session_id,
            "title": session.title,
            "personality": session.personality,
            "custom_system_prompt": session.custom_system_prompt,
            "summary": session.summary,
            "total_prompt_tokens": session.total_prompt_tokens,
            "total_completion_tokens": session.total_completion_tokens,
            "total_tokens": session.total_tokens,
            "created_at": session.created_at.isoformat(),
            "updated_at": session.updated_at.isoformat(),
            "messages": [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp.isoformat(),
                    "prompt_tokens": msg.prompt_tokens,
                    "completion_tokens": msg.completion_tokens,
                    "total_tokens": msg.total_tokens,
                }
                for msg in session.messages
            ],
        }

    def delete_conversation(self, session_id: str) -> dict[str, Any]:
        """Delete a conversation permanently."""
        try:
            self._memory.delete_session(session_id)
        except self._chatbot_error as exc:
            raise APIClientError(exc.message) from exc
        return {"status": "deleted", "session_id": session_id}

    def clear_conversation(self, session_id: str) -> dict[str, Any]:
        """Clear messages in an existing conversation."""
        try:
            self._memory.clear_session(session_id)
        except self._chatbot_error as exc:
            raise APIClientError(exc.message) from exc
        return {"status": "cleared", "session_id": session_id}

    def export_conversation(self, session_id: str, fmt: str = "markdown") -> str:
        """Export a conversation transcript in Markdown or JSON."""
        try:
            return self._memory.export_conversation(session_id=session_id, fmt=fmt)
        except self._chatbot_error as exc:
            raise APIClientError(exc.message) from exc

    def send_chat(
        self,
        message: str,
        session_id: str | None = None,
        personality: str = "default",
        custom_system_prompt: str | None = None,
        use_rag: bool = False,
    ) -> dict[str, Any]:
        """Send a non-streaming chat turn in-process."""
        try:
            result = self._chat.send_message(
                user_message=message,
                session_id=session_id,
                personality=personality,
                custom_system_prompt=custom_system_prompt or None,
                use_rag=use_rag,
            )
        except self._chatbot_error as exc:
            raise APIClientError(exc.message) from exc
        return {
            "session_id": result.session_id,
            "reply": result.reply,
            "model": result.model,
            "usage": {
                "prompt_tokens": result.usage.prompt_tokens,
                "completion_tokens": result.usage.completion_tokens,
                "total_tokens": result.usage.total_tokens,
            },
            "session_total_tokens": result.session_total_tokens,
            "sources": result.sources,
        }

    def stream_chat(
        self,
        message: str,
        stream_meta: dict[str, Any],
        session_id: str | None = None,
        personality: str = "default",
        custom_system_prompt: str | None = None,
        use_rag: bool = False,
    ) -> Iterator[str]:
        """Stream assistant text deltas in-process and populate stream_meta."""
        try:
            stream_result = self._chat.stream_message(
                user_message=message,
                session_id=session_id,
                personality=personality,
                custom_system_prompt=custom_system_prompt or None,
                use_rag=use_rag,
            )
            session_id_resolved = stream_result.session_id
            sources = stream_result.sources

            for chunk in stream_result.chunks:
                if chunk.delta:
                    yield chunk.delta
                elif chunk.done:
                    session = self._memory.get_session(session_id_resolved)
                    usage = chunk.usage
                    stream_meta.update(
                        {
                            "delta": "",
                            "done": True,
                            "session_id": session_id_resolved,
                            "model": chunk.model,
                            "usage": {
                                "prompt_tokens": usage.prompt_tokens if usage else 0,
                                "completion_tokens": usage.completion_tokens if usage else 0,
                                "total_tokens": usage.total_tokens if usage else 0,
                            },
                            "session_total_tokens": session.total_tokens,
                            "sources": sources,
                        }
                    )
        except self._chatbot_error as exc:
            raise APIClientError(exc.message) from exc

    def upload_document(
        self,
        filename: str,
        content: bytes,
        content_type: str,
    ) -> dict[str, Any]:
        """Validate, store, and index a PDF or TXT document directly."""
        safe_name = Path(filename or "").name
        if not safe_name:
            raise APIClientError("Missing filename.")

        ext = Path(safe_name).suffix.lower()
        if ext not in self.ALLOWED_EXTENSIONS:
            raise APIClientError(
                f"Unsupported file type '{ext}'. Only PDF and TXT files are allowed."
            )

        size_bytes = len(content)
        if size_bytes == 0:
            raise APIClientError("Uploaded file is empty.")
        if size_bytes > self.MAX_UPLOAD_BYTES:
            raise APIClientError("File exceeds maximum allowed size of 10 MB.")

        upload_dir = self._base_dir / "data" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        destination = upload_dir / safe_name
        destination.write_bytes(content)

        try:
            chunks_indexed = self._rag.ingest_file(destination)
        except self._chatbot_error as exc:
            raise APIClientError(exc.message) from exc

        return {
            "filename": safe_name,
            "size_bytes": size_bytes,
            "content_type": content_type or "application/octet-stream",
            "chunks_indexed": chunks_indexed,
            "status": "indexed",
            "message": f"Indexed {chunks_indexed} chunks into the vector store.",
        }

    def list_documents(self) -> list[str]:
        """Fetch filenames currently indexed in the FAISS vector store."""
        try:
            return self._rag.list_indexed_documents()
        except self._chatbot_error as exc:
            raise APIClientError(exc.message) from exc
