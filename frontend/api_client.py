"""HTTP client wrapper for communicating with the FastAPI backend."""

from collections.abc import Iterator
import json
import os
from typing import Any

import httpx


class APIClientError(Exception):
    """Raised when the FastAPI backend returns an error or is unreachable."""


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
