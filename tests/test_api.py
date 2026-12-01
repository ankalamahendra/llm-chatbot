"""End-to-end API tests for FastAPI endpoints using dependency overrides."""

import json
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from backend.dependencies import get_chat_service, get_memory_service, get_rag_retriever
from backend.main import create_app
from backend.routes import documents as documents_route
from backend.services.chat_service import ChatService
from backend.services.memory_service import MemoryService
from rag.retriever import RAGRetriever
from rag.vector_store import FAISSVectorStore
from tests.conftest import FakeEmbeddingService, FakeLLMService


@pytest.fixture()
def api_client(
    tmp_path: Path,
    sqlite_memory: MemoryService,
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    monkeypatch.setattr(documents_route, "UPLOAD_DIR", tmp_path / "uploads")
    app = create_app()
    fake_llm = FakeLLMService()
    rag_retriever = RAGRetriever(
        embedding_service=FakeEmbeddingService(),
        vector_store=FAISSVectorStore(store_dir=tmp_path / "api_faiss"),
        top_k=2,
    )
    chat_service = ChatService(
        llm_service=fake_llm,
        memory_service=sqlite_memory,
        rag_retriever=rag_retriever,
    )

    app.dependency_overrides[get_memory_service] = lambda: sqlite_memory
    app.dependency_overrides[get_rag_retriever] = lambda: rag_retriever
    app.dependency_overrides[get_chat_service] = lambda: chat_service

    with TestClient(app) as client:
        yield client


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model" in body


def test_chat_conversation_crud_and_export(api_client: TestClient) -> None:
    chat_resp = api_client.post(
        "/chat",
        json={"message": "Hello chatbot", "personality": "tutor"},
    )
    assert chat_resp.status_code == 200
    data = chat_resp.json()
    session_id = data["session_id"]
    assert data["reply"] == "Echo: Hello chatbot"
    assert data["session_total_tokens"] == 15

    list_resp = api_client.get("/conversations")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    detail_resp = api_client.get(f"/conversations/{session_id}")
    assert detail_resp.status_code == 200
    assert len(detail_resp.json()["messages"]) == 2

    export_resp = api_client.get(f"/conversations/{session_id}/export?fmt=markdown")
    assert export_resp.status_code == 200
    assert "Hello chatbot" in export_resp.text

    del_resp = api_client.delete(f"/conversations/{session_id}")
    assert del_resp.status_code == 200
    assert api_client.get(f"/conversations/{session_id}").status_code == 404


def test_chat_stream_sse(api_client: TestClient) -> None:
    with api_client.stream(
        "POST",
        "/chat/stream",
        json={"message": "Stream check"},
    ) as resp:
        assert resp.status_code == 200
        events = [
            json.loads(line[6:])
            for line in resp.iter_lines()
            if line.startswith("data: ")
        ]

    assert any(e.get("delta") for e in events)
    final = events[-1]
    assert final["done"] is True
    assert final["usage"]["total_tokens"] == 14


def test_upload_and_rag_chat(api_client: TestClient) -> None:
    bad_upload = api_client.post(
        "/upload",
        files={"file": ("malware.exe", b"binary", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400

    good_upload = api_client.post(
        "/upload",
        files={
            "file": (
                "policy.txt",
                b"Our warranty covers hardware defects for 24 months.",
                "text/plain",
            )
        },
    )
    assert good_upload.status_code == 200
    assert good_upload.json()["chunks_indexed"] >= 1

    rag_resp = api_client.post(
        "/chat",
        json={"message": "How long is the warranty?", "use_rag": True},
    )
    assert rag_resp.status_code == 200
    assert "policy.txt" in rag_resp.json()["sources"]
