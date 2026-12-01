"""Tests for RAG document loading, splitting, FAISS storage, and retrieval."""

from pathlib import Path
import pytest

from backend.utils.exceptions import ChatbotError
from rag.document_loader import load_document
from rag.retriever import RAGRetriever
from rag.text_splitter import split_documents
from rag.vector_store import FAISSVectorStore
from tests.conftest import FakeEmbeddingService


def test_load_txt_and_reject_invalid_files(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("FastAPI is a modern Python web framework.", encoding="utf-8")

    docs = load_document(txt_file)
    assert len(docs) == 1
    assert docs[0].source == "notes.txt"
    assert "FastAPI" in docs[0].text

    bad_file = tmp_path / "archive.zip"
    bad_file.write_bytes(b"PK")
    with pytest.raises(ChatbotError):
        load_document(bad_file)


def test_chunk_ingest_persist_and_retrieve(tmp_path: Path) -> None:
    doc_path = tmp_path / "guide.txt"
    doc_path.write_text(
        "Section 1: Refund Policy. Customers can request a refund within 30 days.\n\n"
        "Section 2: Support Hours. Our support team operates Monday through Friday.",
        encoding="utf-8",
    )

    docs = load_document(doc_path)
    chunks = split_documents(docs, chunk_size=90, chunk_overlap=20)
    assert len(chunks) >= 2

    index_dir = tmp_path / "faiss_index"
    retriever = RAGRetriever(
        embedding_service=FakeEmbeddingService(),
        vector_store=FAISSVectorStore(store_dir=index_dir),
        top_k=2,
        chunk_size=90,
        chunk_overlap=20,
    )
    count = retriever.ingest_file(doc_path)
    assert count >= 2
    assert retriever.list_indexed_documents() == ["guide.txt"]

    # Reload from disk to verify index persistence
    reloaded = RAGRetriever(
        embedding_service=FakeEmbeddingService(),
        vector_store=FAISSVectorStore(store_dir=index_dir),
        top_k=2,
    )
    context, sources = reloaded.build_rag_context("What is the refund policy within 30 days?")
    assert context is not None
    assert "Refund Policy" in context
    assert "guide.txt" in sources
