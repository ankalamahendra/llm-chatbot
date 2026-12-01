"""Split loaded documents into overlapping chunks suitable for embedding."""

from dataclasses import dataclass
from uuid import uuid4
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.utils.config import settings
from rag.document_loader import LoadedDocument


@dataclass(frozen=True)
class TextChunk:
    """A single chunk of text paired with its origin metadata."""

    chunk_id: str
    text: str
    source: str
    page: int | None = None
    chunk_index: int = 0

    def to_dict(self) -> dict[str, object]:
        """Serialize chunk metadata for JSON persistence."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source,
            "page": self.page,
            "chunk_index": self.chunk_index,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "TextChunk":
        """Reconstruct a TextChunk from JSON metadata."""
        return cls(
            chunk_id=str(data["chunk_id"]),
            text=str(data["text"]),
            source=str(data["source"]),
            page=int(data["page"]) if data.get("page") is not None else None,
            chunk_index=int(data.get("chunk_index", 0)),
        )


def split_documents(
    documents: list[LoadedDocument],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split extracted document sections into overlapping chunks."""
    resolved_size = chunk_size if chunk_size is not None else settings.chunk_size
    resolved_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[TextChunk] = []
    running_index = 0
    for doc in documents:
        parts = splitter.split_text(doc.text)
        for part in parts:
            cleaned = part.strip()
            if not cleaned:
                continue
            chunks.append(
                TextChunk(
                    chunk_id=str(uuid4()),
                    text=cleaned,
                    source=doc.source,
                    page=doc.page,
                    chunk_index=running_index,
                )
            )
            running_index += 1

    return chunks
