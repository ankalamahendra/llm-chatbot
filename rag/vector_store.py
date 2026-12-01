"""Persistent FAISS vector store for similarity search over document chunks."""

from dataclasses import dataclass
import json
from pathlib import Path
import faiss
import numpy as np

from backend.utils.config import BASE_DIR, settings
from backend.utils.exceptions import ChatbotError
from backend.utils.logger import get_logger
from rag.text_splitter import TextChunk

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """A matched text chunk paired with its cosine similarity score."""

    chunk: TextChunk
    score: float


def _resolve_store_dir(raw_dir: str | None) -> Path:
    """Resolve the FAISS index directory relative to the project root."""
    path = Path(raw_dir or settings.vector_store_dir)
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()
    return path


class FAISSVectorStore:
    """Stores normalized embeddings in FAISS IndexFlatIP with JSON chunk metadata."""

    def __init__(self, store_dir: Path | str | None = None) -> None:
        self.store_dir = _resolve_store_dir(str(store_dir) if store_dir else None)
        self.index_path = self.store_dir / "index.faiss"
        self.meta_path = self.store_dir / "metadata.json"
        self.index: faiss.Index | None = None
        self.chunks: list[TextChunk] = []
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        """Load an existing FAISS index and chunk metadata from disk if present."""
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            raw_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.chunks = [TextChunk.from_dict(item) for item in raw_meta]
            logger.info(
                "Loaded FAISS index with %s chunks from %s",
                len(self.chunks),
                self.store_dir,
            )

    def _save(self) -> None:
        """Persist the FAISS index and chunk metadata to disk."""
        if self.index is None:
            return
        self.store_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        serialized = [chunk.to_dict() for chunk in self.chunks]
        self.meta_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

    def add_chunks(self, chunks: list[TextChunk], embeddings: np.ndarray) -> int:
        """Add document chunks and their embeddings to the FAISS index."""
        if not chunks or embeddings.size == 0:
            return 0
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Number of chunks must match number of embedding vectors.")

        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
        elif self.index.d != dim:
            raise ChatbotError(
                f"Embedding dimension mismatch: existing index uses {self.index.d}, "
                f"current embedding model produced {dim}. Clear the index or match models.",
                status_code=400,
            )

        self.index.add(embeddings.astype(np.float32))
        self.chunks.extend(chunks)
        self._save()
        logger.info("Indexed %s chunks (total=%s)", len(chunks), len(self.chunks))
        return len(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[RetrievedChunk]:
        """Return the top-k most similar chunks for a normalized query vector."""
        if self.index is None or not self.chunks:
            return []

        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_embedding.astype(np.float32), k)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(RetrievedChunk(chunk=self.chunks[idx], score=float(score)))
        return results

    def list_sources(self) -> list[str]:
        """Return a sorted list of unique indexed document filenames."""
        return sorted({chunk.source for chunk in self.chunks})

    def clear(self) -> None:
        """Remove all vectors and metadata from memory and disk."""
        self.index = None
        self.chunks = []
        if self.index_path.exists():
            self.index_path.unlink()
        if self.meta_path.exists():
            self.meta_path.unlink()
