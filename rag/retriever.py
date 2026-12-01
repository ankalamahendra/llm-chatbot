"""High-level RAG pipeline orchestrating ingestion and grounded context retrieval."""

from pathlib import Path

from backend.utils.config import settings
from backend.utils.logger import get_logger
from rag.document_loader import load_document
from rag.embeddings import EmbeddingService
from rag.text_splitter import split_documents
from rag.vector_store import FAISSVectorStore, RetrievedChunk

logger = get_logger(__name__)


class RAGRetriever:
    """Coordinates document ingestion, vector storage, and similarity retrieval."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: FAISSVectorStore | None = None,
        top_k: int | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.embeddings = embedding_service or EmbeddingService()
        self.vector_store = vector_store or FAISSVectorStore()
        self.top_k = top_k if top_k is not None else settings.top_k_results
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest_file(self, file_path: Path) -> int:
        """Extract text, split into chunks, embed, and store in FAISS."""
        documents = load_document(file_path)
        chunks = split_documents(
            documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not chunks:
            return 0

        vectors = self.embeddings.embed_texts([chunk.text for chunk in chunks])
        return self.vector_store.add_chunks(chunks, vectors)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Find the most relevant document chunks for a user question."""
        if not self.vector_store.chunks:
            return []
        query_vector = self.embeddings.embed_query(query)
        return self.vector_store.search(query_vector, top_k=top_k or self.top_k)

    def build_rag_context(
        self,
        query: str,
        top_k: int | None = None,
    ) -> tuple[str | None, list[str]]:
        """Format retrieved chunks into a grounded system context block and source list."""
        matches = self.retrieve(query=query, top_k=top_k)
        if not matches:
            return None, []

        context_lines = [
            "Use the following retrieved document excerpts to answer the user's question. "
            "If the excerpts do not contain the answer, say so clearly instead of guessing:"
        ]
        source_labels: list[str] = []

        for idx, match in enumerate(matches, start=1):
            page_tag = f" p.{match.chunk.page}" if match.chunk.page is not None else ""
            label = f"{match.chunk.source}{page_tag}"
            if label not in source_labels:
                source_labels.append(label)

            context_lines.append(
                f"\n[Excerpt {idx} | Source: {label} | Score: {match.score:.3f}]\n"
                f"{match.chunk.text}"
            )

        logger.info("Retrieved %s RAG chunks for query (%s sources)", len(matches), len(source_labels))
        return "\n".join(context_lines), source_labels

    def list_indexed_documents(self) -> list[str]:
        """Return unique filenames currently indexed in the vector store."""
        return self.vector_store.list_sources()
