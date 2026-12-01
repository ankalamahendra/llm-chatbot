"""Generate normalized vector embeddings using OpenAI or Sentence Transformers."""

import numpy as np
from openai import OpenAI

from backend.utils.config import settings
from backend.utils.exceptions import LLMConfigurationError, LLMServiceError
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize vectors along axis 1 so inner product equals cosine similarity."""
    if vectors.size == 0:
        return vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class EmbeddingService:
    """Unified embedding generator supporting OpenAI and local HuggingFace models."""

    def __init__(
        self,
        provider: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.provider = (provider or settings.embedding_provider).strip().lower()
        self.model_name = model_name or settings.embedding_model
        self._openai_client: OpenAI | None = None
        self._st_model = None

    def _get_openai_client(self) -> OpenAI:
        if self._openai_client is not None:
            return self._openai_client

        api_key = settings.openai_api_key.strip()
        if not api_key or api_key == "your_openai_api_key_here":
            if settings.llm_base_url:
                api_key = "local-llm"
            else:
                raise LLMConfigurationError(
                    "OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai. "
                    "Set it in .env or switch EMBEDDING_PROVIDER=huggingface."
                )

        self._openai_client = OpenAI(api_key=api_key, base_url=settings.llm_base_url)
        return self._openai_client

    def _get_sentence_transformer(self):
        if self._st_model is not None:
            return self._st_model

        from sentence_transformers import SentenceTransformer

        target_model = self.model_name
        # Provide a sensible local default if EMBEDDING_MODEL still points to OpenAI's model
        if target_model.startswith("text-embedding-"):
            target_model = "all-MiniLM-L6-v2"

        logger.info("Loading local SentenceTransformer model '%s'...", target_model)
        self._st_model = SentenceTransformer(target_model)
        return self._st_model

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Convert a list of text strings into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if self.provider == "huggingface":
            model = self._get_sentence_transformer()
            vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
            return _l2_normalize(np.asarray(vectors, dtype=np.float32))

        if self.provider == "openai":
            client = self._get_openai_client()
            all_vectors: list[list[float]] = []
            try:
                for start in range(0, len(texts), batch_size):
                    batch = texts[start : start + batch_size]
                    response = client.embeddings.create(model=self.model_name, input=batch)
                    all_vectors.extend(item.embedding for item in response.data)
            except Exception as exc:
                raise LLMServiceError(f"Embedding generation failed: {exc}") from exc
            return _l2_normalize(np.asarray(all_vectors, dtype=np.float32))

        raise LLMConfigurationError(
            f"Unsupported EMBEDDING_PROVIDER '{self.provider}'. Use 'openai' or 'huggingface'."
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single user search query into a 2D array of shape (1, dim)."""
        return self.embed_texts([query])
