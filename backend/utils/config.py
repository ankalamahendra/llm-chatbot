"""Centralized application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Resolve the project root directory (llm-chatbot/) and load .env if present
BASE_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)


def _get_bool(key: str, default: bool = False) -> bool:
    """Parse boolean environment variables safely."""
    value = os.getenv(key)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable container for application-wide configuration."""

    # Application
    app_name: str = os.getenv("APP_NAME", "LLM Conversational AI")
    app_env: str = os.getenv("APP_ENV", "development")
    debug: bool = _get_bool("DEBUG", True)
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # LLM Provider
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_base_url: str | None = os.getenv("LLM_BASE_URL") or None
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))

    # Memory
    max_history_messages: int = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))

    # Database
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./data/chatbot.db")

    # RAG
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "openai")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    vector_store_dir: str = os.getenv("VECTOR_STORE_DIR", "./data/faiss_index")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k_results: int = int(os.getenv("TOP_K_RESULTS", "4"))

    # Server
    backend_host: str = os.getenv("BACKEND_HOST", "127.0.0.1")
    backend_port: int = int(os.getenv("BACKEND_PORT", "8000"))
    backend_url: str = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")


# Singleton settings instance imported across modules
settings = Settings()
