"""Centralized configuration for the RAG + MCP Customer Support service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


BASE_DIR = Path(__file__).resolve().parent.parent


def _clean_env(name: str, default: str = "") -> str:
    """Read an env var and strip accidental whitespace or surrounding quotes from dashboards."""
    return os.getenv(name, default).strip().strip('"').strip("'")


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with safe defaults."""

    data_dir: str = os.getenv("DATA_DIR", str(BASE_DIR / "data"))
    chroma_path: str = os.getenv("CHROMA_DB_PATH", str(BASE_DIR / "chroma_db"))
    collection_name: str = os.getenv("CHROMA_COLLECTION", "customer_support_docs")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")
    vector_backend: str = _clean_env("VECTOR_BACKEND", "auto")  # auto | chroma | local

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    top_k_per_context: int = int(os.getenv("TOP_K_PER_CONTEXT", "3"))
    min_relevance_score: float = float(os.getenv("MIN_RELEVANCE_SCORE", "0.08"))
    enable_live_watcher: bool = os.getenv("ENABLE_LIVE_WATCHER", "true").lower() == "true"
    watch_interval_seconds: float = float(os.getenv("WATCH_INTERVAL_SECONDS", "2.0"))

    llm_provider: str = _clean_env("LLM_PROVIDER", "auto")  # auto | ollama | openai | gemini | extractive
    ollama_base_url: str = _clean_env("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = _clean_env("OLLAMA_MODEL", "mistral")
    openai_api_key: str = _clean_env("OPENAI_API_KEY", "")
    openai_model: str = _clean_env("OPENAI_MODEL", "gpt-4o-mini")
    gemini_api_key: str = _clean_env("GEMINI_API_KEY", "")
    gemini_model: str = _clean_env("GEMINI_MODEL", "gemini-flash-lite-latest")


def get_settings() -> Settings:
    """Return a fresh Settings snapshot from current environment variables."""
    return Settings(
        data_dir=os.getenv("DATA_DIR", str(BASE_DIR / "data")),
        chroma_path=os.getenv("CHROMA_DB_PATH", str(BASE_DIR / "chroma_db")),
        collection_name=os.getenv("CHROMA_COLLECTION", "customer_support_docs"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "cpu"),
        vector_backend=_clean_env("VECTOR_BACKEND", "auto"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
        top_k_per_context=int(os.getenv("TOP_K_PER_CONTEXT", "3")),
        min_relevance_score=float(os.getenv("MIN_RELEVANCE_SCORE", "0.08")),
        enable_live_watcher=os.getenv("ENABLE_LIVE_WATCHER", "true").lower() == "true",
        watch_interval_seconds=float(os.getenv("WATCH_INTERVAL_SECONDS", "2.0")),
        llm_provider=_clean_env("LLM_PROVIDER", "auto"),
        ollama_base_url=_clean_env("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=_clean_env("OLLAMA_MODEL", "mistral"),
        openai_api_key=_clean_env("OPENAI_API_KEY", ""),
        openai_model=_clean_env("OPENAI_MODEL", "gpt-4o-mini"),
        gemini_api_key=_clean_env("GEMINI_API_KEY", ""),
        gemini_model=_clean_env("GEMINI_MODEL", "gemini-flash-lite-latest"),
    )
