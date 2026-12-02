from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings, read from AURAMIND_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="AURAMIND_", env_file=".env", extra="ignore")

    llm_provider: Literal["ollama", "extractive"] = "extractive"
    embeddings_provider: Literal["ollama", "hash"] = "hash"
    ollama_url: str = "http://localhost:11434"
    chat_model: str = "llama3.1:8b"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 768

    vector_store: Literal["memory", "pgvector"] = "memory"
    database_url: str = "postgresql://auramind:auramind@localhost:5432/auramind"

    top_k: int = 4
    chunk_words: int = 120
    chunk_overlap: int = 30
    request_timeout_s: float = 60.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
