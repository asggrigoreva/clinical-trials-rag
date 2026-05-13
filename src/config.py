"""Centralized configuration via environment variables / .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "clinical_trials"

    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket: str = "clinical-trials"

    redis_url: str = "redis://localhost:6379/0"

    telegram_bot_token: str = ""

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    llm_provider: str = "groq"  # "groq", "openai", or "ollama"
    llm_api_key: str = ""       # Groq or OpenAI API key
    llm_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = 0.1
    llm_base_url: str = ""      # Override API base URL (auto-set per provider)

    retrieval_top_k: int = 5
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    chunk_size: int = 512
    chunk_overlap: int = 64

    scheduler_interval_hours: int = 24

    log_level: str = "INFO"


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
