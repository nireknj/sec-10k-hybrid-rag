"""Application configuration loaded from environment variables."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for ingestion, retrieval, reranking, and generation."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    qdrant_url: str | None = None
    qdrant_path: str = str(Path(__file__).resolve().parents[2] / "qdrant_data")
    filings_dir: str = str(Path(__file__).resolve().parents[2] / "data" / "filings")

    abstention_threshold: float = 0.45
    rrf_k: int = 60
    retrieval_top_k: int = 20
    final_top_k: int = 5

    collection_v1: str = "sec_10k_v1_naive"
    collection_v2: str = "sec_10k_v2_table"


settings = Settings()
