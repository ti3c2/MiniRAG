import logging
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    project_root: Path = Path(__file__).resolve().parents[1]
    log_level: int = logging.INFO

    openai_api_base: str = "http://localhost:8000/v1"
    openai_api_key: str = "EMPTY"
    openai_model: str = "local-model"

    openai_emb_api_base: str = "http://localhost:8000/v1"
    openai_emb_model: str = "jinaai/jina-embeddings-v3"
    openai_embedding_dim: int = 1024
    openai_embedding_max_tokens: int = 8190

    openai_llm_max_async: int = 100
    openai_emb_max_async: int = 100

    vector_db_reset_on_dim_mismatch: bool = True

    max_parallel_insert: int = 64
    max_parallel_qa: int = 64
    openai_emb_batch_size: int = 64
    reprocess_all_docs_on_insert: bool = False

    model_config = SettingsConfigDict(
        env_file=project_root / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
