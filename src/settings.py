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
    qa_retry_attempts: int = 3
    qa_retry_wait_min_seconds: float = 1.0
    qa_retry_wait_max_seconds: float = 8.0
    qa_skip_missing_context_rows: bool = True
    openai_emb_batch_size: int = 64
    reprocess_all_docs_on_insert: bool = False

    top_k: int = 10

    ragas_metrics: list[str] = [
        "faithfulness",
        "nv_accuracy",
        "nv_context_relevance",
        "nv_response_groundedness",
        "factual_correctness",
        "bleu_score",
        "rouge_score",
        "exact_match",
        "string_present",
        "non_llm_string_similarity",
    ]
    eval_llm: str = openai_model
    eval_llm_api_base: str = openai_api_base
    eval_embedding_model: str = openai_emb_model
    eval_embedding_model_api_base: str = openai_emb_api_base
    ragas_max_workers: int = 128
    ragas_max_retries: int = 5
    ragas_timeout: int = 1200
    ragas_batch_size: int | None = None

    ragas_max_evals: int = 0


    model_config = SettingsConfigDict(
        env_file=project_root / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
