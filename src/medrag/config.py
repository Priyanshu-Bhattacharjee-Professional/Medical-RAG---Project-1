"""Central configuration. Every value can be overridden with a MEDRAG_* environment variable,
so the same image runs unchanged in development, CI and production."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

KeywordScoring = Literal["idf", "ts_rank"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEDRAG_", env_file=".env", extra="ignore")

    # --- Paths (raw downloads and processed JSONL; mounted as a volume in containers) ------
    data_dir: Path = Path("data")

    # --- PostgreSQL + pgvector ---------------------------------------------------------------
    database_url: str = "postgresql://medrag:medrag@localhost:5432/medrag"
    db_pool_min: int = 1
    db_pool_max: int = 8

    # --- LLM (Ollama) ------------------------------------------------------------------------
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen3.5:4b"  # qwen3.5:9b for better answers if RAM/latency allow
    judge_model: str = "qwen3.5:4b"  # evaluation only; use the strongest model you can run
    llm_num_ctx: int = 8192
    llm_temperature: float = 0.0
    llm_think: bool | None = False  # disable "thinking" output on hybrid-reasoning models
    llm_timeout_s: float = 300.0
    llm_keep_alive: str = "30m"
    use_query_analysis: bool = True

    # --- Embeddings / reranking (local Sentence Transformers) ---------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    reranker_model: str = "BAAI/bge-reranker-base"
    device: str | None = None  # None = auto (cuda / mps / cpu)

    # --- Chunking ----------------------------------------------------------------------------
    chunk_max_chars: int = 1200
    chunk_min_chars: int = 200

    # --- Retrieval ---------------------------------------------------------------------------
    keyword_top_k: int = 50
    dense_top_k: int = 50
    # "idf": IDF-weighted lexeme matching (BM25-like); "ts_rank": Postgres ts_rank_cd only
    keyword_scoring: KeywordScoring = "idf"
    hnsw_ef_search: int = 100
    rrf_k: int = 60
    fused_top_k: int = 30  # candidates passed to the reranker
    final_top_k: int = 6  # passages passed to the LLM
    max_chunks_per_doc: int = 2
    use_reranker: bool = True
    # Evidence gate: if the best reranker score (0-1) is below this, the LLM is not called.
    # Calibrate with `medrag eval retrieval`.
    min_rerank_score: float = 0.10
    # Answers whose cited share of text is below this are flagged as weakly supported.
    min_citation_coverage: float = 0.6

    # --- API ---------------------------------------------------------------------------------
    log_level: str = "INFO"
    json_logs: bool = True

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def documents_path(self) -> Path:
        return self.processed_dir / "documents.jsonl"

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()
