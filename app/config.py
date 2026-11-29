from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    app_name: str = "Text-to-SQL Analytics Agent"
    environment: str = "local"
    llm_provider: str = "mock"  # mock | openai_compatible
    llm_base_url: str = "http://localhost:8001/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_temperature: float = 0.0
    duckdb_path: str = "data/demo.duckdb"
    postgres_dsn: str = ""
    use_pgvector: bool = False
    embedding_provider: str = "hashing"  # hashing | sentence_transformers
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    schema_top_k: int = 4
    max_retries: int = 2
    max_rows: int = 200
    query_timeout_seconds: float = 10.0
    trace_dir: str = "reports/traces"
    optimized_prompt_path: str = "artifacts/optimized_prompt.json"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    input_cost_per_1k_tokens: float = 0.00015
    output_cost_per_1k_tokens: float = 0.00060

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            app_name=os.getenv("APP_NAME", defaults.app_name),
            environment=os.getenv("APP_ENV", defaults.environment),
            llm_provider=os.getenv("LLM_PROVIDER", defaults.llm_provider),
            llm_base_url=os.getenv("LLM_BASE_URL", defaults.llm_base_url),
            llm_api_key=os.getenv("LLM_API_KEY", defaults.llm_api_key),
            llm_model=os.getenv("LLM_MODEL", defaults.llm_model),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", defaults.llm_temperature)),
            duckdb_path=os.getenv("DUCKDB_PATH", defaults.duckdb_path),
            postgres_dsn=os.getenv("POSTGRES_DSN", ""),
            use_pgvector=_bool(os.getenv("USE_PGVECTOR"), False),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", defaults.embedding_provider),
            embedding_model=os.getenv("EMBEDDING_MODEL", defaults.embedding_model),
            embedding_dim=int(os.getenv("EMBEDDING_DIM", defaults.embedding_dim)),
            schema_top_k=int(os.getenv("SCHEMA_TOP_K", defaults.schema_top_k)),
            max_retries=int(os.getenv("MAX_RETRIES", defaults.max_retries)),
            max_rows=int(os.getenv("MAX_ROWS", defaults.max_rows)),
            query_timeout_seconds=float(
                os.getenv("QUERY_TIMEOUT_SECONDS", defaults.query_timeout_seconds)
            ),
            trace_dir=os.getenv("TRACE_DIR", defaults.trace_dir),
            optimized_prompt_path=os.getenv(
                "OPTIMIZED_PROMPT_PATH", defaults.optimized_prompt_path
            ),
            langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY", ""),
            langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY", ""),
            langfuse_host=os.getenv("LANGFUSE_HOST", defaults.langfuse_host),
            input_cost_per_1k_tokens=float(
                os.getenv("INPUT_COST_PER_1K_TOKENS", defaults.input_cost_per_1k_tokens)
            ),
            output_cost_per_1k_tokens=float(
                os.getenv("OUTPUT_COST_PER_1K_TOKENS", defaults.output_cost_per_1k_tokens)
            ),
        )

    def ensure_local_dirs(self) -> None:
        Path(self.trace_dir).mkdir(parents=True, exist_ok=True)
        if self.duckdb_path != ":memory:":
            Path(self.duckdb_path).parent.mkdir(parents=True, exist_ok=True)
