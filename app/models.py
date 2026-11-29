from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    max_retries: int | None = Field(default=None, ge=0, le=5)
    include_sql: bool = True


class ValidateSQLRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=10000)


class EvalRunRequest(BaseModel):
    dataset: str = "data/evals/domain_questions.jsonl"
    limit: int = Field(default=20, ge=1, le=300)


class AskResponse(BaseModel):
    question: str
    answer: str
    sql: str | None = None
    columns: list[str] = []
    rows: list[dict[str, Any]] = []
    row_count: int = 0
    attempts: int = 0
    status: str
    trace_id: str
    latency_ms: float
    schema_tables: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []
    usage: dict[str, Any] = {}


class ValidateSQLResponse(BaseModel):
    valid: bool
    sql: str
    errors: list[str] = []
    warnings: list[str] = []
    tables: list[str] = []
    pii_columns: list[str] = []
