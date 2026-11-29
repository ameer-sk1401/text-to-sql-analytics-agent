from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    cleaned_question: str
    trace_id: str
    max_retries: int
    blocked: bool
    block_reason: str
    schema_tables: list[str]
    schema_text: str
    generated_sql: str
    sql: str
    validation_valid: bool
    pii_columns: list[str]
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    answer: str
    status: str
    attempts: int
    error_feedback: str
    errors: list[str]
    warnings: list[str]
