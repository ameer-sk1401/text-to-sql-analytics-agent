from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from app.agent.state import AgentState
from app.config import Settings
from app.core.guardrails import guard_question, mask_rows, validate_sql
from app.core.sql_sandbox import DuckDBSandbox, SandboxError
from app.observability.tracing import TraceRecorder


@dataclass(slots=True)
class AgentDeps:
    settings: Settings
    schema_index: Any
    llm: Any
    sandbox: DuckDBSandbox
    tracer: TraceRecorder


def guard_input(state: AgentState, deps: AgentDeps) -> AgentState:
    started = time.perf_counter()
    result = guard_question(state["question"])
    deps.tracer.event(
        state["trace_id"],
        "guard_input",
        status="blocked" if result.blocked else "ok",
        latency_ms=(time.perf_counter() - started) * 1000,
        detail={"blocked": result.blocked, "reason": result.reason},
    )
    return {
        "cleaned_question": result.question,
        "blocked": result.blocked,
        "block_reason": result.reason,
        "status": "blocked" if result.blocked else "running",
    }


def retrieve_schema(state: AgentState, deps: AgentDeps) -> AgentState:
    started = time.perf_counter()
    hits = deps.schema_index.search(state["cleaned_question"], deps.settings.schema_top_k)
    # Orders is the fact table for most analytics questions; include it when a
    # related dimension table was retrieved but orders was missed.
    tables = [hit.table.name for hit in hits]
    if any(name in tables for name in {"customers", "products", "order_items", "payments"}):
        if "orders" not in tables:
            extra = deps.schema_index.search("orders revenue order_date status total", 1)
            hits = hits + extra
            tables = [hit.table.name for hit in hits]
    schema_text = "\n\n".join(hit.text for hit in hits)
    deps.tracer.event(
        state["trace_id"],
        "retrieve_schema",
        latency_ms=(time.perf_counter() - started) * 1000,
        detail={"tables": tables, "scores": [round(hit.score, 4) for hit in hits]},
    )
    return {"schema_tables": tables, "schema_text": schema_text}


def generate_sql(state: AgentState, deps: AgentDeps) -> AgentState:
    attempts = int(state.get("attempts", 0)) + 1
    feedback = state.get("error_feedback") or None
    previous_sql = state.get("generated_sql") if feedback else None
    try:
        response = deps.llm.generate_sql(
            question=state["cleaned_question"],
            schema_text=state.get("schema_text", ""),
            previous_sql=previous_sql,
            error_feedback=feedback,
        )
    except Exception as exc:
        deps.tracer.event(
            state["trace_id"],
            "generate_sql",
            status="error",
            detail={"attempt": attempts, "error": str(exc)},
        )
        return {
            "attempts": attempts,
            "status": "failed",
            "errors": [*state.get("errors", []), f"LLM generation failed: {exc}"],
            "error_feedback": "",
        }

    deps.tracer.event(
        state["trace_id"],
        "generate_sql",
        latency_ms=response.latency_ms,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        detail={
            "attempt": attempts,
            "model": response.model,
            "question": state["cleaned_question"],
            "sql": response.sql,
            "repair": bool(feedback),
        },
    )
    return {
        "attempts": attempts,
        "generated_sql": response.sql,
        "sql": response.sql,
        "error_feedback": "",
    }


def validate_generated_sql(state: AgentState, deps: AgentDeps) -> AgentState:
    started = time.perf_counter()
    result = validate_sql(state.get("generated_sql", ""), deps.settings.max_rows)
    deps.tracer.event(
        state["trace_id"],
        "validate_sql",
        status="ok" if result.valid else "error",
        latency_ms=(time.perf_counter() - started) * 1000,
        detail={
            "valid": result.valid,
            "errors": result.errors,
            "warnings": result.warnings,
            "tables": result.tables,
        },
    )
    errors = [*state.get("errors", [])]
    if not result.valid:
        errors.extend(result.errors)
    return {
        "validation_valid": result.valid,
        "sql": result.sql if result.valid else state.get("generated_sql", ""),
        "pii_columns": result.pii_columns,
        "warnings": [*state.get("warnings", []), *result.warnings],
        "errors": errors,
        "error_feedback": "" if result.valid else "; ".join(result.errors),
    }


def execute_sql(state: AgentState, deps: AgentDeps) -> AgentState:
    try:
        result = deps.sandbox.execute(state["sql"])
    except SandboxError as exc:
        deps.tracer.event(
            state["trace_id"],
            "execute_sql",
            status="error",
            detail={"sql": state.get("sql"), "error": str(exc)},
        )
        return {
            "status": "running",
            "errors": [*state.get("errors", []), str(exc)],
            "error_feedback": str(exc),
        }

    rows = mask_rows(result.columns, result.rows, state.get("pii_columns", []))
    warnings = [*state.get("warnings", [])]
    if result.truncated:
        warnings.append(f"Result was truncated to {deps.settings.max_rows} rows.")
    deps.tracer.event(
        state["trace_id"],
        "execute_sql",
        latency_ms=result.execution_ms,
        detail={
            "sql": state.get("sql"),
            "row_count": result.row_count,
            "truncated": result.truncated,
        },
    )
    return {
        "status": "success",
        "columns": result.columns,
        "rows": rows,
        "row_count": result.row_count,
        "truncated": result.truncated,
        "warnings": warnings,
        "error_feedback": "",
    }


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def summarize_result(state: AgentState) -> str:
    rows = state.get("rows", [])
    columns = state.get("columns", [])
    if not rows:
        return "I ran the query successfully, but it returned no rows."
    if len(rows) == 1 and len(columns) == 1:
        column = columns[0].replace("_", " ")
        return f"The {column} is {_format_value(rows[0][columns[0]])}."
    first = rows[0]
    first_text = ", ".join(f"{col}={_format_value(first[col])}" for col in columns)
    if len(rows) == 1:
        return f"I found one result: {first_text}."
    return f"I found {len(rows)} rows. The first result is {first_text}."


def format_answer(state: AgentState, deps: AgentDeps) -> AgentState:
    if state.get("blocked"):
        answer = "I cannot run that request because it appears to contain prompt-injection instructions."
        status = "blocked"
    elif state.get("status") == "success":
        answer = summarize_result(state)
        status = "success"
    else:
        answer = "I could not produce a safe, executable SQL query for that question."
        status = "failed"
    deps.tracer.event(
        state["trace_id"],
        "format_answer",
        status=status,
        detail={"answer": answer},
    )
    return {"answer": answer, "status": status}
