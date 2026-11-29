from __future__ import annotations

from app.agent.graph import TextToSQLAgent
from app.agent.nodes import AgentDeps
from app.config import Settings
from app.core.sql_sandbox import DuckDBSandbox
from app.llm.client import build_llm
from app.observability.tracing import TraceRecorder
from app.schema.vector_store import build_schema_index


def build_agent(
    settings: Settings | None = None,
    *,
    llm=None,
    sandbox: DuckDBSandbox | None = None,
    schema_index=None,
    tracer: TraceRecorder | None = None,
) -> TextToSQLAgent:
    settings = settings or Settings.from_env()
    settings.ensure_local_dirs()
    deps = AgentDeps(
        settings=settings,
        schema_index=schema_index or build_schema_index(settings),
        llm=llm or build_llm(settings),
        sandbox=sandbox
        or DuckDBSandbox(
            settings.duckdb_path,
            max_rows=settings.max_rows,
            timeout_seconds=settings.query_timeout_seconds,
        ),
        tracer=tracer or TraceRecorder(settings),
    )
    return TextToSQLAgent(deps)
