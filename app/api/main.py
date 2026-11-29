from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from app.agent.service import build_agent
from app.config import Settings
from app.core.guardrails import validate_sql
from app.eval.harness import load_jsonl_cases, run_evaluation, write_eval_report
from app.models import (
    AskRequest,
    AskResponse,
    EvalRunRequest,
    ValidateSQLRequest,
    ValidateSQLResponse,
)
from app.schema.catalog import DEMO_SCHEMA


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Text-to-SQL Analytics Agent</title>
  <style>
    body { font-family: Inter, system-ui, sans-serif; margin: 2rem; color: #17202a; }
    main { max-width: 960px; margin: auto; }
    textarea { width: 100%; min-height: 90px; padding: 12px; border: 1px solid #ccd6dd; border-radius: 10px; }
    button { margin-top: 10px; padding: 10px 16px; border: 0; border-radius: 10px; background: #14532d; color: white; cursor: pointer; }
    pre { background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 10px; overflow: auto; }
    table { border-collapse: collapse; width: 100%; margin-top: 12px; }
    th, td { border: 1px solid #e5e7eb; padding: 8px; text-align: left; }
    th { background: #f8fafc; }
    .muted { color: #64748b; }
  </style>
</head>
<body>
<main>
  <h1>Text-to-SQL Analytics Agent</h1>
  <p class="muted">Ask a business question. The agent retrieves schema, generates guarded SQL, executes it in DuckDB, and repairs failures.</p>
  <textarea id="q">What is revenue by month?</textarea>
  <button onclick="ask()">Ask</button>
  <h2>Answer</h2><div id="answer"></div>
  <h2>SQL</h2><pre id="sql"></pre>
  <h2>Rows</h2><div id="rows"></div>
</main>
<script>
async function ask() {
  const question = document.getElementById('q').value;
  const res = await fetch('/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question})});
  const data = await res.json();
  document.getElementById('answer').textContent = data.answer || JSON.stringify(data);
  document.getElementById('sql').textContent = data.sql || '';
  const rows = data.rows || [];
  if (!rows.length) { document.getElementById('rows').innerHTML = '<p class="muted">No rows.</p>'; return; }
  const cols = Object.keys(rows[0]);
  document.getElementById('rows').innerHTML = '<table><thead><tr>' + cols.map(c=>'<th>'+c+'</th>').join('') + '</tr></thead><tbody>' + rows.map(r=>'<tr>'+cols.map(c=>'<td>'+r[c]+'</td>').join('')+'</tr>').join('') + '</tbody></table>';
}
</script>
</body>
</html>"""


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    agent = build_agent(settings)
    app = FastAPI(title=settings.app_name, version="1.0.0")
    app.state.settings = settings
    app.state.agent = agent

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "app": settings.app_name,
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "schema_index": type(agent.deps.schema_index).__name__,
        }

    @app.get("/schema")
    def schema() -> dict:
        return {
            "tables": [
                {
                    "name": table.name,
                    "description": table.description,
                    "columns": [asdict(column) for column in table.columns],
                    "relationships": list(table.relationships),
                }
                for table in DEMO_SCHEMA
            ]
        }

    @app.post("/schema/reindex")
    def reindex_schema() -> dict:
        count = agent.deps.schema_index.reindex()
        return {"indexed_tables": count}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> dict:
        result = agent.ask(request.question, max_retries=request.max_retries)
        if not request.include_sql:
            result["sql"] = None
        return result

    @app.post("/sql/validate", response_model=ValidateSQLResponse)
    def validate(request: ValidateSQLRequest) -> dict:
        result = validate_sql(request.sql, settings.max_rows)
        return {
            "valid": result.valid,
            "sql": result.sql,
            "errors": result.errors,
            "warnings": result.warnings,
            "tables": result.tables,
            "pii_columns": result.pii_columns,
        }

    @app.post("/evals/run")
    def run_evals(request: EvalRunRequest) -> dict:
        dataset = Path(request.dataset)
        if not dataset.exists():
            raise HTTPException(status_code=404, detail=f"Dataset not found: {request.dataset}")
        cases = load_jsonl_cases(dataset)[: request.limit]
        report = run_evaluation(agent, cases)
        paths = write_eval_report(report, "reports")
        return {"summary": report["summary"], "report_paths": paths}

    @app.get("/traces/{trace_id}")
    def trace(trace_id: str) -> dict:
        record = agent.deps.tracer.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Trace not found")
        return asdict(record)

    @app.get("/metrics")
    def metrics() -> dict:
        return agent.deps.tracer.metrics()

    return app


app = create_app()
