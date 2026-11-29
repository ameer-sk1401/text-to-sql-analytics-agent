from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.agent.graph import TextToSQLAgent
from app.core.guardrails import validate_sql
from app.core.sql_sandbox import SandboxError


@dataclass(slots=True)
class EvalCase:
    id: str
    question: str
    gold_sql: str
    source: str = "domain"
    db_id: str = "ecommerce"


@dataclass(slots=True)
class EvalResult:
    id: str
    question: str
    source: str
    status: str
    execution_correct: bool
    sql_valid: bool
    attempts: int
    latency_ms: float
    estimated_cost_usd: float
    predicted_sql: str | None
    gold_sql: str
    error: str = ""


def load_jsonl_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        data = json.loads(line)
        cases.append(
            EvalCase(
                id=str(data.get("id") or f"case-{line_no}"),
                question=data["question"],
                gold_sql=data.get("gold_sql") or data.get("SQL") or data["sql"],
                source=data.get("source", "domain"),
                db_id=data.get("db_id", "ecommerce"),
            )
        )
    return cases


def load_bird_subset(path: str | Path, supported_db_ids: set[str] | None = None) -> list[EvalCase]:
    """Load a BIRD-style JSON or JSONL subset.

    BIRD dev files commonly contain fields such as question, SQL, and db_id.
    This loader keeps only databases supported by the local sandbox unless a
    caller supplies its own supported set.
    """
    supported = supported_db_ids or {"ecommerce"}
    path = Path(path)
    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        records = raw if isinstance(raw, list) else raw.get("data", [])
    else:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    cases: list[EvalCase] = []
    for idx, record in enumerate(records, start=1):
        db_id = record.get("db_id", "ecommerce")
        if db_id not in supported:
            continue
        cases.append(
            EvalCase(
                id=str(record.get("id") or record.get("question_id") or f"bird-{idx}"),
                question=record["question"],
                gold_sql=record.get("SQL") or record.get("gold_sql") or record["sql"],
                source="bird",
                db_id=db_id,
            )
        )
    return cases


def _normalize_value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, str):
        return value.strip().lower()
    return value


def _normalize_rows(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    normalized = []
    for row in rows:
        normalized.append(tuple(_normalize_value(row[key]) for key in sorted(row.keys())))
    return sorted(normalized, key=lambda item: str(item))


def results_match(predicted: list[dict[str, Any]], expected: list[dict[str, Any]]) -> bool:
    return _normalize_rows(predicted) == _normalize_rows(expected)


def run_evaluation(agent: TextToSQLAgent, cases: list[EvalCase]) -> dict[str, Any]:
    results: list[EvalResult] = []
    for case in cases:
        started = time.perf_counter()
        prediction = agent.ask(case.question)
        latency_ms = (time.perf_counter() - started) * 1000
        predicted_sql = prediction.get("sql")
        sql_valid = bool(predicted_sql and validate_sql(predicted_sql, agent.deps.settings.max_rows).valid)
        error = ""
        correct = False
        try:
            gold_validation = validate_sql(case.gold_sql, agent.deps.settings.max_rows)
            if not gold_validation.valid:
                raise SandboxError(f"Gold SQL failed validation: {gold_validation.errors}")
            expected = agent.deps.sandbox.execute(gold_validation.sql)
            correct = prediction.get("status") == "success" and results_match(
                prediction.get("rows", []), expected.rows
            )
        except Exception as exc:
            error = str(exc)
        if prediction.get("errors"):
            error = "; ".join(prediction["errors"][-2:])
        results.append(
            EvalResult(
                id=case.id,
                question=case.question,
                source=case.source,
                status=prediction.get("status", "failed"),
                execution_correct=correct,
                sql_valid=sql_valid,
                attempts=int(prediction.get("attempts", 0)),
                latency_ms=latency_ms,
                estimated_cost_usd=float(prediction.get("usage", {}).get("estimated_cost_usd", 0.0)),
                predicted_sql=predicted_sql,
                gold_sql=case.gold_sql,
                error=error,
            )
        )

    total = len(results)
    latencies = [result.latency_ms for result in results]
    summary = {
        "total_cases": total,
        "execution_accuracy": (
            sum(result.execution_correct for result in results) / total if total else 0.0
        ),
        "sql_validity_rate": (sum(result.sql_valid for result in results) / total if total else 0.0),
        "average_attempts": (sum(result.attempts for result in results) / total if total else 0.0),
        "latency_ms_p50": statistics.median(latencies) if latencies else 0.0,
        "latency_ms_p95": (
            statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else max(latencies, default=0.0)
        ),
        "average_cost_usd": (
            sum(result.estimated_cost_usd for result in results) / total if total else 0.0
        ),
        "total_cost_usd": sum(result.estimated_cost_usd for result in results),
    }
    return {"summary": summary, "results": [asdict(result) for result in results]}


def write_eval_report(report: dict[str, Any], output_dir: str | Path = "reports") -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "eval_report.json"
    md_path = output / "eval_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = report["summary"]
    lines = [
        "# Text-to-SQL Evaluation Report",
        "",
        f"- Total cases: {summary['total_cases']}",
        f"- Execution accuracy: {summary['execution_accuracy']:.2%}",
        f"- SQL validity rate: {summary['sql_validity_rate']:.2%}",
        f"- Average attempts: {summary['average_attempts']:.2f}",
        f"- Latency p50: {summary['latency_ms_p50']:.1f} ms",
        f"- Latency p95: {summary['latency_ms_p95']:.1f} ms",
        f"- Average estimated cost: ${summary['average_cost_usd']:.6f}",
        "",
        "## Failed cases",
        "",
    ]
    failures = [result for result in report["results"] if not result["execution_correct"]]
    if not failures:
        lines.append("No failed cases in this run.")
    for failure in failures:
        lines.extend(
            [
                f"### {failure['id']}: {failure['question']}",
                f"- Status: {failure['status']}",
                f"- Predicted SQL: `{failure['predicted_sql']}`",
                f"- Gold SQL: `{failure['gold_sql']}`",
                f"- Error: {failure['error'] or 'Result set did not match gold SQL.'}",
                "",
            ]
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
