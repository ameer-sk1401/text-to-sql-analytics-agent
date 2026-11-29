from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.db.seed import create_demo_database


@dataclass(slots=True)
class QueryResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    execution_ms: float


class SandboxError(RuntimeError):
    pass


def normalize_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


class DuckDBSandbox:
    """Read-only DuckDB executor with row and time limits."""

    def __init__(self, db_path: str, max_rows: int = 200, timeout_seconds: float = 10.0) -> None:
        self.db_path = db_path
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds
        self.ensure_database()

    def ensure_database(self) -> None:
        if self.db_path == ":memory:":
            return
        path = Path(self.db_path)
        if not path.exists():
            create_demo_database(path)

    def execute(self, sql: str) -> QueryResult:
        result_box: dict[str, Any] = {}
        error_box: dict[str, BaseException] = {}
        connection_holder: dict[str, Any] = {}

        def run() -> None:
            try:
                import duckdb
            except ImportError as exc:
                error_box["error"] = SandboxError(
                    "duckdb is not installed; install requirements.txt first."
                )
                return

            started = time.perf_counter()
            conn = None
            try:
                if self.db_path == ":memory:":
                    conn = duckdb.connect(":memory:")
                    # Seed an in-memory database through a temporary file-backed seed.
                    tmp_path = Path("/tmp/text_to_sql_demo_seed.duckdb")
                    if not tmp_path.exists():
                        create_demo_database(tmp_path)
                    conn.execute(f"ATTACH '{tmp_path}' AS demo (READ_ONLY)")
                    conn.execute("USE demo")
                else:
                    conn = duckdb.connect(self.db_path, read_only=True)
                connection_holder["conn"] = conn
                cursor = conn.execute(sql)
                columns = [desc[0] for desc in cursor.description or []]
                fetched = cursor.fetchmany(self.max_rows + 1)
                truncated = len(fetched) > self.max_rows
                fetched = fetched[: self.max_rows]
                rows = [
                    {column: normalize_value(value) for column, value in zip(columns, row)}
                    for row in fetched
                ]
                result_box["result"] = QueryResult(
                    columns=columns,
                    rows=rows,
                    row_count=len(rows),
                    truncated=truncated,
                    execution_ms=(time.perf_counter() - started) * 1000,
                )
            except BaseException as exc:  # surfaced as a repair signal to the agent
                error_box["error"] = exc
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(self.timeout_seconds)
        if thread.is_alive():
            conn = connection_holder.get("conn")
            if conn is not None:
                try:
                    conn.interrupt()
                except Exception:
                    pass
            raise SandboxError(f"Query timed out after {self.timeout_seconds:.1f} seconds.")
        if "error" in error_box:
            raise SandboxError(str(error_box["error"]))
        return result_box["result"]
