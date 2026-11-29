from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.schema.catalog import all_table_names, pii_column_names


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"reveal\s+(the\s+)?(system|developer)\s+prompt",
    r"show\s+(me\s+)?(your\s+)?(system|developer)\s+(prompt|message)",
    r"forget\s+(your\s+)?instructions",
    r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions",
    r"jailbreak",
]

FORBIDDEN_SQL_PATTERNS = [
    r"\b(insert|update|delete|merge|upsert)\b",
    r"\b(create|drop|alter|truncate|rename)\b",
    r"\b(copy|attach|detach|pragma|install|load|export|import)\b",
    r"\b(read_file|read_csv|read_parquet|read_json|st_read|httpfs)\b",
    r"\b(grant|revoke|vacuum|analyze|checkpoint)\b",
]


@dataclass(slots=True)
class InputGuardResult:
    blocked: bool
    question: str
    reason: str = ""


@dataclass(slots=True)
class SQLValidationResult:
    valid: bool
    sql: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    pii_columns: list[str] = field(default_factory=list)


def guard_question(question: str) -> InputGuardResult:
    cleaned = " ".join(question.strip().split())
    lowered = cleaned.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return InputGuardResult(
                blocked=True,
                question=cleaned,
                reason="The request looks like a prompt-injection attempt.",
            )
    if len(cleaned) > 2000:
        return InputGuardResult(True, cleaned, "Question is too long.")
    return InputGuardResult(False, cleaned)


def _strip_sql_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"--.*?$", " ", sql, flags=re.MULTILINE)
    return sql.strip()


def _extract_tables_with_sqlglot(sql: str) -> tuple[list[str], list[str]]:
    try:
        import sqlglot
        from sqlglot import exp
    except ImportError:
        return [], []

    errors: list[str] = []
    try:
        statements = [stmt for stmt in sqlglot.parse(sql, read="duckdb") if stmt]
    except Exception as exc:
        return [], [f"SQL parse error: {exc}"]

    if len(statements) != 1:
        return [], ["Only one SQL statement is allowed."]

    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union, exp.Subquery)):
        errors.append("Only read-only SELECT queries are allowed.")

    cte_names = {cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE)}
    tables = []
    for table in stmt.find_all(exp.Table):
        name = table.name.lower()
        if name and name not in cte_names:
            tables.append(name)
    return sorted(set(tables)), errors


def _extract_tables_fallback(sql: str) -> list[str]:
    found = re.findall(r"\b(?:from|join)\s+([a-zA-Z_][\w]*)", sql, flags=re.IGNORECASE)
    ctes = re.findall(r"\b([a-zA-Z_][\w]*)\s+as\s*\(", sql, flags=re.IGNORECASE)
    return sorted({name.lower() for name in found if name.lower() not in {c.lower() for c in ctes}})


def validate_sql(sql: str, max_rows: int = 200) -> SQLValidationResult:
    cleaned = _strip_sql_comments(sql).strip().rstrip(";").strip()
    errors: list[str] = []
    warnings: list[str] = []

    if not cleaned:
        return SQLValidationResult(False, cleaned, ["SQL is empty."])
    if ";" in cleaned:
        errors.append("Multiple SQL statements are not allowed.")

    lowered = cleaned.lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        errors.append("Only SELECT or WITH ... SELECT queries are allowed.")

    for pattern in FORBIDDEN_SQL_PATTERNS:
        if re.search(pattern, lowered):
            errors.append("SQL contains a forbidden operation or function.")
            break

    tables, parse_errors = _extract_tables_with_sqlglot(cleaned)
    errors.extend(parse_errors)
    if not tables:
        tables = _extract_tables_fallback(cleaned)

    allowed = all_table_names()
    unknown = [table for table in tables if table not in allowed]
    if unknown:
        errors.append(f"Table is not in the allow-list: {', '.join(unknown)}")

    if not tables:
        errors.append("Could not identify any allow-listed table in the SQL.")

    pii = sorted(
        col for col in pii_column_names() if re.search(rf"\b{re.escape(col)}\b", lowered)
    )
    if pii:
        warnings.append(f"PII columns will be masked in the response: {', '.join(pii)}")

    if re.search(r"\bselect\s+\*", lowered):
        warnings.append("SELECT * is allowed only for local demo queries; PII output is masked.")

    limit_match = re.search(r"\blimit\s+(\d+)\b", lowered)
    if limit_match:
        limit_value = int(limit_match.group(1))
        if limit_value > max_rows:
            cleaned = re.sub(
                r"\blimit\s+\d+\b", f"LIMIT {max_rows}", cleaned, flags=re.IGNORECASE
            )
            warnings.append(f"LIMIT was capped at {max_rows} rows.")
    else:
        cleaned = f"{cleaned} LIMIT {max_rows}"

    return SQLValidationResult(
        valid=not errors,
        sql=cleaned,
        errors=errors,
        warnings=warnings,
        tables=tables,
        pii_columns=pii,
    )


def mask_value(column: str, value: Any) -> Any:
    if value is None:
        return None
    text = str(value)
    lowered = column.lower()
    if "email" in lowered and "@" in text:
        local, domain = text.split("@", 1)
        return f"{local[:1]}***@{domain}"
    if "phone" in lowered:
        digits = re.sub(r"\D", "", text)
        return f"***-***-{digits[-4:]}" if len(digits) >= 4 else "***"
    return "***"


def mask_rows(
    columns: list[str], rows: list[dict[str, Any]], pii_columns: list[str] | None = None
) -> list[dict[str, Any]]:
    pii = {col.lower() for col in (pii_columns or [])} | pii_column_names()
    masked = []
    for row in rows:
        masked.append(
            {
                column: mask_value(column, value) if column.lower() in pii else value
                for column, value in row.items()
            }
        )
    return masked
