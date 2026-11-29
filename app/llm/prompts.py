from __future__ import annotations

import json
from pathlib import Path

DEFAULT_FEWSHOTS = [
    {
        "question": "What is revenue by month?",
        "sql": "SELECT date_trunc('month', order_date) AS month, SUM(total) AS revenue FROM orders WHERE status = 'completed' GROUP BY 1 ORDER BY 1",
    },
    {
        "question": "Which customers spend the most?",
        "sql": "SELECT c.name AS customer, SUM(o.total) AS revenue FROM customers c JOIN orders o ON o.customer_id = c.customer_id WHERE o.status = 'completed' GROUP BY c.name ORDER BY revenue DESC LIMIT 5",
    },
    {
        "question": "How many orders are in each status?",
        "sql": "SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status ORDER BY order_count DESC",
    },
]


def load_optimized_prompt(path: str) -> dict:
    prompt_path = Path(path)
    if not prompt_path.exists():
        return {"system_suffix": "", "few_shots": DEFAULT_FEWSHOTS}
    try:
        data = json.loads(prompt_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"system_suffix": "", "few_shots": DEFAULT_FEWSHOTS}
    return {
        "system_suffix": data.get("system_suffix", ""),
        "few_shots": data.get("few_shots") or DEFAULT_FEWSHOTS,
    }


def build_messages(
    question: str,
    schema_text: str,
    optimized_prompt_path: str,
    previous_sql: str | None = None,
    error_feedback: str | None = None,
) -> list[dict[str, str]]:
    optimized = load_optimized_prompt(optimized_prompt_path)
    fewshots = "\n\n".join(
        f"Question: {item['question']}\nSQL: {item['sql']}"
        for item in optimized["few_shots"][:6]
    )
    system = f"""You are a careful Text-to-SQL analytics agent for DuckDB.
Return exactly one read-only SQL query. Do not include markdown fences or explanations.
Rules:
- Use only tables and columns in the retrieved schema.
- Prefer explicit joins and clear aliases.
- Use status = 'completed' for revenue unless the question says otherwise.
- Never write INSERT, UPDATE, DELETE, DDL, COPY, ATTACH, or PRAGMA statements.
- Avoid selecting raw PII such as email or phone unless the user explicitly asks for contact details.
- Add a sensible LIMIT for ranked or row-level questions.
{optimized['system_suffix']}""".strip()

    user_parts = [
        "Retrieved schema:",
        schema_text,
        "",
        "Examples:",
        fewshots,
        "",
        f"Question: {question}",
    ]
    if previous_sql and error_feedback:
        user_parts.extend(
            [
                "",
                "The previous SQL failed. Repair it using the error message.",
                f"Previous SQL: {previous_sql}",
                f"Error: {error_feedback}",
            ]
        )
    user_parts.append("\nSQL:")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)
