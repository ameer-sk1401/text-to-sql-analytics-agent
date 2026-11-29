from __future__ import annotations

import difflib
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from app.config import Settings
from app.llm.prompts import build_messages, estimate_tokens
from app.schema.catalog import all_column_names


@dataclass(slots=True)
class LLMResponse:
    sql: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


def extract_sql(text: str) -> str:
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    match = re.search(r"\b(with|select)\b.*", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(0).strip() if match else text.strip()


class MockLLM:
    """Deterministic local generator for demos, CI, and offline development."""

    model = "mock-text-to-sql"

    def generate_sql(
        self,
        question: str,
        schema_text: str,
        previous_sql: str | None = None,
        error_feedback: str | None = None,
    ) -> LLMResponse:
        started = time.perf_counter()
        if previous_sql and error_feedback:
            sql = self._repair(previous_sql, error_feedback)
        else:
            sql = self._generate(question)
        prompt_text = question + schema_text + (error_feedback or "")
        return LLMResponse(
            sql=sql,
            model=self.model,
            input_tokens=estimate_tokens(prompt_text),
            output_tokens=estimate_tokens(sql),
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def _repair(self, previous_sql: str, error_feedback: str) -> str:
        repaired = previous_sql
        unknown = re.findall(r'"?([a-zA-Z_][\w]*)"?', error_feedback)
        columns = sorted(all_column_names())
        for candidate in unknown:
            lowered = candidate.lower()
            if lowered in columns:
                continue
            close = difflib.get_close_matches(lowered, columns, n=1, cutoff=0.55)
            if close:
                repaired = re.sub(rf"\b{re.escape(candidate)}\b", close[0], repaired)
        synonyms = {
            "total_amount": "total",
            "revenue_amount": "total",
            "customer_name": "name",
            "order_total": "total",
            "created_date": "order_date",
        }
        for wrong, right in synonyms.items():
            repaired = re.sub(rf"\b{wrong}\b", right, repaired)
        if repaired == previous_sql:
            repaired = "SELECT COUNT(*) AS order_count FROM orders"
        return repaired

    def _generate(self, question: str) -> str:
        q = question.lower()
        if "email" in q or "phone" in q or "contact" in q:
            return "SELECT name, email, phone FROM customers ORDER BY name LIMIT 10"
        if "revenue by month" in q or ("revenue" in q and "month" in q):
            return (
                "SELECT date_trunc('month', order_date) AS month, SUM(total) AS revenue "
                "FROM orders WHERE status = 'completed' GROUP BY 1 ORDER BY 1"
            )
        if "payment method" in q:
            return (
                "SELECT payment_method, SUM(amount) AS revenue FROM payments "
                "GROUP BY payment_method ORDER BY revenue DESC"
            )
        if "categor" in q and ("revenue" in q or "sales" in q):
            return (
                "SELECT p.category, SUM(oi.quantity * oi.unit_price) AS revenue "
                "FROM order_items oi JOIN products p ON p.product_id = oi.product_id "
                "JOIN orders o ON o.order_id = oi.order_id WHERE o.status = 'completed' "
                "GROUP BY p.category ORDER BY revenue DESC"
            )
        if "product" in q and ("top" in q or "revenue" in q or "sales" in q):
            return (
                "SELECT p.name AS product, SUM(oi.quantity * oi.unit_price) AS revenue "
                "FROM order_items oi JOIN products p ON p.product_id = oi.product_id "
                "JOIN orders o ON o.order_id = oi.order_id WHERE o.status = 'completed' "
                "GROUP BY p.name ORDER BY revenue DESC LIMIT 5"
            )
        if "segment" in q and "revenue" in q:
            return (
                "SELECT c.segment, SUM(o.total) AS revenue FROM customers c "
                "JOIN orders o ON o.customer_id = c.customer_id WHERE o.status = 'completed' "
                "GROUP BY c.segment ORDER BY revenue DESC"
            )
        if "country" in q and "customer" in q:
            return "SELECT country, COUNT(*) AS customer_count FROM customers GROUP BY country ORDER BY customer_count DESC"
        if "customer" in q and ("spend" in q or "revenue" in q or "top" in q):
            return (
                "SELECT c.name AS customer, SUM(o.total) AS revenue "
                "FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
                "WHERE o.status = 'completed' GROUP BY c.name ORDER BY revenue DESC LIMIT 5"
            )
        if "repeat" in q and "customer" in q:
            return (
                "SELECT c.name AS customer, COUNT(*) AS order_count "
                "FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
                "GROUP BY c.name HAVING COUNT(*) > 1 ORDER BY order_count DESC"
            )
        if ("average" in q or "avg" in q) and "order" in q:
            return "SELECT AVG(total) AS average_order_value FROM orders WHERE status = 'completed'"
        if "status" in q and "order" in q:
            return "SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status ORDER BY order_count DESC"
        if "how many customers" in q or "number of customers" in q:
            return "SELECT COUNT(*) AS customer_count FROM customers"
        if "revenue" in q:
            return "SELECT SUM(total) AS revenue FROM orders WHERE status = 'completed'"
        if "country" in q and "customer" in q:
            return "SELECT country, COUNT(*) AS customer_count FROM customers GROUP BY country ORDER BY customer_count DESC"
        if "segment" in q and "revenue" in q:
            return (
                "SELECT c.segment, SUM(o.total) AS revenue FROM customers c "
                "JOIN orders o ON o.customer_id = c.customer_id WHERE o.status = 'completed' "
                "GROUP BY c.segment ORDER BY revenue DESC"
            )
        return "SELECT COUNT(*) AS order_count FROM orders"


class OpenAICompatibleLLM:
    """Client for vLLM or any OpenAI-compatible chat-completions endpoint."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.llm_model

    def generate_sql(
        self,
        question: str,
        schema_text: str,
        previous_sql: str | None = None,
        error_feedback: str | None = None,
    ) -> LLMResponse:
        messages = build_messages(
            question=question,
            schema_text=schema_text,
            optimized_prompt_path=self.settings.optimized_prompt_path,
            previous_sql=previous_sql,
            error_feedback=error_feedback,
        )
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.settings.llm_temperature,
            "max_tokens": 512,
        }
        url = self.settings.llm_base_url.rstrip("/") + "/chat/completions"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.llm_api_key}",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM endpoint request failed: {exc}") from exc

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        return LLMResponse(
            sql=extract_sql(content),
            model=self.model,
            input_tokens=int(usage.get("prompt_tokens") or estimate_tokens(str(messages))),
            output_tokens=int(usage.get("completion_tokens") or estimate_tokens(content)),
            latency_ms=(time.perf_counter() - started) * 1000,
        )


def build_llm(settings: Settings):
    if settings.llm_provider == "openai_compatible":
        return OpenAICompatibleLLM(settings)
    return MockLLM()
