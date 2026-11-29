from __future__ import annotations

import logging
import time

from app.agent.nodes import (
    AgentDeps,
    execute_sql,
    format_answer,
    generate_sql,
    guard_input,
    retrieve_schema,
    validate_generated_sql,
)
from app.agent.state import AgentState

logger = logging.getLogger(__name__)


class TextToSQLAgent:
    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps
        self._graph = self._build_graph()

    def _build_graph(self):
        try:
            from langgraph.graph import END, StateGraph
        except ImportError:
            logger.info("langgraph is not installed; using the sequential fallback runner")
            return None

        graph = StateGraph(AgentState)
        graph.add_node("guard_input", lambda state: guard_input(state, self.deps))
        graph.add_node("retrieve_schema", lambda state: retrieve_schema(state, self.deps))
        graph.add_node("generate_sql", lambda state: generate_sql(state, self.deps))
        graph.add_node("validate_sql", lambda state: validate_generated_sql(state, self.deps))
        graph.add_node("execute_sql", lambda state: execute_sql(state, self.deps))
        graph.add_node("format_answer", lambda state: format_answer(state, self.deps))

        graph.set_entry_point("guard_input")
        graph.add_conditional_edges(
            "guard_input",
            lambda state: "format_answer" if state.get("blocked") else "retrieve_schema",
            {"format_answer": "format_answer", "retrieve_schema": "retrieve_schema"},
        )
        graph.add_edge("retrieve_schema", "generate_sql")
        graph.add_conditional_edges(
            "generate_sql",
            lambda state: "format_answer" if state.get("status") == "failed" else "validate_sql",
            {"format_answer": "format_answer", "validate_sql": "validate_sql"},
        )
        graph.add_conditional_edges(
            "validate_sql",
            self._after_validation,
            {
                "execute_sql": "execute_sql",
                "generate_sql": "generate_sql",
                "format_answer": "format_answer",
            },
        )
        graph.add_conditional_edges(
            "execute_sql",
            self._after_execution,
            {
                "generate_sql": "generate_sql",
                "format_answer": "format_answer",
            },
        )
        graph.add_edge("format_answer", END)
        return graph.compile()

    @staticmethod
    def _can_retry(state: AgentState) -> bool:
        return int(state.get("attempts", 0)) <= int(state.get("max_retries", 2))

    def _after_validation(self, state: AgentState) -> str:
        if state.get("validation_valid"):
            return "execute_sql"
        return "generate_sql" if self._can_retry(state) else "format_answer"

    def _after_execution(self, state: AgentState) -> str:
        if state.get("status") == "success":
            return "format_answer"
        return "generate_sql" if self._can_retry(state) else "format_answer"

    def _run_sequential(self, state: AgentState) -> AgentState:
        state.update(guard_input(state, self.deps))
        if state.get("blocked"):
            state.update(format_answer(state, self.deps))
            return state
        state.update(retrieve_schema(state, self.deps))
        while True:
            state.update(generate_sql(state, self.deps))
            if state.get("status") == "failed":
                break
            state.update(validate_generated_sql(state, self.deps))
            if not state.get("validation_valid"):
                if self._can_retry(state):
                    continue
                break
            state.update(execute_sql(state, self.deps))
            if state.get("status") == "success" or not self._can_retry(state):
                break
        state.update(format_answer(state, self.deps))
        return state

    def ask(self, question: str, max_retries: int | None = None) -> dict:
        started = time.perf_counter()
        trace_id = self.deps.tracer.start(question)
        initial: AgentState = {
            "question": question,
            "trace_id": trace_id,
            "max_retries": self.deps.settings.max_retries if max_retries is None else max_retries,
            "attempts": 0,
            "errors": [],
            "warnings": [],
            "status": "running",
        }
        if self._graph is not None:
            final = self._graph.invoke(initial, config={"recursion_limit": 25})
        else:
            final = self._run_sequential(initial)

        status = final.get("status", "failed")
        trace = self.deps.tracer.finish(trace_id, status)
        input_tokens = trace.input_tokens if trace else 0
        output_tokens = trace.output_tokens if trace else 0
        estimated_cost = (
            input_tokens / 1000 * self.deps.settings.input_cost_per_1k_tokens
            + output_tokens / 1000 * self.deps.settings.output_cost_per_1k_tokens
        )
        return {
            "question": question,
            "answer": final.get("answer", ""),
            "sql": final.get("sql"),
            "columns": final.get("columns", []),
            "rows": final.get("rows", []),
            "row_count": final.get("row_count", 0),
            "attempts": final.get("attempts", 0),
            "status": status,
            "trace_id": trace_id,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "schema_tables": final.get("schema_tables", []),
            "warnings": final.get("warnings", []),
            "errors": final.get("errors", []),
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "estimated_cost_usd": round(estimated_cost, 6),
                "model": getattr(self.deps.llm, "model", "unknown"),
            },
        }
