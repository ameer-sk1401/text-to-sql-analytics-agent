from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.config import Settings


@dataclass(slots=True)
class TraceEvent:
    step: str
    status: str
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    detail: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass(slots=True)
class TraceRecord:
    trace_id: str
    question: str
    status: str = "running"
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    events: list[TraceEvent] = field(default_factory=list)

    @property
    def latency_ms(self) -> float:
        end = self.finished_at or time.time()
        return (end - self.started_at) * 1000

    @property
    def input_tokens(self) -> int:
        return sum(event.input_tokens for event in self.events)

    @property
    def output_tokens(self) -> int:
        return sum(event.output_tokens for event in self.events)


class TraceRecorder:
    """Local JSONL tracing with optional Langfuse forwarding."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.trace_dir = Path(settings.trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.traces: dict[str, TraceRecord] = {}
        self._lock = threading.Lock()
        self._langfuse = self._build_langfuse()

    def _build_langfuse(self):
        if not (self.settings.langfuse_public_key and self.settings.langfuse_secret_key):
            return None
        try:
            from langfuse import Langfuse

            return Langfuse(
                public_key=self.settings.langfuse_public_key,
                secret_key=self.settings.langfuse_secret_key,
                host=self.settings.langfuse_host,
            )
        except Exception:
            return None

    def start(self, question: str) -> str:
        trace_id = str(uuid.uuid4())
        with self._lock:
            self.traces[trace_id] = TraceRecord(trace_id=trace_id, question=question)
        return trace_id

    def event(
        self,
        trace_id: str,
        step: str,
        status: str = "ok",
        latency_ms: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        detail: dict[str, Any] | None = None,
    ) -> None:
        event = TraceEvent(
            step=step,
            status=status,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            detail=detail or {},
        )
        with self._lock:
            trace = self.traces.get(trace_id)
            if trace:
                trace.events.append(event)
        self._append_jsonl(trace_id, event)
        self._forward_langfuse(trace_id, event)

    def finish(self, trace_id: str, status: str) -> TraceRecord | None:
        with self._lock:
            trace = self.traces.get(trace_id)
            if trace:
                trace.status = status
                trace.finished_at = time.time()
        if self._langfuse is not None:
            try:
                self._langfuse.flush()
            except Exception:
                pass
        return trace

    def get(self, trace_id: str) -> TraceRecord | None:
        return self.traces.get(trace_id)

    def metrics(self) -> dict[str, Any]:
        traces = list(self.traces.values())
        finished = [trace for trace in traces if trace.finished_at]
        successes = [trace for trace in finished if trace.status == "success"]
        input_tokens = sum(trace.input_tokens for trace in traces)
        output_tokens = sum(trace.output_tokens for trace in traces)
        estimated_cost = (
            input_tokens / 1000 * self.settings.input_cost_per_1k_tokens
            + output_tokens / 1000 * self.settings.output_cost_per_1k_tokens
        )
        return {
            "total_traces": len(traces),
            "finished_traces": len(finished),
            "success_rate": (len(successes) / len(finished)) if finished else 0.0,
            "average_latency_ms": (
                sum(trace.latency_ms for trace in finished) / len(finished) if finished else 0.0
            ),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": round(estimated_cost, 6),
        }

    def _append_jsonl(self, trace_id: str, event: TraceEvent) -> None:
        path = self.trace_dir / "traces.jsonl"
        payload = {"trace_id": trace_id, **asdict(event)}
        with self._lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, default=str) + "\n")

    def _forward_langfuse(self, trace_id: str, event: TraceEvent) -> None:
        if self._langfuse is None:
            return
        try:
            trace = self._langfuse.trace(id=trace_id, name="text-to-sql-agent")
            if event.step == "generate_sql":
                trace.generation(
                    name="sql-generation",
                    input=event.detail.get("question"),
                    output=event.detail.get("sql"),
                    usage={
                        "input": event.input_tokens,
                        "output": event.output_tokens,
                    },
                    metadata=event.detail,
                )
            else:
                trace.span(name=event.step, metadata=event.detail)
        except Exception:
            return
