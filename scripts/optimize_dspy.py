#!/usr/bin/env python3
"""Optimize Text-to-SQL prompts with DSPy when available.

The script has two modes:
1. DSPy mode: builds a DSPy Signature/Module and compiles few-shot demos when
   dspy-ai and an OpenAI-compatible LLM endpoint are configured.
2. Fallback mode: evaluates the current agent on a dev set and saves correct
   question/SQL pairs as few-shot demos. This keeps CI and CPU-only demos
   reproducible while preserving the same artifact format.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.service import build_agent
from app.config import Settings
from app.eval.harness import load_jsonl_cases, run_evaluation
from app.schema.catalog import full_schema_text


def fallback_optimize(dataset: str, output: str, limit: int) -> dict:
    agent = build_agent()
    cases = load_jsonl_cases(dataset)[:limit]
    report = run_evaluation(agent, cases)
    few_shots = []
    for result in report["results"]:
        if result["execution_correct"] and result["predicted_sql"]:
            few_shots.append({"question": result["question"], "sql": result["predicted_sql"]})
        if len(few_shots) >= 8:
            break
    artifact = {
        "optimizer": "fallback_execution_feedback",
        "system_suffix": "Prefer compact DuckDB SQL. Repair unknown columns by choosing the closest schema column. Use completed orders for revenue metrics.",
        "few_shots": few_shots,
        "dev_summary": report["summary"],
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact


def dspy_optimize(dataset: str, output: str, limit: int) -> dict:
    import dspy

    settings = Settings.from_env()
    lm = dspy.LM(
        model=f"openai/{settings.llm_model}",
        api_base=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=0.0,
    )
    dspy.configure(lm=lm)

    class TextToSQL(dspy.Signature):
        """Generate one read-only DuckDB SQL query for the question."""

        question: str = dspy.InputField()
        schema: str = dspy.InputField()
        sql: str = dspy.OutputField()

    class Program(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.generate = dspy.Predict(TextToSQL)

        def forward(self, question: str, schema: str):
            return self.generate(question=question, schema=schema)

    cases = load_jsonl_cases(dataset)[:limit]
    trainset = [
        dspy.Example(
            question=case.question,
            schema=full_schema_text(),
            sql=case.gold_sql,
        ).with_inputs("question", "schema")
        for case in cases
    ]

    def metric(example, prediction, trace=None) -> bool:
        predicted = (getattr(prediction, "sql", "") or "").strip().rstrip(";").lower()
        gold = example.sql.strip().rstrip(";").lower()
        return predicted == gold

    optimizer = dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=4, max_labeled_demos=8)
    compiled = optimizer.compile(Program(), trainset=trainset)
    demos = []
    for predictor in compiled.predictors():
        for demo in getattr(predictor, "demos", []) or []:
            demos.append({"question": demo.question, "sql": demo.sql})
    artifact = {
        "optimizer": "dspy_bootstrap_few_shot",
        "system_suffix": "Use the optimized demonstrations. Return only one read-only DuckDB SQL query.",
        "few_shots": demos[:8],
        "dev_summary": {"compiled_demos": len(demos), "train_cases": len(trainset)},
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize prompts and few-shot demos.")
    parser.add_argument("--dataset", default="data/evals/domain_questions.jsonl")
    parser.add_argument("--output", default="artifacts/optimized_prompt.json")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--force-fallback", action="store_true")
    args = parser.parse_args()

    artifact = None
    if not args.force_fallback:
        try:
            artifact = dspy_optimize(args.dataset, args.output, args.limit)
        except Exception as exc:
            print(f"DSPy optimization unavailable ({exc}); using fallback optimizer.")
    if artifact is None:
        artifact = fallback_optimize(args.dataset, args.output, args.limit)
    print(json.dumps({"output": args.output, "optimizer": artifact["optimizer"], "dev_summary": artifact["dev_summary"]}, indent=2))


if __name__ == "__main__":
    main()
