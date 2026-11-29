#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.service import build_agent
from app.eval.harness import load_bird_subset, load_jsonl_cases, run_evaluation, write_eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Text-to-SQL execution-accuracy evals.")
    parser.add_argument("--dataset", default="data/evals/domain_questions.jsonl")
    parser.add_argument("--bird", action="store_true", help="Load the dataset as a BIRD-style subset")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--min-accuracy", type=float, default=0.0)
    args = parser.parse_args()

    agent = build_agent()
    cases = load_bird_subset(args.dataset) if args.bird else load_jsonl_cases(args.dataset)
    cases = cases[: args.limit]
    report = run_evaluation(agent, cases)
    paths = write_eval_report(report, args.output_dir)
    print(json.dumps({"summary": report["summary"], "report_paths": paths}, indent=2))
    if report["summary"]["execution_accuracy"] < args.min_accuracy:
        raise SystemExit(
            f"Execution accuracy {report['summary']['execution_accuracy']:.2%} is below "
            f"required {args.min_accuracy:.2%}"
        )


if __name__ == "__main__":
    main()
